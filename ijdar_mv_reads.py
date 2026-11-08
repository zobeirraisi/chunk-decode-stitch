"""Per-crop and per-view reads for multi-grid consensus (IJDAR paper), written to
results/ijdar/dumps_mv. Run from code/; the OpenOCR models use the side venv.

  svtrv2  SVTRv2-B (CTC and attention heads) crop reads at stride 8, rotated
          portrait reads, and the whole-line CTC read (nc_openocr_cds.py)
  rotate  rotated (cw/ccw) crop reads of portrait images at stride 8 (nc_rotate.py)
  smtr    SMTR official long-text inference on six views of every image: the
          image, the image shifted right by 16/32/48 px at height 32 (left edge
          replicated), and the image rescaled horizontally by 0.9 and 1.1;
          portrait images also rotated cw/ccw
  lines   the two native line recognizers (ijdar_line_baselines.py)

The OpenOCR models run in deterministic full precision: with PyTorch's default
TF32 convolutions, the released SMTR checkpoint returns different strings for
the same image across runs.

  ../external/.venv-openocr/bin/python ijdar_mv_reads.py svtrv2
  .venv/bin/python ijdar_mv_reads.py rotate --model ours:checkpoints/X.pt --tag base --src ltb --amp
  ../external/.venv-openocr/bin/python ijdar_mv_reads.py smtr
  ../external/.venv-openocr/bin/python ijdar_mv_reads.py lines --model svtrv2line
"""
import os
import sys
import time

import torch

OUT = "results/ijdar/dumps_mv"
STRIDE = 8


def deterministic():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def svtrv2(args):
    deterministic()
    import nc_openocr_cds as m
    m.STRIDE = STRIDE
    sys.argv = ["nc_openocr_cds.py", "--out_dir", OUT, "--tag", "svtrv2"] + args
    m.main()


def rotate(args):
    import nc_rotate as m
    m.STRIDE = STRIDE
    sys.argv = ["nc_rotate.py"] + args + ["--out_dir", OUT]
    m.main()


PADS = [0, 16, 32, 48]  # pixels at the 32-pixel recognizer height
SCALES = [0.9, 1.1]


def smtr_views(bgr):
    import cv2
    h, w = bgr.shape[:2]
    out = {}
    for p in PADS:
        pp = int(round(p * h / 32))
        out[f"pad{p}"] = cv2.copyMakeBorder(bgr, 0, 0, pp, 0, cv2.BORDER_REPLICATE) if pp else bgr
    for s in SCALES:
        out[f"sc{s}"] = cv2.resize(bgr, (max(1, int(round(w * s))), h), interpolation=cv2.INTER_LINEAR)
    return out


def smtr(args):
    deterministic()
    import cv2
    import numpy as np
    import nc_smtr_dump as m
    from dataset import LabelConverter
    from nc_common import write_jsonl
    from nc_dump import iter_ltb
    model, post, slicer = m.build_smtr("../external/OpenOCR", "../external/smtr_u14m/best.pth")
    conv, recs, t0 = LabelConverter(), [], time.time()
    for i, (meta, loader) in enumerate(iter_ltb(conv, 0)):
        bgr = cv2.cvtColor(np.array(loader()), cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        meta["hw"] = [h, w]
        orients = {"": bgr}
        if h > w:
            orients["cw"] = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
            orients["ccw"] = cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
        for o, im in orients.items():
            for name, v in smtr_views(im).items():
                t, c = m.read(model, post, slicer, v)
                meta[f"read{'_' + o if o else ''}_{name}"] = [conv.clean(t), c]
        recs.append(meta)
        if i % 250 == 0:
            print(f"{i} {time.time() - t0:.0f}s", flush=True)
    write_jsonl(f"{OUT}/smtr_tta_ltb.jsonl.gz", recs)
    print(f"wrote {len(recs)} records ({time.time() - t0:.0f}s)")


def lines(args):
    deterministic()
    import ijdar_line_baselines as m
    sys.argv = ["ijdar_line_baselines.py", "--out_dir", OUT] + args
    m.main()


if __name__ == "__main__":
    {"svtrv2": svtrv2, "rotate": rotate, "smtr": smtr, "lines": lines}[sys.argv[1]](sys.argv[2:])
