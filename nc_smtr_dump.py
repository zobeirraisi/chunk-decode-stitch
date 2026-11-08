"""Run the released SMTR checkpoint (OpenOCR, trained on Union14M-L-LMDB-Filtered)
on LTB through its official long-text inference path, and dump per-image reads
with mean per-character confidence, so that SMTR can be scored with the same
code, on the same subsets, and with the same portrait rule as chunk-decode-stitch.

Official path (configs/rec/smtr/focalsvtr_smtr_long.yml): BGR decode ->
SliceResize (three overlapping half-width slices, aspect-ratio resize up to
ratio 12, no padding) -> FocalSVTR encoder -> SMTRDecoder with infer_aug
(bidirectional sub-string matching), max_len 200, fp32, batch size 1.

Portrait images (h > w) are additionally read rotated 90 deg cw and ccw.

  .venv/bin/python nc_smtr_dump.py \
      --openocr ../external/OpenOCR --ckpt ../external/smtr_u14m/best.pth
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch

from dataset import LabelConverter
from nc_common import write_jsonl
from nc_dump import iter_ltb


def build_smtr(openocr: str, ckpt: str):
    sys.path.insert(0, os.path.abspath(openocr))
    from tools.engine.config import Config
    from openrec.modeling import build_model
    from openrec.postprocess import build_post_process
    from openrec.preprocess.resize import SliceResize
    from tools.utils.ckpt import load_ckpt

    cwd = os.getcwd()
    os.chdir(openocr)  # dict path in the config is relative to the repo
    cfg = Config("configs/rec/smtr/focalsvtr_smtr_long.yml").cfg
    cfg["Global"]["max_text_length"] = 200
    cfg["Architecture"]["Decoder"]["max_len"] = 200
    cfg["Global"]["pretrained_model"] = os.path.abspath(os.path.join(cwd, ckpt))
    post = build_post_process(cfg["PostProcess"], cfg["Global"])
    cfg["Architecture"]["Decoder"]["out_channels"] = post.get_character_num()
    model = build_model(cfg["Architecture"])
    load_ckpt(model, cfg)
    os.chdir(cwd)
    model.cuda().eval()
    slicer = SliceResize(image_shape=[3, 32, 128], padding=False, max_ratio=12)
    return model, post, slicer


@torch.no_grad()
def read(model, post, slicer, bgr):
    x = slicer({"image": bgr})["image"]  # (3 slices, 3, 32, W)
    preds = model(torch.from_numpy(x[None]).float().cuda())
    text, conf = post(preds)[0]
    return text, float(conf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--openocr", default="../external/OpenOCR")
    ap.add_argument("--ckpt", default="../external/smtr_u14m/best.pth")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/nc/dumps/smtr_ltb.jsonl.gz")
    args = ap.parse_args()

    model, post, slicer = build_smtr(args.openocr, args.ckpt)
    conv = LabelConverter()
    recs, t0 = [], time.time()
    for i, (meta, loader) in enumerate(iter_ltb(conv, args.limit)):
        rgb = np.array(loader())
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        meta["hw"] = [h, w]
        t, c = read(model, post, slicer, bgr)
        meta["read"] = [conv.clean(t), c]
        if h > w:
            for name, code in (("cw", cv2.ROTATE_90_CLOCKWISE),
                               ("ccw", cv2.ROTATE_90_COUNTERCLOCKWISE)):
                t, c = read(model, post, slicer, cv2.rotate(bgr, code))
                meta[f"read_{name}"] = [conv.clean(t), c]
        recs.append(meta)
        if i % 500 == 0:
            print(f"{i} {time.time() - t0:.0f}s", flush=True)
    write_jsonl(args.out, recs)
    print(f"wrote {len(recs)} -> {args.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
