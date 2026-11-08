"""Chunk-decode-stitch with OpenOCR's SVTRv2-B (released Union14M-L-Filtered
checkpoint, the same corpus as SMTR and our base): a corpus-matched,
word-level reader with a CTC head (RCTC) and an SMTR-style attention head
(GTC). Dumps, in the format of nc_dump.py / nc_rotate.py:

  {tag}ctc_chunks_ltb_s64 / {tag}gtc_chunks_ltb_s64   per-crop reads (stride 64)
  {tag}ctc_rotate_ltb / {tag}gtc_rotate_ltb           rotated reads of portrait images
  {tag}ctc_plainfull_ltb                              whole aspect-preserved line, CTC
                                                      (variable-width CTC baseline)

Crops are 32x128, normalized like OpenOCR's RecTVResize (mean/std 0.5).

  ../external/.venv-openocr/bin/python nc_openocr_cds.py
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

from dataset import LabelConverter
from ltb_data import resize_aspect_preserving
from nc_common import write_jsonl
from nc_dump import crops_for, iter_ltb

STRIDE = 64


def build(openocr, run_dir):
    sys.path.insert(0, os.path.abspath(openocr))
    from tools.engine.config import Config
    from openrec.modeling import build_model
    from openrec.postprocess import build_post_process
    from tools.utils.ckpt import load_ckpt
    cwd = os.getcwd()
    run_dir = os.path.abspath(run_dir)
    os.chdir(openocr)
    cfg = Config(os.path.join(run_dir, "config.yml")).cfg
    cfg["Global"]["pretrained_model"] = os.path.join(run_dir, "best.pth")
    post = build_post_process(cfg["PostProcess"], cfg["Global"])
    n_gtc, n_ctc = post.get_character_num()
    cfg["Architecture"]["Decoder"]["out_channels"] = [n_gtc, n_ctc]
    model = build_model(cfg["Architecture"])
    load_ckpt(model, cfg)
    os.chdir(cwd)
    return model.cuda().eval(), post


def to_tensor(ims):
    arr = np.stack([np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0 for im in ims])
    t = torch.from_numpy(arr).permute(0, 3, 1, 2)
    return ((t - 0.5) / 0.5).cuda()


def ctc_greedy(logits, chars, conv):
    """logits (T, C) -> (text, per-char prob) in the 36-char protocol."""
    p = logits.softmax(-1) if logits.max() > 1 or logits.min() < 0 else logits
    prob, idx = p.max(-1)
    out, conf, prev = [], [], -1
    for i, pr in zip(idx.tolist(), prob.tolist()):
        if i != prev and i != 0:
            c = chars[i].lower()
            if c in conv.char_to_idx:
                out.append(c)
                conf.append(pr)
        prev = i
    return "".join(out), conf


def gtc_read(pred, post, conv):
    text, mconf = post.gtc_label_decode(pred[None].cpu().numpy())[0]
    t = conv.clean(text)
    return t, [float(mconf)] * len(t)


@torch.no_grad()
def read_crops(model, post, conv, ims, bs=256):
    ctc, gtc = [], []
    chars = post.ctc_character
    for k in range(0, len(ims), bs):
        out = model(to_tensor(ims[k:k + bs]))
        for j in range(out["ctc_pred"].shape[0]):
            ctc.append(ctc_greedy(out["ctc_pred"][j].float(), chars, conv))
            gtc.append(gtc_read(out["gtc_pred"][j].float(), post, conv))
    return ctc, gtc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--openocr", default="../external/OpenOCR")
    ap.add_argument("--run_dir", default="../external/svtrv2_b")
    ap.add_argument("--tag", default="svtrv2")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out_dir", default="results/nc/dumps")
    args = ap.parse_args()

    model, post = build(args.openocr, args.run_dir)
    conv = LabelConverter()
    rec = {"ctc": [], "gtc": []}
    rot = {"ctc": [], "gtc": []}
    plain = []
    t0 = time.time()
    for i, (meta, loader) in enumerate(iter_ltb(conv, args.limit)):
        img = loader()
        resized = resize_aspect_preserving(img)
        xs, crops = crops_for(resized, STRIDE)
        views = [("", xs, resized.size[0], crops)]
        if img.height > img.width:
            for name, angle in (("cw", -90), ("ccw", 90)):
                r = resize_aspect_preserving(img.rotate(angle, expand=True))
                x2, c2 = crops_for(r, STRIDE)
                views.append((name, x2, r.size[0], c2))
        flat = [c for v in views for c in v[3]]
        ctc, gtc = read_crops(model, post, conv, flat)
        for head, reads in (("ctc", ctc), ("gtc", gtc)):
            k = 0
            r_main = dict(meta, w=views[0][2], xs=views[0][1])
            r_rot = dict(meta)
            for name, x, w, cs in views:
                part = [[t, c] for t, c in reads[k:k + len(cs)]]
                k += len(cs)
                if name == "":
                    r_main["chunks"] = part
                else:
                    r_rot[f"xs_{name}"], r_rot[f"w_{name}"], r_rot[f"chunks_{name}"] = x, w, part
            rec[head].append(r_main)
            if len(views) > 1:
                rot[head].append(r_rot)
        # variable-width CTC on the whole line (width capped at 1600 px by the resize)
        with torch.no_grad():
            out = model(to_tensor([resized]))
        t, c = ctc_greedy(out["ctc_pred"][0].float(), post.ctc_character, conv)
        plain.append(dict(meta, w=resized.size[0], pred=[t, c]))
        if i % 500 == 0:
            print(f"{i} {time.time() - t0:.0f}s", flush=True)
    for head in ("ctc", "gtc"):
        write_jsonl(f"{args.out_dir}/{args.tag}{head}_chunks_ltb_s{STRIDE}.jsonl.gz", rec[head])
        write_jsonl(f"{args.out_dir}/{args.tag}{head}_rotate_ltb.jsonl.gz", rot[head])
    write_jsonl(f"{args.out_dir}/{args.tag}ctc_plainfull_ltb.jsonl.gz", plain)
    print(f"done {len(plain)} images ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
