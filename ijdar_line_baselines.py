"""Native text-line recognizers on LTB (why not use a recognizer trained on
whole lines?). Both are released by the OpenOCR
team and read the whole image at once; neither is chunked.

  svtrv2line  OpenOCR SVTRv2 server model (openocr_svtrv2_ch.pth), CTC, trained
              on Chinese/English text-line crops; height 48, aspect ratio kept,
              no width cap (the repo's RecDynamicResize). Portrait images are
              also read rotated cw/ccw, as for every other row of the paper.
  unirec      UniRec-0.1B (arXiv:2512.21095), an autoregressive line/paragraph
              recognizer trained on UniRec40M; native-size input (NaSizeResize),
              so it sees vertical and multi-line images as they are. It returns
              no confidence, so it gets no portrait rule.

Reads are mapped to the 36-character protocol with LabelConverter.clean.

  ../external/.venv-openocr/bin/python ijdar_line_baselines.py --model svtrv2line
  ../external/.venv-openocr/bin/python ijdar_line_baselines.py --model unirec
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

from dataset import LabelConverter
from nc_common import write_jsonl
from nc_dump import iter_ltb

OPENOCR = os.path.abspath("../external/OpenOCR")
UNIREC = os.path.abspath("../external/unirec-0.1b")


def build(model):
    sys.path.insert(0, OPENOCR)
    from tools.engine.config import Config
    from tools.infer_rec import OpenRecognizer
    cwd = os.getcwd()
    os.chdir(OPENOCR)
    if model == "svtrv2line":
        rec = OpenRecognizer(mode="server", backend="torch")
    else:
        cfg = Config("configs/rec/unirec/focalsvtr_ardecoder_unirec.yml").cfg
        cfg["Global"]["pretrained_model"] = os.path.join(UNIREC, "model.pth")
        cfg["Global"]["vlm_ocr_config"] = os.path.join(OPENOCR, "configs/rec/unirec/unirec-0.1b")
        cfg["PostProcess"]["tokenizer_path"] = cfg["Global"]["vlm_ocr_config"]
        for op in cfg["Eval"]["dataset"]["transforms"]:
            if "UniRecLabelEncode" in op:
                op["UniRecLabelEncode"]["tokenizer_path"] = cfg["Global"]["vlm_ocr_config"]
        rec = OpenRecognizer(config=cfg, backend="torch")
    os.chdir(cwd)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["svtrv2line", "unirec"], required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out_dir", default="results/nc/dumps")
    args = ap.parse_args()

    rec = build(args.model)
    conv = LabelConverter()
    recs, t0, t_model = [], time.time(), 0.0

    def read(rgb):
        nonlocal t_model
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if args.model == "svtrv2line" else _pil(rgb)
        t = time.time()
        r = rec(img_numpy=img)[0]
        t_model += time.time() - t
        return [conv.clean(r["text"]), float(r["score"])], r["text"]

    for i, (meta, loader) in enumerate(iter_ltb(conv, args.limit)):
        rgb = np.array(loader())
        h, w = rgb.shape[:2]
        meta["hw"] = [h, w]
        meta["read"], meta["raw"] = read(rgb)
        if h > w and args.model == "svtrv2line":
            meta["read_cw"], _ = read(np.ascontiguousarray(np.rot90(rgb, -1)))
            meta["read_ccw"], _ = read(np.ascontiguousarray(np.rot90(rgb, 1)))
        recs.append(meta)
        if i % 500 == 0:
            print(f"{i} {time.time() - t0:.0f}s", flush=True)
    write_jsonl(f"{args.out_dir}/{args.model}_ltb.jsonl.gz", recs)
    print(f"done {len(recs)} images, {time.time() - t0:.0f}s total, "
          f"{1000 * t_model / len(recs):.1f} ms/image in the model")


def _pil(rgb):
    from PIL import Image
    return Image.fromarray(rgb)


if __name__ == "__main__":
    main()
