"""Figure for the LTB audit (IJDAR paper): (a) images that fit into one crop
although they hold >25 characters (portrait / steep / circular / multi-line),
(b) label errors from the random 200-image audit, with the label and the
visually verified text.

  .venv/bin/python make_ijdar_audit_figure.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from nc_common import read_jsonl

LTB = "../data/ltb/"
OUT = "../paper-ijdar-longtext/figures/ltb_audit"
LAYOUT = [("img/hierscene_901051.jpg", "portrait"),
          ("img/openvino_1164636.jpg", "portrait"),
          ("img/openvino_731444.jpg", "steep angle"),
          ("img/lsvt_7203.jpg", "circular"),
          ("img/hierscene_923483.jpg", "multi-line")]
ERR_RANKS = [36, 77, 144, 199]  # ranks in results/ijdar/audit/random200.json


def main():
    gt = {r["id"]: r["gt"] for r in read_jsonl("results/nc/dumps/base_chunks_ltb_s64.jsonl.gz")}
    audit = {r["rank"]: r for r in json.load(open("results/ijdar/audit/random200.json"))["records"]}

    fig = plt.figure(figsize=(7.0, 5.4))
    top = fig.add_gridspec(1, len(LAYOUT), left=0.01, right=0.99, top=0.90, bottom=0.55, wspace=0.08)
    for j, (iid, kind) in enumerate(LAYOUT):
        ax = fig.add_subplot(top[0, j])
        ax.imshow(Image.open(LTB + iid).convert("RGB"))
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(kind, fontsize=7.5, pad=3)
        g = gt[iid]
        ax.set_xlabel("\n".join(g[i:i + 18] for i in range(0, min(len(g), 54), 18)),
                      fontsize=5.5, family="monospace")
    fig.text(0.01, 0.985, "(a) Images that fit into one 128-px crop but hold more than 25 characters",
             fontsize=8, weight="bold", va="top")
    fig.text(0.01, 0.43, "(b) Label errors in a random sample (red: label; green: text in the image)",
             fontsize=8, weight="bold", va="top")
    fig_aspect = 5.4 / 7.0  # figure height / width
    for i, rk in enumerate(ERR_RANKS):
        r = audit[rk]
        y0 = 0.39 - (i + 1) * 0.093
        im = Image.open(LTB + r["id"]).convert("RGB")
        h = 0.075  # axes height in figure units; width follows the image aspect
        w_full = h * im.width / im.height * fig_aspect
        w = min(0.42, w_full)
        ax = fig.add_axes([0.01, y0, w, h * w / w_full])
        ax.imshow(im); ax.axis("off")
        lab, cor = gt[r["id"]], r["corrected"]
        fig.text(0.45, y0 + 0.052, lab, fontsize=6.5, family="monospace", color="#b00020")
        fig.text(0.45, y0 + 0.012, cor, fontsize=6.5, family="monospace", color="#1b5e20")
    fig.savefig(OUT + ".pdf", dpi=300)
    fig.savefig(OUT + ".png", dpi=150)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
