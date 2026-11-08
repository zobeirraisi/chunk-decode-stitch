"""Multi-grid consensus figure (IJDAR paper): real LTB images read with the three
default crop grids (phases 0, 24, 40 of the stride-64 grid), the stitched read of
each grid aligned to the ground truth (red = substituted or inserted, orange =
missing), and the character-level vote.

Examples are not picked by hand: (a) the first image in dump order of the given
bucket on which the phase-0 grid (plain CDS) makes a duplication error and the
vote is correct; (b) the first image in dump order (any bucket) on which every
one of the three grids is wrong, the three reads differ, and the vote is correct.

  .venv/bin/python make_ijdar_consensus_figure.py --tag base --n 2
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

from chunked_decode import chunk_offsets
from ijdar_consensus import MV, PHASES, phase_grid, rover
from ltb_data import resize_aspect_preserving
from nc_common import read_jsonl, stitch_variant
from nc_error_taxonomy import error_runs
from nc_failure_figure import LTB_ROOT, PITCH_EM, diff_runs

GRID_COLORS = ["#1f77b4", "#2ca02c", "#9467bd"]
FIG_W = 5.15  # \textwidth of sn-jnl (372 pt)
OUT = "../paper-ijdar-longtext/figures/consensus_examples.pdf"


def find(tag, bucket):
    a = b = None
    for r in read_jsonl(f"{MV}/{tag}_chunks_ltb_s8.jsonl.gz"):
        reads = [stitch_variant(*phase_grid(r["xs"], r["chunks"], r["w"], ph), mode="full")[0] for ph in PHASES[3]]
        if rover(reads) != r["gt"]:
            continue
        if a is None and r["bucket"] == bucket and reads[0] != r["gt"] and \
                "duplication" in {lab for lab, *_ in error_runs(r["gt"], reads[0])}:
            a = (r, reads)
        if b is None and len(set(reads)) == 3 and all(t != r["gt"] for t in reads):
            b = (r, reads)
        if a and b:
            break
    return [a, b]


def render(examples, out, fontsize=7.0):
    line_h = 1.35 * fontsize / 72.0
    pitch = PITCH_EM * fontsize / 72.0
    prefix = 9  # "phase 24 "
    blocks = []
    for r, reads in examples:
        img = resize_aspect_preserving(Image.open(os.path.join(LTB_ROOT, r["id"])).convert("RGB"))
        img_h = FIG_W * 32 / img.size[0]
        lane = 0.07
        h = line_h + img_h + 3 * lane + 0.06 + 5 * line_h + 0.25
        blocks.append((r, reads, img, img_h, lane, h))
    H = sum(b[-1] for b in blocks)
    fig = plt.figure(figsize=(FIG_W, H))

    def mono(x_chars, y_in, cells):
        for i, (ch, color, bold) in enumerate(cells):
            fig.text((x_chars + i) * pitch / FIG_W, y_in / H, ch, color=color, family="monospace",
                     fontsize=fontsize, fontweight="bold" if bold else "normal", va="top")

    top = H
    for n, (r, reads, img, img_h, lane, h) in enumerate(blocks):
        w = img.size[0]
        fig.text(0, top / H, f"({'ab'[n]}) {r['id'].split('/')[-1]}, {len(r['gt'])} characters",
                 fontsize=fontsize + 0.5, fontweight="bold", va="top")
        y = top - line_h
        ax = fig.add_axes([0, (y - img_h - 3 * lane) / H, 1, (img_h + 3 * lane) / H])
        ax.imshow(img, extent=(0, w, 32, 0), aspect="auto")
        lane_px = 32 * lane / img_h
        for g, ph in enumerate(PHASES[3]):
            y0 = 32 + 0.15 * lane_px + g * lane_px
            for k, x in enumerate(chunk_offsets(w, 128, 64, ph)):
                ax.add_patch(Rectangle((x + 1.5, y0 + (k % 2) * 0.3 * lane_px), 125, 0.35 * lane_px,
                                       fc=GRID_COLORS[g], ec="none", alpha=0.9 if k % 2 == 0 else 0.45))
        ax.set_xlim(0, w)
        ax.set_ylim(32 + 3 * lane_px, 0)
        ax.set_axis_off()
        y -= img_h + 3 * lane + 0.06
        for g, (ph, t) in enumerate(zip(PHASES[3], reads)):
            pl, _ = diff_runs(r["gt"], t)
            mono(0, y, [(c, GRID_COLORS[g], True) for c in f"phase {ph:<2d}"])
            mono(prefix, y, pl)
            y -= line_h
        vote = rover(reads)
        mono(0, y, [(c, "black", True) for c in "vote"])
        mono(prefix, y, [(c, "black", False) for c in vote])
        y -= line_h
        mono(0, y, [(c, "#555555", True) for c in "gt"])
        mono(prefix, y, [(c, "#555555", False) for c in r["gt"]])
        top -= h
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out.replace(".pdf", ".png"), dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="base")
    ap.add_argument("--bucket", default="36-55")
    args = ap.parse_args()
    ex = find(args.tag, args.bucket)
    for r, reads in ex:
        print(r["id"], r["gt"], reads)
    render(ex, OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
