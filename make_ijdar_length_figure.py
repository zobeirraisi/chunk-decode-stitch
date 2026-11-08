"""Accuracy vs ground-truth length on LTB (IJDAR paper), from
results/ijdar/consensus.json (run ijdar_consensus.py first).

  .venv/bin/python make_ijdar_length_figure.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "../paper-ijdar-longtext/figures/length_curve"
SERIES = [("smtr +rot", "SMTR", "#2a78d6", "o", "-"),
          ("smtr +rot 6 views", "SMTR, 6 views", "#2a78d6", "o", ":"),
          ("base K=3 +rot", "Ours + MGC", "#eb6834", "s", "-"),
          ("parseq K=3 +rot", "PARSeq + MGC", "#1baf7a", "^", "-"),
          ("svtrv2ctc K=3 +rot", "SVTRv2-B + MGC", "#eda100", "D", "-")]
INK, MUTED = "#0b0b0b", "#52514e"


def main():
    res = json.load(open("results/ijdar/consensus.json"))
    curve = res["length_curve"]
    bins = [c["bin"].replace("71-200", "71+") for c in curve["smtr +rot"]]
    ns = [c["n"] for c in curve["smtr +rot"]]
    x = list(range(len(bins)))

    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    ends = []
    for key, label, color, marker, ls in SERIES:
        if key not in curve:
            continue
        y = [c["acc"] for c in curve[key]]
        ax.plot(x, y, color=color, lw=2, ls=ls, marker=marker, ms=5 if marker != "D" else 4, zorder=3,
                markeredgecolor="white", markeredgewidth=0.8)
        ends.append([y[-1], y[-1], label])
    # direct labels at the line ends, nudged apart so they never overlap
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + 3.6)
    for y_end, y_lab, label in ends:
        ax.annotate(label, (x[-1], y_end), xytext=(x[-1] + 0.18, y_lab), textcoords="data",
                    fontsize=7, color=INK, va="center")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\nn={n}" for b, n in zip(bins, ns)], fontsize=6, color=MUTED)
    ax.set_xlabel("Ground-truth length (characters)", fontsize=7.5, color=MUTED)
    ax.set_ylabel("Word accuracy (%)", fontsize=7.5, color=MUTED)
    ax.tick_params(axis="y", labelsize=7, colors=MUTED)
    ax.set_ylim(0, 70)
    ax.set_xlim(-0.4, len(x) - 1 + 2.1)
    ax.grid(axis="y", color="#e4e3df", lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbcb8")
    fig.tight_layout()
    fig.savefig(OUT + ".pdf")
    fig.savefig(OUT + ".png", dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
