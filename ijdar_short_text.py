"""Short-text check of multi-grid consensus (base recognizer): gated pipeline
(plain squash read if the aspect-preserved width <= 128, otherwise K-grid
consensus) on the six standard benchmarks and Union14M-B, with and without the
portrait rule. Mirrors nc_rotate_eval.py --src all; K=1 is single-grid CDS.

  .venv/bin/python ijdar_short_text.py      # -> results/ijdar/consensus_short_text.json
"""
import json
from collections import defaultdict

from ijdar_consensus import MV, OUT, consensus, mean_conf, phase_reads
from nc_common import read_jsonl

GATE_T = 128


def main():
    recs = read_jsonl(f"{MV}/base_gate_all_s8.jsonl.gz")
    rot = {(r["src"], r["bucket"], r["id"]): r for r in read_jsonl(f"{MV}/base_rotate_all.jsonl.gz")}
    # per-phase reads once; for portrait images also of the two rotations
    reads = {}
    for r in recs:
        k = (r["src"], r["bucket"], r["id"])
        cand = []
        if r["w"] > GATE_T:
            cand.append(phase_reads(r["xs"], r["chunks"], r["w"]))
        else:
            t, c = r["plain"][0], mean_conf(r["plain"][1])
            cand.append({ph: (t, c) for ph in (0, 8, 16, 24, 32, 40, 48, 56)})
        if k in rot:
            q = rot[k]
            cand += [phase_reads(q[f"xs_{o}"], q[f"chunks_{o}"], q[f"w_{o}"]) for o in ("cw", "ccw")]
        reads[k] = (r["gt"], cand)
    res = {}
    for K in (1, 3, 8):
        for use_rot in (False, True):
            acc = defaultdict(lambda: [0, 0])
            for (src, bucket, _), (gt, cand) in reads.items():
                rd = max(cand, key=lambda x: x[0][1]) if use_rot else cand[0]  # orientation by the phase-0 read
                acc[(src, bucket)][0] += consensus(rd, K) == gt
                acc[(src, bucket)][1] += 1
            row = {}
            for src in ("std6", "u14m"):
                per = {b: 100.0 * v[0] / v[1] for (s, b), v in sorted(acc.items()) if s == src}
                row[src], row[f"{src}_per"] = sum(per.values()) / len(per), per
            name = f"K={K}{' +rot' if use_rot else ''}"
            res[name] = row
            print(f"{name:10s} std6 {row['std6']:6.2f}  u14m {row['u14m']:6.2f}  "
                  + " ".join(f"{b}:{v:.2f}" for b, v in row["u14m_per"].items()), flush=True)
    json.dump(res, open(f"{OUT}/consensus_short_text.json", "w"), indent=1)


if __name__ == "__main__":
    main()
