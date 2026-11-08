"""Score the native text-line recognizers (ijdar_line_baselines.py) on LTB with
the same code as every other row of the IJDAR paper: per bucket, W-Avg/A-Avg,
layout subsets, CER per bucket, corrected labels, and paired tests against
SMTR+rot and SVTRv2-B + CDS + rot.

  .venv/bin/python ijdar_line_eval.py      # -> results/ijdar/line_baselines.json
"""
import json
import random
from collections import defaultdict

from eval_ltb import levenshtein
from ijdar_analysis import key, load_chunk_preds, portrait_rule
from ijdar_extra import mcnemar, wavg
from nc_common import LTB_BUCKETS3, read_jsonl

D = "results/nc/dumps"
OUT = "results/ijdar"


def with_rot(recs):
    out = {}
    for k, r in recs.items():
        cands = [r["read"]] + [r[f"read_{n}"] for n in ("cw", "ccw") if f"read_{n}" in r]
        out[k] = max(cands, key=lambda x: x[1])[0]
    return out


def boot(keys, a, b, lab, bucket_of, n=10000):
    by_b = {bn: [k for k in keys if bucket_of[k] == bn] for bn in LTB_BUCKETS3}
    nb = {bn: len(s) for bn, s in by_b.items()}
    rng, dw, da = random.Random(0), [], []
    for _ in range(n):
        acc = {}
        for bn, sub in by_b.items():
            smp = [sub[rng.randrange(len(sub))] for _ in sub]
            acc[bn] = 100 * sum((a[k] == lab[k]) - (b[k] == lab[k]) for k in smp) / len(smp)
        dw.append(sum(acc[bn] * nb[bn] for bn in nb) / sum(nb.values()))
        da.append(sum(acc.values()) / 3)
    dw.sort(); da.sort()
    return [dw[n // 40], dw[n - n // 40]], [da[n // 40], da[n - n // 40]]


def main():
    preds = {}
    sm = {key(r): r for r in read_jsonl(f"{D}/smtr_ltb.jsonl.gz")}
    preds["smtr+rot"] = with_rot(sm)
    p, meta = load_chunk_preds("svtrv2ctc")
    preds["svtrv2ctc+rot"] = portrait_rule(p, read_jsonl(f"{D}/svtrv2ctc_rotate_ltb.jsonl.gz"))
    ln = {key(r): r for r in read_jsonl(f"{D}/svtrv2line_ltb.jsonl.gz")}
    preds["svtrv2line"] = {k: r["read"][0] for k, r in ln.items()}
    preds["svtrv2line+rot"] = with_rot(ln)
    try:
        ur = {key(r): r for r in read_jsonl(f"{D}/unirec_ltb.jsonl.gz")}
        preds["unirec"] = {k: r["read"][0] for k, r in ur.items()}
    except FileNotFoundError:
        pass

    keys = sorted(meta)
    gt = {k: r["gt"] for k, r in meta.items()}
    bucket_of = {k: k[0] for k in keys}
    id2key = {k[1]: k for k in keys}
    for m, pr in preds.items():
        assert set(pr) == set(keys), m

    sub = json.load(open(f"{OUT}/audit/ltb_layout_subsets.json"))
    subsets = {"all": keys, **{s: [id2key[i] for i in sub[s]] for s in ("multi-crop", "portrait", "narrow-landscape")}}
    judg = json.load(open(f"{OUT}/audit/consensus_judgments.json"))
    rand = json.load(open(f"{OUT}/audit/random200.json"))["records"]
    fixed, invalid = dict(gt), set()
    for iid, j in judg.items():
        if j["code"] in ("E", "B"):
            fixed[id2key[iid]] = j["corrected"]
        elif j["code"] == "G":
            invalid.add(id2key[iid])
    for r in rand:
        if r.get("corrected"):
            fixed[id2key[r["id"]]] = r["corrected"]
    clean = [k for k in keys if k not in invalid]
    unflag = [k for k in keys if k[1] not in judg]

    res = {"models": {}}
    print(f"{'model':16s} {'subset':16s} {'26-35':>6s} {'36-55':>6s} {'56+':>6s} {'W':>6s} {'A':>6s}")
    for m, pr in preds.items():
        row = {}
        for s, ks in subsets.items():
            by = defaultdict(lambda: [0, 0])
            for k in ks:
                by[bucket_of[k]][0] += 1
                by[bucket_of[k]][1] += pr[k] == gt[k]
            acc = {b: 100 * v[1] / v[0] for b, v in by.items()}
            allacc = 100 * sum(v[1] for v in by.values()) / len(ks)
            row[s] = {**acc, "all": allacc}
            if s == "all":
                w, a, _ = wavg(ks, pr, gt, bucket_of)
                row[s].update(W=w, A=a)
            print(f"{m:16s} {s:16s} " + " ".join(f"{acc.get(b, float('nan')):6.2f}" for b in LTB_BUCKETS3) +
                  (f" {row[s]['W']:6.2f} {row[s]['A']:6.2f}" if s == "all" else f"  all {allacc:6.2f}"))
        w0, a0, _ = wavg(clean, pr, gt, bucket_of)
        w1, a1, _ = wavg(clean, pr, fixed, bucket_of)
        wu, au, _ = wavg(unflag, pr, gt, bucket_of)
        row["clean_orig"], row["corrected"], row["unflagged"] = {"W": w0, "A": a0}, {"W": w1, "A": a1}, {"W": wu, "A": au}
        row["cer"] = {}
        for b in LTB_BUCKETS3:
            ks = [k for k in keys if bucket_of[k] == b]
            row["cer"][b] = 100 * sum(levenshtein(pr[k], gt[k]) for k in ks) / sum(len(gt[k]) for k in ks)
        print(f"{'':16s} clean-orig W {w0:.2f} A {a0:.2f} | corrected W {w1:.2f} A {a1:.2f} | "
              f"unflagged W {wu:.2f} A {au:.2f} | CER " + " ".join(f"{row['cer'][b]:.1f}" for b in LTB_BUCKETS3))
        res["models"][m] = row

    res["paired"] = {}
    for m in [x for x in preds if x.startswith(("svtrv2line", "unirec"))]:
        for ref in ("smtr+rot", "svtrv2ctc+rot"):
            for lname, lab, ks in (("original", gt, keys), ("corrected", fixed, clean)):
                r = {}
                for b in LTB_BUCKETS3 + ["all"]:
                    s = [k for k in ks if b == "all" or bucket_of[k] == b]
                    x = sum(preds[m][k] == lab[k] and preds[ref][k] != lab[k] for k in s)
                    y = sum(preds[m][k] != lab[k] and preds[ref][k] == lab[k] for k in s)
                    r[b] = {"line_only": x, "ref_only": y, "p": mcnemar(x, y)}
                r["dW_ci"], r["dA_ci"] = boot(ks, preds[m], preds[ref], lab, bucket_of)
                res["paired"][f"{lname}/{m}_vs_{ref}"] = r
                print(f"{lname:9s} {m:14s} vs {ref:13s}: " +
                      " ".join(f"{b} {r[b]['line_only']}/{r[b]['ref_only']} p={r[b]['p']:.2g}" for b in LTB_BUCKETS3 + ["all"]) +
                      f"  dW [{r['dW_ci'][0]:.1f},{r['dW_ci'][1]:.1f}] dA [{r['dA_ci'][0]:.1f},{r['dA_ci'][1]:.1f}]")
    json.dump(res, open(f"{OUT}/line_baselines.json", "w"), indent=1)
    print(f"wrote {OUT}/line_baselines.json")


if __name__ == "__main__":
    main()
