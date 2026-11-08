"""Additional analyses requested by the internal review of the IJDAR paper.
All CPU, from existing dumps and the audit files.

  1. agreement audit: precision of the flag by vote count (4/4 vs 3/4)
  2. leave-one-voter-out: flag candidates with the other three voters only,
     correct only those (plus the random sample), score the held-out reader
  3. comparison with SMTR restricted to images NOT flagged by the audit
     (labels untouched by any reader), and original-label scores on the
     same 4,765 images used for the corrected labels
  4. 1 - normalized edit distance and CER per bucket for the main rows
  5. stride selected on the synthetic development set (never on LTB)
  6. end-of-string control for the diagnosis: per-position CER of the plain
     reads of in-distribution words (standard benchmarks + Union14M-B,
     ground truth 15-25 characters), last characters vs. earlier ones

  .venv/bin/python ijdar_extra.py     # -> results/ijdar/extra.json
"""
import json
import random
from collections import Counter, defaultdict
from math import comb

from eval_ltb import levenshtein
from ijdar_analysis import load_chunk_preds, portrait_rule, key
from nc_common import LTB_BUCKETS3, read_jsonl, stitch_variant
from nc_decoder_control import split_edits

D = "results/nc/dumps"
OUT = "results/ijdar"


def mcnemar(b, c):
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def wavg(keys, pred, lab, bucket_of):
    by = defaultdict(lambda: [0, 0])
    for k in keys:
        by[bucket_of[k]][0] += 1
        by[bucket_of[k]][1] += pred[k] == lab[k]
    acc = {b: 100.0 * v[1] / v[0] for b, v in by.items()}
    n = {b: v[0] for b, v in by.items()}
    return (sum(acc[b] * n[b] for b in LTB_BUCKETS3) / sum(n.values()),
            sum(acc[b] for b in LTB_BUCKETS3) / 3, acc)


def main():
    res = {}
    preds, meta = {}, None
    for tag in ["base", "seed2", "parseq", "trba", "crnn", "abinet", "vitstr"]:
        p, m = load_chunk_preds(tag)
        meta = meta or m
        preds[tag] = {k: v[0] for k, v in p.items()}
        try:
            preds[tag + "+rot"] = portrait_rule(p, read_jsonl(f"{D}/{tag}_rotate_ltb.jsonl.gz"))
        except FileNotFoundError:
            pass
    sm = {key(r): r for r in read_jsonl(f"{D}/smtr_ltb.jsonl.gz")}
    preds["smtr"] = {k: r["read"][0] for k, r in sm.items()}
    preds["smtr+rot"] = {k: max([r["read"]] + [r[f"read_{n}"] for n in ("cw", "ccw") if f"read_{n}" in r],
                                key=lambda x: x[1])[0] for k, r in sm.items()}
    for tag in ["svtrv2ctc", "svtrv2gtc"]:
        try:
            p, _ = load_chunk_preds(tag)
            preds[tag] = {k: v[0] for k, v in p.items()}
            preds[tag + "+rot"] = portrait_rule(p, read_jsonl(f"{D}/{tag}_rotate_ltb.jsonl.gz"))
        except FileNotFoundError:
            pass
    try:
        pf = read_jsonl(f"{D}/svtrv2ctc_plainfull_ltb.jsonl.gz")
        preds["svtrv2ctc-fullwidth"] = {key(r): r["pred"][0] for r in pf}
    except FileNotFoundError:
        pass

    keys = sorted(meta)
    gt = {k: r["gt"] for k, r in meta.items()}
    bucket_of = {k: k[0] for k in keys}
    id2key = {k[1]: k for k in keys}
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

    # 1. precision by vote count
    voters = ["smtr+rot", "base+rot", "parseq+rot", "trba"]
    byvote = defaultdict(Counter)
    for iid, j in judg.items():
        k = id2key[iid]
        v = sum(preds[x][k] == j["consensus"] for x in voters)
        byvote[v][j["code"]] += 1
    res["precision_by_votes"] = {v: dict(c) for v, c in byvote.items()}
    for v, c in sorted(byvote.items()):
        wrong = c["E"] + c["B"] + c["G"]
        print(f"votes {v}: n={sum(c.values())} label wrong {wrong} ({100 * wrong / sum(c.values()):.1f}%) {dict(c)}")

    # 2. leave-one-voter-out
    res["lovo"] = {}
    print("\nleave-one-voter-out (W-Avg gain on corrected labels; flags from the other 3 voters only)")
    for held in voters + ["seed2+rot", "crnn", "abinet", "vitstr"]:
        others = [x for x in voters if x != held][:3]
        lab = dict(gt)
        for iid, j in judg.items():
            k = id2key[iid]
            if j["code"] in ("E", "B", "G") and all(preds[x][k] == j["consensus"] for x in others):
                if j["code"] in ("E", "B"):
                    lab[k] = j["corrected"]
        for r in rand:
            if r.get("corrected"):
                lab[id2key[r["id"]]] = r["corrected"]
        w0, a0, _ = wavg(clean, preds[held], gt, bucket_of)
        w1, a1, _ = wavg(clean, preds[held], lab, bucket_of)
        wf, af, _ = wavg(clean, preds[held], fixed, bucket_of)
        res["lovo"][held] = {"orig_W": w0, "lovo_W": w1, "full_W": wf, "orig_A": a0, "lovo_A": a1, "full_A": af}
        print(f"  {held:12s} original {w0:6.2f}  flags-without-it {w1:6.2f} (+{w1 - w0:.2f})  "
              f"all flags {wf:6.2f} (+{wf - w0:.2f})")

    # 3. unflagged images only; original labels on the 4,765 images
    flagged = {id2key[i] for i in judg}
    unflag = [k for k in keys if k not in flagged]
    res["unflagged"] = {"n": len(unflag), "models": {}}
    print(f"\nunflagged images only (n={len(unflag)}), original labels:")
    for m in ["smtr+rot", "base+rot", "seed2+rot", "parseq+rot", "svtrv2ctc+rot", "svtrv2gtc+rot"]:
        if m not in preds:
            continue
        w, a, acc = wavg(unflag, preds[m], gt, bucket_of)
        res["unflagged"]["models"][m] = {"W": w, "A": a, **acc}
        print(f"  {m:14s} " + " ".join(f"{acc[b]:6.2f}" for b in LTB_BUCKETS3) + f"  W {w:6.2f} A {a:6.2f}")
    for m in ["base+rot", "parseq+rot", "svtrv2ctc+rot", "svtrv2gtc+rot"]:
        if m not in preds:
            continue
        b = sum(preds[m][k] == gt[k] and preds["smtr+rot"][k] != gt[k] for k in unflag)
        c = sum(preds[m][k] != gt[k] and preds["smtr+rot"][k] == gt[k] for k in unflag)
        res["unflagged"][f"{m}_vs_smtr"] = {"chunk_only": b, "smtr_only": c, "p": mcnemar(b, c)}
        print(f"  {m} vs smtr+rot (unflagged): {b}/{c} p={mcnemar(b, c):.2g}")
    res["orig_on_clean"] = {}
    for m in preds:
        w, a, _ = wavg(clean, preds[m], gt, bucket_of)
        w2, a2, _ = wavg(clean, preds[m], fixed, bucket_of)
        res["orig_on_clean"][m] = {"orig_W": w, "orig_A": a, "corr_W": w2, "corr_A": a2}

    # 4. 1-NED and CER per bucket
    res["ned"] = {}
    print("\n1-NED (%) / CER (%) per bucket, original labels")
    for m in ["smtr", "smtr+rot", "base", "base+rot", "parseq+rot", "trba", "svtrv2ctc+rot",
              "svtrv2gtc+rot", "svtrv2ctc-fullwidth"]:
        if m not in preds:
            continue
        row = {}
        for b in LTB_BUCKETS3:
            ks = [k for k in keys if bucket_of[k] == b]
            ned = sum(1 - levenshtein(preds[m][k], gt[k]) / max(len(gt[k]), len(preds[m][k]), 1) for k in ks) / len(ks)
            cer = sum(levenshtein(preds[m][k], gt[k]) for k in ks) / sum(len(gt[k]) for k in ks)
            row[b] = {"1-NED": 100 * ned, "CER": 100 * cer}
        res["ned"][m] = row
        print(f"  {m:20s} " + "  ".join(f"{row[b]['1-NED']:5.1f}/{row[b]['CER']:5.1f}" for b in LTB_BUCKETS3))

    # 5. stride on the synthetic development set
    res["dev_stride"] = {}
    print("\nsynthetic dev set (seed 1), base, word accuracy by stride:")
    for s in (32, 48, 64):
        recs = read_jsonl(f"{D}/base_chunks_synth1_s{s}.jsonl.gz")
        acc = 100 * sum(stitch_variant(r["chunks"], r["xs"])[0] == r["gt"] for r in recs) / len(recs)
        res["dev_stride"][s] = acc
        print(f"  stride {s}: {acc:.2f} (n={len(recs)})")

    # 6. end-of-string control on in-distribution words
    recs = [r for r in read_jsonl(f"{D}/base_gate_all_s64.jsonl.gz") if 15 <= len(r["gt"]) <= 25]
    tot = defaultdict(lambda: [0, 0])  # rel position -> edits, chars
    absb = defaultdict(lambda: [0, 0])
    for r in recs:
        e, overflow = split_edits(r["gt"], r["plain"][0])
        L = len(r["gt"])
        for i in range(L):
            n_e = e[i] + (len(overflow) if i == L - 1 else 0)  # trailing insertions -> last char
            rel = "last" if i == L - 1 else ("last3" if i >= L - 3 else "other")
            tot[rel][0] += n_e
            tot[rel][1] += 1
            band = "0-12" if i < 13 else "13-24"
            absb[band][0] += n_e
            absb[band][1] += 1
    res["end_control"] = {"n_words": len(recs),
                          "rel": {k: 100 * v[0] / v[1] for k, v in tot.items()},
                          "abs": {k: 100 * v[0] / v[1] for k, v in absb.items()}}
    print(f"\nend-of-string control ({len(recs)} in-distribution words of 15-25 chars, plain read):")
    print("  CER by relative position:", {k: round(v, 2) for k, v in res["end_control"]["rel"].items()})
    print("  CER by absolute position:", {k: round(v, 2) for k, v in res["end_control"]["abs"].items()})

    json.dump(res, open(f"{OUT}/extra.json", "w"), indent=1, default=str)
    print(f"\nwrote {OUT}/extra.json")


if __name__ == "__main__":
    main()
