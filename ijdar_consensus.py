"""Multi-grid consensus for CHUNK-DECODE-STITCH, and every LTB number of the
IJDAR paper that depends on it, computed on CPU from stored per-crop reads.

Multi-grid consensus reads a line with K stride-64 crop grids whose interior
boundaries are shifted by different phases, stitches each grid with the
unchanged CDS stitcher, and combines the K transcriptions by a character-level
majority vote after aligning them to the medoid transcription (ROVER-style).
K=1 is plain CDS. Seam errors depend on where the crop boundaries fall and
differ between grids; recognition errors repeat in every grid and survive.

Inputs (results/ijdar/dumps_mv; OpenOCR models run in deterministic FP32):
  {tag}_chunks_ltb_s8     stride-8 crop reads. Every stride-64 grid whose phase
                          is a multiple of 8 is a subset of them, because
                          chunk_offsets keeps x=0 and the right-aligned crop
  {tag}_rotate_ltb        stride-8 reads of the rotated portrait images
  {tag}_chunks_synth1_s8  synthetic development set (selection of K)
  smtr_tta_ltb            SMTR official long-text inference (view pad0) plus
                          three left-shifted and two rescaled views
  svtrv2line_ltb, unirec_ltb, svtrv2ctc_plainfull_ltb   whole-line readers
The label audit (results/ijdar/audit) and its four voters (results/nc/dumps,
the reads the audit was done with) are used for the corrected-label table.

  .venv/bin/python ijdar_consensus.py      # -> results/ijdar/consensus.json
"""
import json
import os
import random
import sys
from collections import Counter, defaultdict
from math import comb
from multiprocessing import Pool

from chunked_decode import chunk_offsets
from nc_common import LTB_BUCKETS3, align, levenshtein, read_jsonl, stitch_variant
from nc_error_taxonomy import error_runs

MV = "results/ijdar/dumps_mv"
OUT = "results/ijdar"
CW, STRIDE = 128, 64
# evenly spread phases of the stride-64 grid (multiples of 8); K=3 is the default
PHASES = {1: [0], 2: [0, 32], 3: [0, 24, 40], 4: [0, 16, 32, 48], 8: [0, 8, 16, 24, 32, 40, 48, 56]}
KS = (1, 2, 3, 4, 8)
TAGS = ["base", "seed2", "parseq", "svtrv2ctc", "svtrv2gtc", "trba", "crnn", "abinet", "vitstr"]
LEN_BINS = [(26, 30), (31, 35), (36, 45), (46, 55), (56, 70), (71, 200)]


def key(r):
    return (r["bucket"], r["id"])


def mean_conf(c):
    return sum(c) / len(c) if c else 0.0


def rover(hyps):
    """Character-level majority vote of transcriptions aligned to their medoid."""
    hyps = [h for h in hyps if h]
    if len(hyps) <= 1:
        return hyps[0] if hyps else ""
    sums = [sum(levenshtein(a, b) for b in hyps) for a in hyps]
    bi = sums.index(min(sums))
    bb, n = hyps[bi], len(hyps)
    cols = [Counter({c: 1}) for c in bb]  # votes per backbone position ("" = deletion)
    ins = [Counter() for _ in range(len(bb) + 1)]  # inserted strings before position j
    for hi, h in enumerate(hyps):
        if hi == bi:
            continue
        slot, last = {}, -1
        for op, i, j in align(bb, h):
            if op in ("=", "S"):
                cols[i][h[j]] += 1
                last = i
            elif op == "D":
                cols[i][""] += 1
                last = i
            else:
                slot.setdefault(last + 1, []).append(h[j])
        for s, cs in slot.items():
            ins[s]["".join(cs)] += 1
    out = []
    for j in range(len(bb) + 1):
        if ins[j]:
            s, c = ins[j].most_common(1)[0]
            if c > n / 2:
                out.append(s)
        if j < len(bb):
            out.append(cols[j].most_common(1)[0][0])
    return "".join(out)


def phase_grid(xs8, chunks8, w, phase, stride=STRIDE):
    pos = {x: i for i, x in enumerate(xs8)}
    want = chunk_offsets(w, CW, stride, phase)
    return [chunks8[pos[x]] for x in want], want


def phase_reads(xs8, chunks8, w):
    """{phase: (stitched text, mean confidence)} for the 8 phases."""
    out = {}
    for ph in PHASES[8]:
        t, c = stitch_variant(*phase_grid(xs8, chunks8, w, ph), mode="full")
        out[ph] = (t, mean_conf(c))
    return out


def consensus(reads, K):
    hyps = [reads[ph][0] for ph in PHASES[K]]
    return hyps[0] if K == 1 else rover(hyps)


def chunk_job(tag):
    """All K-grid predictions of one checkpoint, with and without the portrait rule.
    The orientation of a portrait image is chosen by the mean confidence of its
    phase-0 read (the published rule), then that orientation is read with K grids."""
    recs = read_jsonl(f"{MV}/{tag}_chunks_ltb_s8.jsonl.gz")
    rot_path = f"{MV}/{tag}_rotate_ltb.jsonl.gz"
    rots = {key(q): q for q in read_jsonl(rot_path)} if os.path.exists(rot_path) else None
    preds, ph0 = {}, {}
    for r in recs:
        k = key(r)
        reads = phase_reads(r["xs"], r["chunks"], r["w"])
        ph0[k] = reads[0][0]
        cand = [reads]
        if rots is not None and k in rots:
            q = rots[k]
            cand += [phase_reads(q[f"xs_{o}"], q[f"chunks_{o}"], q[f"w_{o}"]) for o in ("cw", "ccw")]
        best = max(cand, key=lambda rd: rd[0][1])
        for K in KS:
            preds.setdefault((K, False), {})[k] = consensus(reads, K)
            if rots is not None:
                preds.setdefault((K, True), {})[k] = consensus(best, K)
        for ph in PHASES[8]:  # every single grid (phase), no rotation
            preds.setdefault((f"ph{ph}", False), {})[k] = reads[ph][0]
    meta = {key(r): {"gt": r["gt"], "w": r["w"], "xs": r["xs"], "chunks": r["chunks"]} for r in recs} \
        if tag in ("base", "parseq", "svtrv2ctc") else None
    return tag, preds, meta


def ablation_job(tag="base"):
    """Stitcher variants, strides, and single-grid phases (no portrait rule), all from
    the stride-8 reads; the confidence-aware merge uses its dev-selected parameters
    (results/nc/stitch_ablation.json)."""
    recs = read_jsonl(f"{MV}/{tag}_chunks_ltb_s8.jsonl.gz")
    variants = {"concat": {"mode": "concat"}, "geometric": {"mode": "geometric"},
                "align, no fallback": {"mode": "align"}, "confidence merge": {"mode": "conf", "prior": 0.1, "tau": 0.85},
                "full": {"mode": "full"}}
    out = defaultdict(dict)
    for r in recs:
        k = key(r)
        for name, kw in variants.items():
            out[name][k] = stitch_variant(*phase_grid(r["xs"], r["chunks"], r["w"], 0), **kw)[0]
        for s in (32, 48, 64, 80, 96):
            out[f"stride {s}"][k] = stitch_variant(*phase_grid(r["xs"], r["chunks"], r["w"], 0, s), mode="full")[0]
    return dict(out)


def dev_job(tag):
    recs = read_jsonl(f"{MV}/{tag}_chunks_synth1_s8.jsonl.gz")
    out = {}
    for K in KS:
        ok = 0
        for r in recs:
            ok += consensus(phase_reads(r["xs"], r["chunks"], r["w"]), K) == r["gt"]
        out[K] = 100.0 * ok / len(recs)
    return tag, out, len(recs)


# ----------------------------------------------------------------- scoring
def acc_table(keys, pred, lab, bucket_of):
    by = defaultdict(lambda: [0, 0])
    for k in keys:
        by[bucket_of[k]][0] += 1
        by[bucket_of[k]][1] += pred[k] == lab[k]
    acc = {b: 100.0 * v[1] / v[0] for b, v in by.items()}
    if all(b in acc for b in LTB_BUCKETS3):
        n = {b: by[b][0] for b in LTB_BUCKETS3}
        acc["W"] = sum(acc[b] * n[b] for b in LTB_BUCKETS3) / sum(n.values())
        acc["A"] = sum(acc[b] for b in LTB_BUCKETS3) / 3
    acc["all"] = 100.0 * sum(v[1] for v in by.values()) / max(1, sum(v[0] for v in by.values()))
    return acc


def mcnemar(b, c):
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def paired(keys, pa, pb, lab, bucket_of, n_boot=10000):
    """Per bucket and overall: (only a correct, only b correct, exact McNemar p);
    bootstrap (resampling within buckets) mean and 95% CI of dW and dA."""
    by = {b: [k for k in keys if bucket_of[k] == b] for b in LTB_BUCKETS3}
    out = {}
    for b, ks in list(by.items()) + [("all", keys)]:
        x = sum(pa[k] == lab[k] and pb[k] != lab[k] for k in ks)
        y = sum(pa[k] != lab[k] and pb[k] == lab[k] for k in ks)
        out[b] = [x, y, mcnemar(x, y)]
    d = {b: [(pa[k] == lab[k]) - (pb[k] == lab[k]) for k in ks] for b, ks in by.items()}
    ntot = sum(len(v) for v in d.values())
    rng, dw, da = random.Random(0), [], []
    for _ in range(n_boot):
        m = {b: sum(v[rng.randrange(len(v))] for _ in v) / len(v) for b, v in d.items()}
        da.append(100 * sum(m.values()) / 3)
        dw.append(100 * sum(m[b] * len(d[b]) for b in d) / ntot)
    dw.sort()
    da.sort()
    lo, hi = int(0.025 * n_boot), int(0.975 * n_boot) - 1
    out["dW"] = [sum(dw) / n_boot, dw[lo], dw[hi]]
    out["dA"] = [sum(da) / n_boot, da[lo], da[hi]]
    return out


def strict_oracle(gt, texts, xs, w, minseg=3):
    """True if gt can be assembled from in-order pieces of the crop reads, each piece
    taken from a crop whose pixel span predicts it (+-3 chars + 15%) and at least
    minseg characters long except at the ends of the line."""
    L = len(gt)
    reach = [False] * (L + 1)
    reach[0] = True
    for t, x in zip(texts, xs):
        lo, hi = L * x / w, L * min(x + CW, w) / w
        d = 3 + 0.15 * (hi - lo)
        new = reach[:]
        for p in range(L):
            if not reach[p] or p < lo - d:
                continue
            q = p + 1
            while q <= L and q <= hi + d and gt[p:q] in t:
                if q - p >= minseg or q == L or p == 0:
                    new[q] = True
                q += 1
        reach = new
    return reach[L]


def with_rot(recs):
    out = {}
    for k, r in recs.items():
        cands = [r["read"]] + [r[f"read_{n}"] for n in ("cw", "ccw") if f"read_{n}" in r]
        out[k] = max(cands, key=lambda x: x[1])[0]
    return out


def smtr_preds(recs, views, rot):
    out = {}
    for k, r in recs.items():
        orients = [""] + (["_cw", "_ccw"] if rot and "read_cw_pad0" in r else [])
        o = max(orients, key=lambda o: r[f"read{o}_pad0"][1])
        hyps = [r[f"read{o}_{v}"][0] for v in views]
        out[k] = hyps[0] if len(hyps) == 1 else rover(hyps)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    cache = os.environ.get("CONSENSUS_CACHE")  # optional pickle of the per-image reads
    if cache and os.path.exists(cache):
        import pickle
        dev, abl, jobs = pickle.load(open(cache, "rb"))
    else:
        with Pool(min(len(TAGS) + 2, os.cpu_count() or 4)) as pool:
            dev = pool.map_async(dev_job, ["base", "parseq"])
            abl = pool.apply_async(ablation_job, ("base",))
            jobs = pool.map(chunk_job, TAGS)
            dev, abl = dev.get(), abl.get()
        if cache:
            import pickle
            pickle.dump((dev, abl, jobs), open(cache, "wb"))
    P, metas = {}, {}
    for tag, preds, meta in jobs:
        for (K, rot), p in preds.items():
            name = f"{tag} " + (K if isinstance(K, str) else f"K={K}") + (" +rot" if rot else "")
            P[name] = p
        if meta:
            metas[tag] = meta
    meta = metas["base"]
    keys = sorted(meta)
    gt = {k: meta[k]["gt"] for k in keys}
    bucket_of = {k: k[0] for k in keys}
    id2key = {k[1]: k for k in keys}

    sm = {key(r): r for r in read_jsonl(f"{MV}/smtr_tta_ltb.jsonl.gz")}
    views6 = ["pad0", "pad16", "pad32", "pad48", "sc0.9", "sc1.1"]
    P["smtr"] = smtr_preds(sm, ["pad0"], False)
    P["smtr +rot"] = smtr_preds(sm, ["pad0"], True)
    P["smtr +rot 4 shifts"] = smtr_preds(sm, views6[:4], True)
    P["smtr +rot 6 views"] = smtr_preds(sm, views6, True)
    for m in ("svtrv2line", "unirec"):
        recs = {key(r): r for r in read_jsonl(f"{MV}/{m}_ltb.jsonl.gz")}
        P[m] = {k: r["read"][0] for k, r in recs.items()}
        if m == "svtrv2line":
            P[m + " +rot"] = with_rot(recs)
    P["svtrv2ctc fullwidth"] = {key(r): r["pred"][0] for r in read_jsonl(f"{MV}/svtrv2ctc_plainfull_ltb.jsonl.gz")}
    for m, p in P.items():
        assert set(p) == set(keys), m

    # labels: audit verdicts, random-sample corrections, invalid images, unflagged images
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
    sub = json.load(open(f"{OUT}/audit/ltb_layout_subsets.json"))
    subsets = {s: [id2key[i] for i in sub[s]] for s in ("multi-crop", "portrait", "narrow-landscape")}

    res = {"dev": {t: {"n": n, "acc": a} for t, a, n in dev}}
    print("synthetic development set (word accuracy %), K grids:")
    for t, a, n in dev:
        print(f"  {t:10s} n={n} " + "  ".join(f"K={K} {a[K]:.2f}" for K in KS))

    # 1. all readers, original labels, per bucket
    res["acc"] = {m: acc_table(keys, p, gt, bucket_of) for m, p in P.items()}
    print("\nLTB word accuracy (%), original labels")
    for m in P:
        a = res["acc"][m]
        print(f"  {m:24s} " + " ".join(f"{a[b]:6.2f}" for b in LTB_BUCKETS3) + f" | W {a['W']:6.2f} A {a['A']:6.2f}")

    # 2. paired tests
    readers = [f"{t} K={K} +rot" for t in ("base", "seed2", "parseq", "svtrv2ctc", "svtrv2gtc") for K in (1, 3, 8)]
    readers += ["svtrv2line +rot", "unirec"]
    res["paired"] = {}
    print("\npaired tests (a-only/b-only per bucket, McNemar p; dW, dA with bootstrap 95% CI)")
    pairs = [(r, "smtr +rot") for r in readers] + [(f"{t} K=3 +rot", "smtr +rot 6 views")
                                                   for t in ("base", "seed2", "parseq", "svtrv2ctc", "svtrv2gtc")]
    pairs += [(f"{t} K=3 +rot", f"{t} K=1 +rot") for t in ("base", "seed2", "parseq", "svtrv2ctc", "svtrv2gtc")]
    pairs += [(f"{t} K=3", f"{t} K=1") for t in ("trba", "crnn", "abinet", "vitstr")]
    pairs += [("svtrv2ctc K=3 +rot", "svtrv2line +rot"), ("svtrv2ctc K=3 +rot", "unirec")]
    for a, b in pairs:
        r = paired(keys, P[a], P[b], gt, bucket_of)
        res["paired"][f"{a} | {b}"] = r
        print(f"  {a:20s} vs {b:20s} " + " ".join(f"{bk}:{r[bk][0]}/{r[bk][1]} p={r[bk][2]:.1e}" for bk in LTB_BUCKETS3 + ["all"])
              + f" dW {r['dW'][0]:+.2f} [{r['dW'][1]:+.2f},{r['dW'][2]:+.2f}] dA {r['dA'][0]:+.2f} [{r['dA'][1]:+.2f},{r['dA'][2]:+.2f}]")

    # 3. character level
    res["cer"] = {}
    print("\n1-NED / CER (%) per bucket")
    for m in ["smtr", "smtr +rot", "smtr +rot 6 views", "base K=1 +rot", "base K=3 +rot", "parseq K=1 +rot",
              "parseq K=3 +rot", "svtrv2ctc K=1 +rot", "svtrv2ctc K=3 +rot", "svtrv2ctc fullwidth",
              "svtrv2line +rot", "unirec"]:
        row = {}
        for b in LTB_BUCKETS3:
            ks = [k for k in keys if bucket_of[k] == b]
            ned = sum(1 - levenshtein(P[m][k], gt[k]) / max(len(gt[k]), len(P[m][k]), 1) for k in ks) / len(ks)
            cer = sum(levenshtein(P[m][k], gt[k]) for k in ks) / sum(len(gt[k]) for k in ks)
            row[b] = [100 * ned, 100 * cer]
        res["cer"][m] = row
        print(f"  {m:24s} " + "  ".join(f"{row[b][0]:5.1f}/{row[b][1]:5.1f}" for b in LTB_BUCKETS3))

    # 4. layout subsets
    res["subsets"] = {}
    print("\nlayout subsets: multi-crop per bucket + all | portrait | narrow")
    for m in ["smtr", "smtr +rot", "smtr +rot 6 views", "base K=1 +rot", "base K=3 +rot", "parseq K=1 +rot",
              "parseq K=3 +rot", "trba K=1", "trba K=3", "svtrv2ctc K=1 +rot", "svtrv2ctc K=3 +rot", "svtrv2line +rot"]:
        mc = acc_table(subsets["multi-crop"], P[m], gt, bucket_of)
        po = acc_table(subsets["portrait"], P[m], gt, bucket_of)["all"]
        na = acc_table(subsets["narrow-landscape"], P[m], gt, bucket_of)["all"]
        res["subsets"][m] = {"multi": mc, "portrait": po, "narrow": na}
        print(f"  {m:24s} " + " ".join(f"{mc[b]:6.2f}" for b in LTB_BUCKETS3) + f" all {mc['all']:6.2f} | {po:6.2f} | {na:6.2f}")

    # 5. accuracy vs length
    res["length_curve"] = {}
    for m in ["smtr +rot", "smtr +rot 6 views", "base K=3 +rot", "parseq K=3 +rot", "svtrv2ctc K=1 +rot",
              "svtrv2ctc K=3 +rot"]:
        row = []
        for lo, hi in LEN_BINS:
            ks = [k for k in keys if lo <= len(gt[k]) <= hi]
            row.append({"bin": f"{lo}-{hi}", "n": len(ks), "acc": 100 * sum(P[m][k] == gt[k] for k in ks) / len(ks)})
        res["length_curve"][m] = row
    print("\naccuracy vs length:", {m: [round(c["acc"], 1) for c in v] for m, v in res["length_curve"].items()})

    # 6. corrected labels, leave-one-voter-out, unflagged images
    sys.path.insert(0, ".")
    from ijdar_analysis import load_chunk_preds, portrait_rule  # the reads the audit voted with
    vp = {}
    for t, rot in (("base", True), ("parseq", True), ("trba", False)):
        p, _ = load_chunk_preds(t)
        vp[t] = portrait_rule(p, read_jsonl(f"results/nc/dumps/{t}_rotate_ltb.jsonl.gz")) if rot else \
            {k: v[0] for k, v in p.items()}
    vp["smtr"] = with_rot({key(r): r for r in read_jsonl("results/nc/dumps/smtr_ltb.jsonl.gz")})
    voters = ["smtr", "base", "parseq", "trba"]
    res["corrected"] = {}
    print(f"\ncorrected labels ({len(clean):,} valid images): original W/A | corrected W/A | LOVO dW | unflagged W/A")
    for m in ["smtr +rot", "smtr +rot 6 views", "base K=1 +rot", "base K=3 +rot", "seed2 K=1 +rot", "seed2 K=3 +rot",
              "parseq K=1 +rot", "parseq K=3 +rot", "svtrv2ctc K=1 +rot", "svtrv2ctc K=3 +rot", "svtrv2gtc K=3 +rot",
              "trba K=1", "trba K=3", "crnn K=3", "abinet K=3", "vitstr K=3", "svtrv2line +rot", "unirec"]:
        held = m.split()[0]
        others = [v for v in voters if v != held][:3]
        lab = dict(gt)
        for iid, j in judg.items():
            k = id2key[iid]
            if j["code"] in ("E", "B") and all(vp[v][k] == j["consensus"] for v in others):
                lab[k] = j["corrected"]
        for r in rand:
            if r.get("corrected"):
                lab[id2key[r["id"]]] = r["corrected"]
        o = acc_table(clean, P[m], gt, bucket_of)
        c = acc_table(clean, P[m], fixed, bucket_of)
        lv = acc_table(clean, P[m], lab, bucket_of)
        u = acc_table(unflag, P[m], gt, bucket_of)
        x = sum(P[m][k] == gt[k] and P["smtr +rot"][k] != gt[k] for k in unflag)
        y = sum(P[m][k] != gt[k] and P["smtr +rot"][k] == gt[k] for k in unflag)
        res["corrected"][m] = {"orig": o, "corr": c, "lovo_dW": lv["W"] - o["W"], "unflagged": u,
                               "voter": held in voters, "unflagged_vs_smtr": [x, y, mcnemar(x, y)]}
        print(f"  {m:24s} {o['W']:6.2f} {o['A']:6.2f} | {c['W']:6.2f} {c['A']:6.2f} | LOVO {lv['W'] - o['W']:+.2f} "
              f"(all flags {c['W'] - o['W']:+.2f}) | unflagged {u['W']:6.2f} {u['A']:6.2f} vs SMTR {x}/{y} p={mcnemar(x, y):.1e}")
    for m in ["smtr +rot 6 views", "svtrv2ctc K=3 +rot", "parseq K=3 +rot"]:
        r = paired(clean, P[m], P["smtr +rot"] if m != "svtrv2ctc K=3 +rot" else P["smtr +rot 6 views"], fixed, bucket_of)
        res["paired"][f"corrected: {m}"] = r

    # 7. stitcher / stride ablation and single-grid phases (base, no rotation)
    res["ablation"] = {}
    print("\nablation (base, no rotation)")
    for name, p in list(abl.items()) + [(f"phase {ph}", P[f"base ph{ph}"]) for ph in PHASES[8]]:
        a = acc_table(keys, p, gt, bucket_of)
        res["ablation"][name] = a
        print(f"  {name:24s} " + " ".join(f"{a[b]:6.2f}" for b in LTB_BUCKETS3) + f" | W {a['W']:6.2f} A {a['A']:6.2f}")

    # 8. mechanism (multi-crop images, no portrait rule)
    res["mechanism"] = {}
    print("\nmechanism (multi-crop images, no rotation)")
    for tag, mt in metas.items():
        multi = [k for k in keys if len(chunk_offsets(mt[k]["w"], CW, STRIDE, 0)) > 1]
        p1, p3, p8, p32 = (P[f"{tag} K=1"], P[f"{tag} K=3"], P[f"{tag} K=8"], P[f"{tag} ph32"])
        n = len(multi)
        orc = sum(strict_oracle(gt[k], [c[0] for c in phase_grid(mt[k]["xs"], mt[k]["chunks"], mt[k]["w"], 0)[0]],
                                chunk_offsets(mt[k]["w"], CW, STRIDE, 0), mt[k]["w"]) for k in multi)
        wrong = [k for k in multi if p1[k] != gt[k]]
        same = [k for k in wrong if p32[k] == p1[k]]
        row = {"n": n, "K1": 100 * sum(p1[k] == gt[k] for k in multi) / n,
               "K3": 100 * sum(p3[k] == gt[k] for k in multi) / n,
               "K8": 100 * sum(p8[k] == gt[k] for k in multi) / n,
               "oracle": 100 * orc / n, "errors_K1": len(wrong), "same_wrong_ph32": len(same),
               "K3_fixed": sum(p1[k] != gt[k] and p3[k] == gt[k] for k in multi),
               "K3_broken": sum(p1[k] == gt[k] and p3[k] != gt[k] for k in multi),
               "K3_fixed_of_same_wrong": sum(p3[k] == gt[k] for k in same)}
        for K, p in ((1, p1), (3, p3), (8, p8)):
            cnt = Counter()
            for k in multi:
                if p[k] != gt[k]:
                    cnt.update(set(lab for lab, *_ in error_runs(gt[k], p[k])))
            row[f"types K={K}"] = dict(cnt)
        res["mechanism"][tag] = row
        print(f"  {tag}: {json.dumps(row)}")

    json.dump(res, open(f"{OUT}/consensus.json", "w"), indent=1)
    print(f"\nwrote {OUT}/consensus.json")


if __name__ == "__main__":
    main()
