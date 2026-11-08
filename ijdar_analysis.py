"""Analyses for the IJDAR long-text paper, all on CPU from existing dumps.

  1. head-to-head: SMTR re-evaluated with our scoring code (nc_smtr_dump.py)
     vs chunk-decode-stitch, with and without the portrait rule for BOTH
  2. LTB audit: split LTB into multi-crop (aspect-preserved width > 128 px),
     portrait (h > w), and narrow landscape single-crop images; accuracy of
     every reader on each subset
  3. accuracy vs ground-truth length in fine bins
  4. consensus disagreements: images where several independent readers
     return the SAME string that differs from the ground truth (candidate
     label errors; listed for visual inspection)
  5. complementarity of SMTR and chunked decoding (oracle union, agreement)

  .venv/bin/python ijdar_analysis.py            # writes results/ijdar/*.json
"""
import json
import os
from collections import Counter, defaultdict

from nc_common import LTB_BUCKETS3, read_jsonl, stitch_variant
from eval_ltb import levenshtein

D = "results/nc/dumps"
OUT = "results/ijdar"
CHUNK_MODELS = ["base", "seed2", "parseq", "trba", "crnn", "abinet", "vitstr", "svtrv2ctc", "svtrv2gtc"]
ROT_MODELS = ["base", "seed2", "parseq", "svtrv2ctc", "svtrv2gtc"]
NAMES = {"base": "Ours (base)", "seed2": "Ours (seed2)", "parseq": "PARSeq",
         "trba": "TRBA", "crnn": "CRNN", "abinet": "ABINet", "vitstr": "ViTSTR",
         "smtr": "SMTR"}
LEN_BINS = [(26, 30), (31, 35), (36, 45), (46, 55), (56, 70), (71, 200)]


def mean_conf(c):
    return sum(c) / len(c) if c else 0.0


def key(r):
    return (r["bucket"], r["id"])


def load_chunk_preds(tag):
    recs = read_jsonl(f"{D}/{tag}_chunks_ltb_s64.jsonl.gz")
    preds = {key(r): stitch_variant(r["chunks"], r["xs"], mode="full") for r in recs}
    meta = {key(r): r for r in recs}
    return preds, meta


def portrait_rule(preds, rot_recs):
    out = {k: v[0] for k, v in preds.items()}
    for q in rot_recs:
        k = key(q)
        cands = [preds[k],
                 stitch_variant(q["chunks_cw"], q["xs_cw"], mode="full"),
                 stitch_variant(q["chunks_ccw"], q["xs_ccw"], mode="full")]
        out[k] = max(cands, key=lambda x: mean_conf(x[1]))[0]
    return out


def score(keys, pred, gt, bucket_of):
    by = defaultdict(lambda: [0, 0])
    for k in keys:
        b = by[bucket_of[k]]
        b[0] += 1
        b[1] += pred[k] == gt[k]
    res = {b: 100.0 * v[1] / v[0] for b, v in by.items() if v[0]}
    ns = {b: v[0] for b, v in by.items()}
    if all(b in res for b in LTB_BUCKETS3):
        res["A-Avg"] = sum(res[b] for b in LTB_BUCKETS3) / 3
        res["W-Avg"] = sum(res[b] * ns[b] for b in LTB_BUCKETS3) / sum(ns[b] for b in LTB_BUCKETS3)
    tot = sum(v[1] for v in by.values())
    res["all"] = 100.0 * tot / max(sum(ns.values()), 1)
    res["n"] = sum(ns.values())
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    preds_all, meta = {}, None
    for tag in CHUNK_MODELS:
        p, m = load_chunk_preds(tag)
        meta = meta or m
        preds_all[tag] = {k: v[0] for k, v in p.items()}
        if tag in ROT_MODELS:
            rot = read_jsonl(f"{D}/{tag}_rotate_ltb.jsonl.gz")
            preds_all[tag + "+rot"] = portrait_rule(p, rot)
    portrait = {key(q) for q in read_jsonl(f"{D}/base_rotate_ltb.jsonl.gz")}

    smtr_path = f"{D}/smtr_ltb.jsonl.gz"
    have_smtr = os.path.exists(smtr_path)
    if have_smtr:
        sm = {key(r): r for r in read_jsonl(smtr_path)}
        assert set(sm) == set(meta), "SMTR dump does not cover LTB"
        preds_all["smtr"] = {k: r["read"][0] for k, r in sm.items()}
        rot = {}
        for k, r in sm.items():
            cands = [r["read"]] + [r[f"read_{n}"] for n in ("cw", "ccw") if f"read_{n}" in r]
            rot[k] = max(cands, key=lambda x: x[1])[0]
        preds_all["smtr+rot"] = rot
        sm_portrait = {k for k, r in sm.items() if "read_cw" in r}
        assert sm_portrait == portrait, (len(sm_portrait), len(portrait))

    gt = {k: r["gt"] for k, r in meta.items()}
    bucket_of = {k: k[0] for k in meta}
    keys = sorted(meta)
    multi = [k for k in keys if meta[k]["w"] > 128]
    port = [k for k in keys if k in portrait]
    narrow = [k for k in keys if meta[k]["w"] <= 128 and k not in portrait]
    assert all(meta[k]["w"] <= 128 for k in port)
    subsets = {"all": keys, "multi-crop": multi, "portrait": port, "narrow-landscape": narrow}

    with open(f"{OUT}/audit/ltb_layout_subsets.json", "w") as f:
        json.dump({"note": "LTB layout subsets by image size only: multi-crop = aspect-preserved "
                           "width at height 32 > 128 px; portrait = height > width; "
                           "narrow-landscape = the rest (fits one 128-px crop)",
                   **{s_: [k[1] for k in ks] for s_, ks in subsets.items() if s_ != "all"}}, f, indent=0)
    res = {"subset_sizes": {s: {b: sum(bucket_of[k] == b for k in ks) for b in LTB_BUCKETS3}
                            for s, ks in subsets.items()},
           "models": {}}
    print("subset sizes:", res["subset_sizes"])
    order = ["smtr", "smtr+rot"] * have_smtr + ["base", "base+rot", "seed2", "seed2+rot",
                                                 "parseq", "parseq+rot", "trba", "crnn",
                                                 "abinet", "vitstr",
                                                 "svtrv2ctc", "svtrv2ctc+rot", "svtrv2gtc", "svtrv2gtc+rot"]
    print(f"\n{'model':12s} | {'subset':17s} {'26-35':>6s} {'36-55':>6s} {'56+':>6s} {'W':>6s} {'A':>6s} {'all':>6s}")
    for m in order:
        res["models"][m] = {}
        for s, ks in subsets.items():
            r = score(ks, preds_all[m], gt, bucket_of)
            res["models"][m][s] = r
            cells = " ".join(f"{r.get(b, float('nan')):6.2f}" for b in LTB_BUCKETS3)
            print(f"{m:12s} | {s:17s} {cells} {r.get('W-Avg', float('nan')):6.2f} "
                  f"{r.get('A-Avg', float('nan')):6.2f} {r['all']:6.2f}")

    # accuracy vs length
    curve = {}
    for m in order:
        row = []
        for lo, hi in LEN_BINS:
            ks = [k for k in keys if lo <= len(gt[k]) <= hi]
            row.append({"bin": f"{lo}-{hi}", "n": len(ks),
                        "acc": 100.0 * sum(preds_all[m][k] == gt[k] for k in ks) / len(ks),
                        "acc_multi": 100.0 * sum(preds_all[m][k] == gt[k] for k in ks if k in set(multi))
                        / max(sum(1 for k in ks if k in set(multi)), 1)})
        curve[m] = row
    res["length_curve"] = curve
    print("\naccuracy vs GT length (all / multi-crop only)")
    print(f"{'model':12s} " + " ".join(f"{lo}-{hi}".rjust(13) for lo, hi in LEN_BINS))
    for m in order:
        print(f"{m:12s} " + " ".join(f"{c['acc']:6.1f}/{c['acc_multi']:5.1f}" for c in curve[m]))
    print("bin n:", [c["n"] for c in curve[order[0]]])

    # consensus disagreements: >= 3 of the independent strong readers agree on a
    # string != GT (seed2 is not independent of base in architecture, so the
    # voters are SMTR, base, PARSeq, TRBA; all with portrait rule where available)
    voters = (["smtr+rot"] if have_smtr else []) + ["base+rot", "parseq+rot", "trba"]
    cons, cons_keys = [], []
    for k in keys:
        votes = Counter(preds_all[v][k] for v in voters)
        s, c = votes.most_common(1)[0]
        if c >= 3 and s != gt[k]:
            cons.append({"bucket": k[0], "id": k[1], "gt": gt[k], "consensus": s, "votes": c,
                         "ed": levenshtein(s, gt[k])})
            cons_keys.append(k)
    edc = Counter(min(x["ed"], 4) for x in cons)
    res["consensus"] = {"voters": voters, "n": len(cons), "by_ed": dict(edc),
                        "by_bucket": dict(Counter(x["bucket"] for x in cons))}
    print(f"\nconsensus != GT ({'/'.join(voters)}, >=3 agree): {len(cons)} images; "
          f"ED dist {dict(sorted(edc.items()))}; by bucket {res['consensus']['by_bucket']}")
    with open(f"{OUT}/consensus_disagreements.json", "w") as f:
        json.dump(cons, f, indent=1)

    # corrected labels (visual audit: results/ijdar/audit/*.json). Codes of the
    # agreement audit: E = label wrong, readers right; B = label and readers
    # wrong (corrected by hand); G = label is not the text of the image
    # (invalid, removed); M = readers wrong, label right; A = ambiguous.
    judg = json.load(open(f"{OUT}/audit/consensus_judgments.json"))
    rand = json.load(open(f"{OUT}/audit/random200.json"))["records"]
    id2key = {k[1]: k for k in keys}
    fixed, invalid = dict(gt), set()
    for iid, j in judg.items():
        if j["code"] in ("E", "B"):
            fixed[id2key[iid]] = j["corrected"]
        elif j["code"] == "G":
            invalid.add(id2key[iid])
    for r in rand:
        if r.get("corrected"):
            fixed[id2key[r["id"]]] = r["corrected"]
    n_fix = sum(fixed[k] != gt[k] for k in keys)
    clean = [k for k in keys if k not in invalid]
    unjudged = [k for k in cons_keys if k[1] not in judg]
    print(f"\ncorrected labels: {n_fix} changed, {len(invalid)} invalid removed; "
          f"{len(unjudged)} consensus candidates not yet judged")
    res["corrected"] = {"n_changed": n_fix, "n_invalid": len(invalid), "n_clean": len(clean),
                        "unjudged": [k[1] for k in unjudged], "models": {}}
    for m in order:
        r = score(clean, preds_all[m], fixed, bucket_of)
        res["corrected"]["models"][m] = r
        print(f"{m:12s} corrected: {r['26-35']:6.2f} {r['36-55']:6.2f} {r['56+']:6.2f} "
              f"W {r['W-Avg']:6.2f} A {r['A-Avg']:6.2f}")
    with open(f"{OUT}/audit/ltb_corrected_labels.json", "w") as f:
        json.dump({"note": "LTB labels after the visual audit (36-char protocol). "
                           "status: corrected | invalid | original",
                   "labels": {k[1]: {"bucket": k[0], "original": gt[k], "label": fixed[k],
                                     "status": "invalid" if k in invalid else
                                     ("corrected" if fixed[k] != gt[k] else "original")}
                              for k in keys}}, f, indent=0)

    # complementarity
    if have_smtr:
        comp = {}
        for m in ["base+rot", "parseq+rot"]:
            both = sum(preds_all[m][k] == gt[k] and preds_all["smtr+rot"][k] == gt[k] for k in keys)
            only_c = sum(preds_all[m][k] == gt[k] and preds_all["smtr+rot"][k] != gt[k] for k in keys)
            only_s = sum(preds_all[m][k] != gt[k] and preds_all["smtr+rot"][k] == gt[k] for k in keys)
            union = {k: gt[k] if (preds_all[m][k] == gt[k] or preds_all["smtr+rot"][k] == gt[k])
                     else preds_all[m][k] for k in keys}
            comp[m] = {"both": both, "only_chunk": only_c, "only_smtr": only_s,
                       "oracle_union": score(keys, union, gt, bucket_of)}
            print(f"{m} vs smtr+rot: both {both}, only chunk {only_c}, only smtr {only_s}, "
                  f"oracle union W {comp[m]['oracle_union']['W-Avg']:.2f} A {comp[m]['oracle_union']['A-Avg']:.2f}")
        res["complementarity"] = comp

        # paired comparison with SMTR on the same images: exact McNemar test per
        # bucket and over all images, plus a bootstrap 95% CI of the W-Avg and
        # A-Avg differences (10k resamples within buckets), on both label sets
        import random
        from math import comb

        def mcnemar(b, c):
            n, k = b + c, min(b, c)
            return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0

        sig = {}
        for labels_name, lab, ks in (("original", gt, keys), ("corrected", fixed, clean)):
            for m in ["base+rot", "seed2+rot", "parseq+rot", "svtrv2ctc+rot", "svtrv2gtc+rot", "base", "parseq"]:
                row = {}
                for b_name in LTB_BUCKETS3 + ["all"]:
                    sub = [k for k in ks if b_name == "all" or bucket_of[k] == b_name]
                    b = sum(preds_all[m][k] == lab[k] and preds_all["smtr+rot" if "+rot" in m else "smtr"][k] != lab[k] for k in sub)
                    c = sum(preds_all[m][k] != lab[k] and preds_all["smtr+rot" if "+rot" in m else "smtr"][k] == lab[k] for k in sub)
                    row[b_name] = {"chunk_only": b, "smtr_only": c, "p": mcnemar(b, c)}
                ref = "smtr+rot" if "+rot" in m else "smtr"
                by_b = {bn: [k for k in ks if bucket_of[k] == bn] for bn in LTB_BUCKETS3}
                rng = random.Random(0)
                dw, da = [], []
                for _ in range(10000):
                    accs = {}
                    for bn, sub in by_b.items():
                        smp = [sub[rng.randrange(len(sub))] for _ in sub]
                        accs[bn] = (sum(preds_all[m][k] == lab[k] for k in smp) -
                                    sum(preds_all[ref][k] == lab[k] for k in smp)) / len(smp) * 100
                    nb = {bn: len(sub) for bn, sub in by_b.items()}
                    dw.append(sum(accs[bn] * nb[bn] for bn in nb) / sum(nb.values()))
                    da.append(sum(accs.values()) / 3)
                dw.sort(); da.sort()
                row["dW_ci"] = [dw[250], dw[9750]]
                row["dA_ci"] = [da[250], da[9750]]
                sig[f"{labels_name}/{m}_vs_{ref}"] = row
                print(f"{labels_name:9s} {m:11s} vs {ref:9s}: " +
                      " ".join(f"{bn} {row[bn]['chunk_only']}/{row[bn]['smtr_only']} p={row[bn]['p']:.2g}"
                               for bn in LTB_BUCKETS3 + ["all"]) +
                      f"  dW CI [{row['dW_ci'][0]:.2f},{row['dW_ci'][1]:.2f}] dA CI [{row['dA_ci'][0]:.2f},{row['dA_ci'][1]:.2f}]")
        res["significance"] = sig

    with open(f"{OUT}/analysis.json", "w") as f:
        json.dump(res, f, indent=1)
    print(f"\nwrote {OUT}/analysis.json")


if __name__ == "__main__":
    main()
