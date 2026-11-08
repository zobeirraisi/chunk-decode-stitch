"""Wall-clock cost of plain decoding, single-grid CDS (K=1), and multi-grid
consensus (K=3, K=8) for the base recognizer on LTB (150 images per bucket after
5 warm-up images, as in chunked_cost.py). The four methods are timed on the same
image one after the other, in an order that rotates from image to image, so that
load from other processes on the GPU affects all of them alike; we report the
median time per image. The crops of the K grids (which share their first and
last crop) are read in one batch, then each grid is stitched and the K reads are
combined by the vote.

  .venv/bin/python ijdar_cost.py      # -> results/ijdar/cost.json
"""
import json
import statistics
import time

import torch
from PIL import Image

from chunked_cost import DEVICE, time_plain
from chunked_decode import TO_TENSOR, chunk_offsets, stitch
from eval_ltb import MAX_DECODE_LEN, extend_decoder_pe
from eval_u14m import load
from ijdar_consensus import PHASES, rover
from ltb_data import load_bucket, resize_aspect_preserving

LTB = "../data/ltb"
CKPT = "checkpoints/base_union14m_grid_fs8_best.pt"


@torch.no_grad()
def time_kgrid(model, conv, path, K, amp=True):
    img = Image.open(path).convert("RGB")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    resized = resize_aspect_preserving(img)
    w = resized.size[0]
    grids = [chunk_offsets(w, 128, 64, ph) for ph in PHASES[K]]
    xs_all = sorted(set(x for g in grids for x in g))
    crops = []
    for x in xs_all:
        c = resized.crop((x, 0, min(x + 128, w), 32))
        if c.size[0] < 128:
            c = c.resize((128, 32), Image.BILINEAR)
        crops.append(TO_TENSOR(c))
    with torch.autocast("cuda", enabled=amp):
        preds = model.greedy_decode(torch.stack(crops).to(DEVICE), conv.SOS, conv.EOS, max_len=30)
    texts = dict(zip(xs_all, (conv.decode(p.tolist()) for p in preds)))
    hyps = [stitch([texts[x] for x in g], g, 128) for g in grids]
    _ = hyps[0] if K == 1 else rover(hyps)
    torch.cuda.synchronize()
    return time.perf_counter() - t0, len(xs_all)


def main():
    model, conv, _ = load(CKPT)
    model.to(DEVICE).eval()
    extend_decoder_pe(model, MAX_DECODE_LEN, train_len=conv.max_len + 2, scale_mode="none")
    methods = ["plain", "K=1", "K=3", "K=8"]
    run = {"plain": lambda p: (time_plain(model, conv, p, True)[0], 1)}
    run.update({f"K={K}": (lambda p, K=K: time_kgrid(model, conv, p, K)) for K in (1, 3, 8)})
    res = {}
    for bucket in ("26-35", "36-55", "56+"):
        samples = load_bucket(LTB, bucket)[:155]
        for p, _ in samples[:5]:
            for m in methods:
                run[m](p)
        times, crops = {m: [] for m in methods}, {m: [] for m in methods}
        for n, (p, _) in enumerate(samples[5:]):
            for m in methods[n % 4:] + methods[:n % 4]:
                t, c = run[m](p)
                times[m].append(1000 * t)
                crops[m].append(c)
        res[bucket] = {m: {"median_ms": statistics.median(times[m]), "mean_ms": statistics.mean(times[m]),
                           "crops": statistics.mean(crops[m])} for m in methods}
        print(bucket, "  ".join(f"{m} {v['median_ms']:.1f}ms ({v['crops']:.1f} crops)" for m, v in res[bucket].items()),
              flush=True)
    json.dump(res, open("results/ijdar/cost.json", "w"), indent=1)


if __name__ == "__main__":
    main()
