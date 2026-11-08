"""Write stride-64 (phase 0) views of the stride-8 dumps in results/ijdar/dumps_mv, in
the format of nc_dump.py, so that the single-grid scripts (nc_gate_sweep.py) score
exactly the reads used for multi-grid consensus.

  .venv/bin/python ijdar_s64_view.py && \
  .venv/bin/python nc_gate_sweep.py --tag base --dumps results/ijdar/dumps_s64view \
      --out results/ijdar/gate_sweep_{tag}.json
"""
import os

from chunked_decode import chunk_offsets
from nc_common import read_jsonl, write_jsonl

SRC, DST = "results/ijdar/dumps_mv", "results/ijdar/dumps_s64view"


def view(r):
    pos = {x: i for i, x in enumerate(r["xs"])}
    xs = chunk_offsets(r["w"], 128, 64, 0)
    return dict(r, xs=xs, chunks=[r["chunks"][pos[x]] for x in xs])


def main():
    os.makedirs(DST, exist_ok=True)
    for name in ("base_gate_all", "base_chunks_ltb"):
        recs = [view(r) for r in read_jsonl(f"{SRC}/{name}_s8.jsonl.gz")]
        write_jsonl(f"{DST}/{name}_s64.jsonl.gz", recs)
        print(f"{name}: {len(recs)} records")
    link = f"{DST}/base_decoder_ltb.jsonl.gz"  # plain (squeezed) LTB reads of the first run
    if not os.path.exists(link):
        os.symlink(os.path.abspath("results/nc/dumps/base_decoder_ltb.jsonl.gz"), link)


if __name__ == "__main__":
    main()
