#!/usr/bin/env bash
# All GPU reads and CPU analyses of the multi-grid consensus revision (IJDAR paper).
# Run from code/. Reads go to results/ijdar/dumps_mv; finished outputs are skipped.
set -u
OUT=results/ijdar/dumps_mv; LOG=logs/ijdar_mv; mkdir -p "$OUT" "$LOG"
PY=.venv/bin/python; PYO=../external/.venv-openocr/bin/python
BASE=checkpoints/base_union14m_grid_fs8_best.pt; SEED2=checkpoints/base_union14m_grid_fs8_seed2_best.pt
run() { local name=$1; shift; local tgt=$1; shift
  if [[ -s "$tgt" ]]; then echo "skip $name"; return; fi
  echo "$(date +%T) start $name"; "$@" > "$LOG/$name.log" 2>&1 && echo "$(date +%T) done $name" || echo "$(date +%T) FAILED $name"; }
for m in base:ours:$BASE seed2:ours:$SEED2 parseq:hub:parseq trba:hub:trba crnn:hub:crnn abinet:hub:abinet vitstr:hub:vitstr; do
  tag=${m%%:*}; model=${m#*:}
  run ${tag}_ltb $OUT/${tag}_chunks_ltb_s8.jsonl.gz $PY nc_dump.py --model $model --tag $tag --mode chunks --src ltb --strides 8 --amp --out_dir $OUT
done
for m in base:ours:$BASE parseq:hub:parseq; do
  tag=${m%%:*}; model=${m#*:}
  run ${tag}_synth $OUT/${tag}_chunks_synth1_s8.jsonl.gz $PY nc_dump.py --model $model --tag $tag --mode chunks --src synth --synth_seed 1 --strides 8 --amp --out_dir $OUT
done
for m in base:ours:$BASE seed2:ours:$SEED2 parseq:hub:parseq; do
  tag=${m%%:*}; model=${m#*:}
  run ${tag}_rot $OUT/${tag}_rotate_ltb.jsonl.gz $PY ijdar_mv_reads.py rotate --model $model --tag $tag --src ltb --amp
done
run base_gate   $OUT/base_gate_all_s8.jsonl.gz $PY nc_dump.py --model ours:$BASE --tag base --mode gate --src all --strides 8 --amp --out_dir $OUT
run base_rotall $OUT/base_rotate_all.jsonl.gz  $PY ijdar_mv_reads.py rotate --model ours:$BASE --tag base --src all --amp
run svtrv2      $OUT/svtrv2ctc_chunks_ltb_s8.jsonl.gz $PYO ijdar_mv_reads.py svtrv2
run smtr_views  $OUT/smtr_tta_ltb.jsonl.gz     $PYO ijdar_mv_reads.py smtr
run svtrv2line  $OUT/svtrv2line_ltb.jsonl.gz   $PYO ijdar_mv_reads.py lines --model svtrv2line
run unirec      $OUT/unirec_ltb.jsonl.gz       $PYO ijdar_mv_reads.py lines --model unirec
# CPU: every LTB table, the width-gate sweep, the short-text check, figures; GPU: timing
$PY ijdar_consensus.py > $LOG/consensus.log
$PY ijdar_s64_view.py && $PY nc_gate_sweep.py --tag base --dumps results/ijdar/dumps_s64view --out "results/ijdar/gate_sweep_{tag}.json"
$PY ijdar_short_text.py
$PY make_ijdar_length_figure.py && $PY make_ijdar_consensus_figure.py --tag base
$PY ijdar_cost.py
