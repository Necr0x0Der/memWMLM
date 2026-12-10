#!/usr/bin/env bash
# Issue #22 runbook (record fidelity). Run from the repository root, one stage at a time:
#   experiments/issue-22-record-fidelity/run.sh <stage>
# Stages: data | baselines | smoke | train | controls | eval | analyze | ablations
set -euo pipefail

PY=${PY:-python3}
export PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH}
HERE=experiments/issue-22-record-fidelity
OUT=${OUT:-runs/record-fidelity}
SQUAD=runs/delta-rule/squad
BANKS=runs/delta-rule/banks-v2
SIZES=${SIZES:-"1 4 16"}
TRAIN=(--steps "${STEPS:-20000}" --val-every "${VAL_EVERY:-1000}")  # amendment 2026-12-05 (2): 4000 steps under-trained

case "${1:-}" in
  data)  # SQuAD v1.1 rows exactly as in issue #6 (same filter, same alias-leakage control against banks-v2)
    mkdir -p "$SQUAD"
    for f in train-v1.1.json dev-v1.1.json; do
      [ -f "$SQUAD/$f" ] || curl -sSfL -o "$SQUAD/$f" "https://rajpurkar.github.io/SQuAD-explorer/dataset/$f"
    done
    $PY experiments/issue-6-delta-rule-memory/prepare_squad.py
    ;;
  baselines)  # frozen Qwen, prompts of #5 / #6: closed-book and passage in context on the same 1,024 questions
    $PY experiments/issue-6-delta-rule-memory/run_banks.py --banks-dir "$BANKS" \
      --conditions closed_book,oracle_passage --ladder 1 --output-dir "$OUT/baselines"
    ;;
  smoke)  # a few steps and 32 questions: checks the pipeline end to end; outputs go to $OUT/smoke
    $PY "$HERE/train.py" "${TRAIN[@]}" --memory-tokens 4 --steps 20 --val-rows 32 --val-every 10 --output "$OUT/smoke/record.pt"
    $PY "$HERE/eval.py" --checkpoint "$OUT/smoke/record.pt" --limit 32 --reconstruct 8 \
      --conditions record,null_record,shuffled_record,counterfactual_record,no_record --output-dir "$OUT/smoke/eval"
    ;;
  train)  # primary grid, seed 0
    for m in $SIZES; do
      $PY "$HERE/train.py" "${TRAIN[@]}" --memory-tokens "$m" --output "$OUT/m$m/record.pt" 2>&1 | tee "$OUT/m$m.train.log"
    done
    ;;
  controls)  # secondary, m = 4: (a) no reconstruction objective; (b) two-stage, writer never trained on answers
    $PY "$HERE/train.py" "${TRAIN[@]}" --memory-tokens 4 --lambda-rec 0 --output "$OUT/m4-qa-only/record.pt" \
      2>&1 | tee "$OUT/m4-qa-only.train.log"
    $PY "$HERE/train.py" "${TRAIN[@]}" --memory-tokens 4 --lambda-qa 0 --output "$OUT/m4-rec-only/record.pt" \
      2>&1 | tee "$OUT/m4-rec-only.train.log"
    $PY "$HERE/train.py" "${TRAIN[@]}" --memory-tokens 4 --init "$OUT/m4-rec-only/record.pt" --freeze-writer --lambda-rec 0 \
      --output "$OUT/m4-two-stage/record.pt" 2>&1 | tee "$OUT/m4-two-stage.train.log"
    ;;
  eval)
    for run in $(for m in $SIZES; do echo "m$m"; done) ${EXTRA_RUNS:-m4-qa-only m4-two-stage}; do
      [ -f "$OUT/$run/record.pt" ] || { echo "skip $run (no checkpoint)"; continue; }
      $PY "$HERE/eval.py" --checkpoint "$OUT/$run/record.pt" --reconstruct 64 --output-dir "$OUT/$run/eval"
      $PY "$HERE/eval.py" --checkpoint "$OUT/$run/record.pt" --data squad \
        --conditions record,null_record,shuffled_record,closed_book,text_passage --output-dir "$OUT/$run/eval-squad"
    done
    ;;
  analyze)
    args=(); squad=()
    for m in $SIZES; do args+=(--run "$m=$OUT/m$m/eval"); squad+=(--run "$m=$OUT/m$m/eval-squad"); done
    $PY "$HERE/analyze.py" --baselines "$OUT/baselines" "${args[@]}" --output "$OUT/analysis.md"
    $PY "$HERE/analyze.py" --title "SQuAD dev, in-domain" --no-decision "${squad[@]}" --output "$OUT/analysis-squad.md"
    for ctl in m4-qa-only m4-two-stage; do  # control analyses
      [ -d "$OUT/$ctl/eval" ] || continue
      $PY "$HERE/analyze.py" --baselines "$OUT/baselines" --no-decision --title "control $ctl" \
        --run "4=$OUT/$ctl/eval" --pair "$OUT/m4/eval" "$OUT/$ctl/eval" --output "$OUT/analysis-$ctl.md"
      $PY "$HERE/analyze.py" --no-decision --title "control $ctl, SQuAD dev" \
        --run "4=$OUT/$ctl/eval-squad" --pair "$OUT/m4/eval-squad" "$OUT/$ctl/eval-squad" \
        --output "$OUT/analysis-$ctl-squad.md"
    done
    ;;
  ablations)  # 2026-12-06/07, m = 16, 20k steps: (1) train = test on the banks-v2 eval passages; (2) TriviaQA-train
    for kind in overfit trivia; do
      d=runs/record-fidelity-$kind
      flag=(); [ "$kind" = overfit ] && flag=(--eval-as-train)
      [ -f "$d/data/train.jsonl" ] || $PY "$HERE/prepare_trivia_train.py" "${flag[@]}" --output "$d/data"
      val=(); [ "$kind" = overfit ] && val=(--val-rows 1024)
      $PY "$HERE/train.py" "${TRAIN[@]}" --data "$d/data" --memory-tokens 16 "${val[@]}" --output "$d/m16/record.pt" \
        2>&1 | tee "$d/m16.train.log"
      $PY "$HERE/eval.py" --checkpoint "$d/m16/record.pt" --reconstruct 64 --output-dir "$d/m16/eval"
      $PY "$HERE/analyze.py" --baselines runs/record-fidelity/baselines --no-decision --title "ablation $kind, m16" \
        --run "16=$d/m16/eval" --pair "$d/m16/eval" runs/record-fidelity-20k/m16/eval --output "$d/analysis.md"
    done
    ;;
  *)
    sed -n '2,5p' "$0"; exit 1 ;;
esac
