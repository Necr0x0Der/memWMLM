#!/usr/bin/env bash
# Run one diagnostic stage from any working directory. Outputs must be new.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
DATA=${DATA:-runs/semantic-memory-search/stage-a/diagnostic-data}
CKPT=${CKPT:-runs/semantic-memory-search/stage-a/train-concat-address-loss-1000/best.pt}
DIAG_ROOT=${DIAG_ROOT:-runs/semantic-memory-search/stage-a/read-diagnosis-20261224}
PYTHON=${PYTHON:-.venv/bin/python}
DEVICE=${DEVICE:-cuda}
experiment=experiments/semantic-memory-search
evaluation=("$PYTHON" -u "$experiment/run.py" evaluate --data "$DATA" --checkpoint "$CKPT"
  --device "$DEVICE" --question-set direct --questions-per-state 0
  --max-new-tokens 64 --max-length 4096)
case "${1:-}" in
  1)
    "${evaluation[@]}" --output "$DIAG_ROOT/text-validation" --split validation --limit 16 \
      --conditions full_context,no_source
    ;;
  2)
    for split in train validation; do
      "${evaluation[@]}" --output "$DIAG_ROOT/memory-$split" --split "$split" --limit 16 \
        --conditions memory,null,shuffled,oracle,oracle_null,oracle_shuffled
    done
    ;;
  3|5)
    layers=(0 1 2 3)
    location=early
    if [[ "$1" == 5 ]]; then
      layers=(12 13 14 15)
      location=middle
    fi
    for values in free writer; do
      "$PYTHON" -u "$experiment/capacity.py" --data "$DATA" \
        --output "$DIAG_ROOT/capacity-$values-$location" --device "$DEVICE" \
        --values "$values" --layers "${layers[@]}" --world 0 \
        --steps 100 --eval-every 50 --lr 1e-4 --seed 42 --max-new-tokens 64
    done
    ;;
  4)
    "${evaluation[@]}" --output "$DIAG_ROOT/attention-validation" --split validation --limit 2 \
      --conditions memory,null,shuffled,oracle --diagnostics
    ;;
  *)
    printf '%s\n' 'Usage: bash diagnostic_steps.sh {1|2|3|4|5}' \
      '1 text; 2 checkpoint/full-bank/oracle; 3 free-values/writer; 4 attention; 5 middle layers'
    exit 2
    ;;
esac
