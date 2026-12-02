#!/usr/bin/env bash
# Issue #6 original experiment and corrections (2026-11-11 -> 11-18). Usage: run_original.sh <step> [args]
# Merged 2026-12-02 from one script per step; each step's commands are unchanged (queue-1116 calls step v1-expand).
# Steps, in the order they were run: v1-global sweep-frozen sweep-frozen-refine sweep-write-params v2 v1-expand queue-1116 4b 4b-sweeps capacity capacity-sens expand-fixed
set -euo pipefail
cd "$(dirname "$0")/../.."

# Global-memory Variant 1 runs (README amendment 2026-11-13). Usage: run_original.sh v1-global SEED [frozen]
step_v1_global() {
  PY=.venv/bin/python
  T=experiments/issue-6-delta-rule-memory/train_v1_global.py
  O=runs/delta-rule/global-v1/runs
  s=$1
  D=(--rule delta --beta 0.5)
  H=(--rule hebbian --beta 1 --beta-norm tokens)
  if [[ "${2:-}" == frozen ]]; then
    "$PY" "$T" --output-dir $O/frozen-delta-g0.3 --stage frozen "${D[@]}" --gate 0.3 --references
    "$PY" "$T" --output-dir $O/frozen-hebb-g2 --stage frozen "${H[@]}" --gate 2
    "$PY" "$T" --output-dir $O/frozen-hebb-g4 --stage frozen "${H[@]}" --gate 4
  fi
  "$PY" "$T" --output-dir $O/gate-delta-s$s --stage gate "${D[@]}" --gate 0.3 --seed $s
  "$PY" "$T" --output-dir $O/gate-hebb-s$s --stage gate "${H[@]}" --gate 2 --seed $s
  "$PY" "$T" --output-dir $O/lora-delta-s$s --stage lora "${D[@]}" --gate 0.3 --seed $s
  "$PY" "$T" --output-dir $O/lora-hebb-s$s --stage lora "${H[@]}" --gate 2 --seed $s
  "$PY" "$T" --output-dir $O/lora-null-s$s --stage lora "${D[@]}" --gate 0.3 --seed $s --train-null
}

# Variant 1 (frozen) calibration sweep. Calibration (train) split only:
# questions 256..383, disjoint from the 256 used by probes.py head-retrieval
# and from the eval (dev) set. Outputs: runs/delta-rule/v1-sweep/.
step_sweep_frozen() {
  PY=.venv/bin/python
  RUN=experiments/issue-6-delta-rule-memory/run_banks.py
  BANKS=runs/delta-rule/banks-v2
  OUT=runs/delta-rule/v1-sweep
  PROBE=runs/delta-rule/probe/head_retrieval.json
  COMMON=(--banks-dir "$BANKS" --split calibration --start 256 --limit 128 --ladder 1,16
          --output-dir "$OUT" --center-keys --rule delta)

  "$PY" "$RUN" "${COMMON[@]}" --conditions closed_book,null_memory --tag base
  for heads in 8 32; do
    for gate in 0.5 1 2 4; do
      "$PY" "$RUN" "${COMMON[@]}" --conditions memory,shuffled_memory \
        --head-probe "$PROBE" --top-heads "$heads" --gate "$gate" --tag "h${heads}-g${gate}"
    done
  done
  for gate in 0.05 0.1 0.25; do
    "$PY" "$RUN" "${COMMON[@]}" --conditions memory,shuffled_memory --gate "$gate" --tag "hall-g${gate}"
  done
}

# Variant 1 (frozen) refinement around the all-heads gate ~0.25 point found by
# run_original.sh sweep-frozen. Fresh calibration slice: questions 384..895 (512),
# disjoint from the probe (0..255), the first sweep (256..383) and eval.
step_sweep_frozen_refine() {
  PY=.venv/bin/python
  RUN=experiments/issue-6-delta-rule-memory/run_banks.py
  COMMON=(--banks-dir runs/delta-rule/banks-v2 --split calibration --start 384 --limit 512
          --ladder 1,2,4 --output-dir runs/delta-rule/v1-refine --center-keys --rule delta)
  "$PY" "$RUN" "${COMMON[@]}" --conditions closed_book,null_memory --tag base
  for gate in 0.15 0.2 0.25 0.3 0.35; do
    "$PY" "$RUN" "${COMMON[@]}" --conditions memory,shuffled_memory --gate "$gate" --tag "hall-g${gate}"
  done
}

# Write-parameter sweep (README amendment 2026-11-12). Calibration questions
# 384..895 only. Usage: run_original.sh sweep-write-params A|B|C [args for stage B]
#   B needs: BETA and three gates, e.g.  B 0.3 "0.2 0.3 0.5"
step_sweep_write_params() {
  PY=.venv/bin/python
  RUN=experiments/issue-6-delta-rule-memory/run_banks.py
  COMMON=(--banks-dir runs/delta-rule/banks-v2 --split calibration --start 384 --limit 512
          --ladder 1,2,4,16 --output-dir runs/delta-rule/v1-write-sweep --center-keys
          --conditions memory,shuffled_memory)
  case "$1" in
    A)
      for beta in 1 0.5 0.3 0.1; do
        for gate in 0.1 0.2 0.3 0.5 0.8 1.2; do
          "$PY" "$RUN" "${COMMON[@]}" --rule delta --beta "$beta" --gate "$gate" --tag "d-b${beta}-a1-g${gate}"
        done
      done ;;
    B)
      beta=$2
      for alpha in 0.999 0.99 0.95; do
        for gate in $3; do
          "$PY" "$RUN" "${COMMON[@]}" --rule delta --beta "$beta" --alpha "$alpha" --gate "$gate" \
            --tag "d-b${beta}-a${alpha}-g${gate}"
        done
      done ;;
    C)
      for gate in 0.5 1 2 4 8 16; do
        "$PY" "$RUN" "${COMMON[@]}" --rule hebbian --beta-norm tokens --gate "$gate" --tag "h-bT-a1-g${gate}"
      done ;;
  esac
}

# Variant 2: train on WikiText cloze, then evaluate write-once on the global
# TriviaQA corpus (README amendment 2026-11-13). Usage: run_original.sh v2 SEED "WIDTHS"
step_v2() {
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  for d in $2; do
    out=runs/delta-rule/v2/d$d-s$1
    "$PY" $E/train_v2.py --output-dir "$out" --width "$d" --seed "$1"
    "$PY" $E/eval_v2.py global --checkpoint "$out/interface.pt"
  done
}

# Variant 1 extension: frozen Qwen heads with DPFP-expanded keys, global corpus
# (README amendment 2026-11-16). D = 256 * nu. Gate chosen afterwards on
# train_seen (analyze in analyze.py select-expand). Usage: run_original.sh v1-expand "NUS"
step_v1_expand() {
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  for nu in ${1:-2 4 8 16}; do
    D=$((256 * nu))
    "$PY" $E/train_v1_global.py --stage frozen --key-expand "$nu" --rule delta --beta 0.5 \
      --gate 1 --gates 0.1,0.3,1,3 --output-dir runs/delta-rule/global-v1/expand/delta-D$D
    "$PY" $E/train_v1_global.py --stage frozen --key-expand "$nu" --rule hebbian --beta 1 --beta-norm tokens \
      --gate 1 --gates 2,8,32,128 --output-dir runs/delta-rule/global-v1/expand/hebb-D$D
  done
}

# 2026-11-16 queue: pre-registered V2 at d = 4096 (chunk 512), then the V1 expanded-key sweep.
step_queue_1116() {
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  out=runs/delta-rule/v2/d4096-s0
  rm -rf "$out"
  "$PY" $E/train_v2.py --output-dir "$out" --width 4096 --seed 0 --chunk-size 512
  "$PY" $E/eval_v2.py global --checkpoint "$out/interface.pt" --chunk-size 512
  step_v1_expand
}

# 2026-11-16 Qwen3-4B check (README amendment "Optional check: Qwen3-4B").
step_4b() {
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  M=(--model Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c)
  O=runs/delta-rule/qwen3-4b
  G=$O/global
  D=(--rule delta --beta 0.5)
  H=(--rule hebbian --beta 1 --beta-norm tokens)
  A=(--micro-batch 8)  # 4B: whole batch of 16 exceeds 24 GB (token-weighted accumulation)
  # skip runs that already finished (queue restarted after the first OOM)
  V1() { local out=$1; shift; [[ -f $out/meta.json ]] || "$PY" $E/train_v1_global.py "${M[@]}" --output-dir "$out" "$@"; }
  # 1-2. references + frozen V1 (gate chosen on train_seen afterwards)
  V1 $G/frozen-delta --stage frozen "${D[@]}" --gate 0.3 --gates 0.1,0.3,1 --references
  V1 $G/frozen-hebb --stage frozen "${H[@]}" --gate 2 --gates 1,2,4,8
  # 3. adapted V1, seeds 0/1/2
  for s in 0 1 2; do
    V1 $G/gate-delta-s$s --stage gate "${D[@]}" --gate 0.3 --seed $s "${A[@]}"
    V1 $G/gate-hebb-s$s --stage gate "${H[@]}" --gate 2 --seed $s "${A[@]}"
    V1 $G/lora-delta-s$s --stage lora "${D[@]}" --gate 0.3 --seed $s "${A[@]}"
    V1 $G/lora-hebb-s$s --stage lora "${H[@]}" --gate 2 --seed $s "${A[@]}"
    V1 $G/lora-null-s$s --stage lora "${D[@]}" --gate 0.3 --seed $s --train-null "${A[@]}"
  done
  # 4. small banks, frozen pre-registered delta
  "$PY" $E/run_banks.py "${M[@]}" --banks-dir runs/delta-rule/banks-v2 --output-dir $O/banks --ladder 1,4,16 \
    --conditions closed_book,oracle_passage,counterfactual_oracle,memory,shuffled_memory,counterfactual_memory \
    --rule delta --beta 1 --alpha 1 --gate 0.2 --center-keys
  # 5. V2 pre-registered recipe, d = 1024, layer 18
  "$PY" $E/cache_hidden.py "${M[@]}" --layer 18
  "$PY" $E/train_v2.py "${M[@]}" --layer 18 --output-dir $O/v2/d1024-s0 --width 1024 --seed 0
  "$PY" $E/eval_v2.py global --checkpoint $O/v2/d1024-s0/interface.pt
  "$PY" $E/probes.py v2 --checkpoint $O/v2/d1024-s0/interface.pt --sizes 1,4,64,1024
  # 6. V2b final configuration + decision-rule probe
  "$PY" $E/train_v2.py "${M[@]}" --layer 18 --output-dir $O/v2b/d1024-fewshot --width 1024 --seed 0 \
    --steps 1000 --bank-sizes 1,4,16 --lr 1e-3 --shift-values --standardise --fewshot 3 --gap-sizes 16,64 --micro-batch 8
  "$PY" $E/probes.py v2 --checkpoint $O/v2b/d1024-fewshot/interface.pt --sizes 1,4,64,1024
}

# 2026-11-17 Qwen3-4B: remaining 1.7B sweeps (README amendment "4B coverage").
step_4b_sweeps() {
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  M=(--model Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c)
  O=runs/delta-rule/qwen3-4b
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  # 1. V2 pre-registered recipe at the other widths (hidden cache L18 exists)
  for d in 512 2048 4096; do
    out=$O/v2/d$d-s0
    C=(); T=(); [[ $d == 4096 ]] && C=(--chunk-size 512) && T=(--micro-batch 8 --chunk-size 2048)  # 4096: OOM (README note)
    [[ -f $out/interface.pt ]] || "$PY" $E/train_v2.py "${M[@]}" --layer 18 --output-dir "$out" --width "$d" --seed 0 "${T[@]}"
    [[ -f $out/eval/meta.json ]] || "$PY" $E/eval_v2.py global --checkpoint "$out/interface.pt" "${C[@]}"
    [[ -f $out/probe_v2.json ]] || "$PY" $E/probes.py v2 --checkpoint "$out/interface.pt" --sizes 1,4,64,1024 || echo "PROBE FAILED d$d"
  done
  # 2. V1 expanded keys, frozen (1.7B grids)
  for nu in 2 4 8 16; do
    D=$((256 * nu))
    out=$O/global/expand/delta-D$D
    [[ -f $out/meta.json ]] || "$PY" $E/train_v1_global.py "${M[@]}" --stage frozen --key-expand "$nu" --rule delta --beta 0.5 \
      --gate 1 --gates 0.1,0.3,1,3 --output-dir "$out"
    out=$O/global/expand/hebb-D$D
    [[ -f $out/meta.json ]] || "$PY" $E/train_v1_global.py "${M[@]}" --stage frozen --key-expand "$nu" --rule hebbian --beta 1 --beta-norm tokens \
      --gate 1 --gates 2,8,32,128 --output-dir "$out"
  done
}

# 2026-11-18 capacity test (README amendment "Code corrections and a direct capacity test").
step_capacity() {
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  COMMON=(--banks-dir runs/delta-rule/banks-v2 --rule delta --beta 1 --alpha 1 --center-keys --sink-prefix)
  declare -A CFG=([A]="" [B]="--key-expand 16 --center-queries")
  for model in 1.7b 4b; do
    M=(); [[ $model == 4b ]] && M=(--model Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c)
    O=runs/delta-rule/capacity/$model
    for c in A B; do
      # 1. gate on the calibration split (N = 16, first 512 questions)
      for g in 0.05 0.1 0.2 0.5 1; do
        "$PY" $E/run_banks.py "${M[@]}" "${COMMON[@]}" ${CFG[$c]} --gate $g --split calibration --limit 512 \
          --ladder 16 --conditions memory,shuffled_memory --output-dir $O/calib --tag $c-g$g
      done
      gate=$("$PY" $E/analyze.py select-gate $O/calib $c)
      echo "SELECTED $model $c gate $gate"
      # 2. eval
      "$PY" $E/run_banks.py "${M[@]}" "${COMMON[@]}" ${CFG[$c]} --gate "$gate" --split eval --ladder 1,4,16,64 \
        --conditions closed_book,memory,shuffled_memory,counterfactual_memory --output-dir $O/eval-$c --tag $c
    done
  done
  echo "CAPACITY QUEUE DONE"
}

# 2026-11-18 1.7B capacity-test sensitivity check (README amendment of the same name).
step_capacity_sens() {
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  COMMON=(--banks-dir runs/delta-rule/banks-v2 --rule delta --beta 1 --alpha 1 --center-keys --sink-prefix)
  O=runs/delta-rule/capacity/1.7b
  for run in "A 0.1" "A 0.2" "B 0.2"; do
    read -r c g <<< "$run"
    X=(); [[ $c == B ]] && X=(--key-expand 16 --center-queries)
    "$PY" $E/run_banks.py "${COMMON[@]}" "${X[@]}" --gate "$g" --split eval --ladder 1,4,16,64 \
      --conditions memory,shuffled_memory,counterfactual_memory --output-dir $O/sens-$c-g$g --tag $c
  done
  echo "SENS QUEUE DONE"
}

# 2026-11-18 global expanded keys (D 4096) with the sink and query-centring fixes (README amendment).
step_expand_fixed() {
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  F=(--key-expand 16 --sink-prefix --center-queries --stage frozen)
  for model in 1.7b 4b; do
    M=(); [[ $model == 4b ]] && M=(--model Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c)
    O=runs/delta-rule/expand-fixed/$model
    [[ -f $O/delta-D4096/meta.json ]] || "$PY" $E/train_v1_global.py "${M[@]}" "${F[@]}" --rule delta --beta 0.5 \
      --gate 1 --gates 0.1,0.3,1,3 --output-dir $O/delta-D4096
    [[ -f $O/hebb-D4096/meta.json ]] || "$PY" $E/train_v1_global.py "${M[@]}" "${F[@]}" --rule hebbian --beta 1 --beta-norm tokens \
      --gate 1 --gates 2,8,32,128 --output-dir $O/hebb-D4096
  done
  echo "EXPAND-FIXED QUEUE DONE"
}

step="${1:-}"
fn="step_${step//-/_}"
if [[ -z $step ]] || ! declare -F "$fn" > /dev/null; then
  echo "usage: $(basename "$0") <step> [args]; steps: v1-global sweep-frozen sweep-frozen-refine sweep-write-params v2 v1-expand queue-1116 4b 4b-sweeps capacity capacity-sens expand-fixed" >&2
  exit 1
fi
shift
"$fn" "$@"
