#!/usr/bin/env bash
# Issue #6 follow-up runs (2026-11-19 -> 12-01). Usage: run_followup.sh <step> [args]
# Merged 2026-12-02 from one script per step; each step's commands are unchanged, except that the
# interference diagnostic calls diag_interference.py.
# Steps, in the order they were run: knn-upper whiten sanity3 trained passage-query passage-query-fixed lora-banks lora-beta lora-tbeta lora-dtbeta context-check v2-banks v2q v2q-d exact-write reader lora-squad reader2 reader2-b slots slots-mask keys sharpness
set -euo pipefail
cd "$(dirname "$0")/../.."

# 2026-11-19 upper bound for Variant 1 (README amendment "Upper bound for Variant 1").
step_knn_upper() {
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  .venv/bin/python experiments/issue-6-delta-rule-memory/run_banks.py --banks-dir runs/delta-rule/banks-v2 \
    --split eval --ladder 1,4,16,64,256,1024 \
    --conditions closed_book,memory,shuffled_memory,counterfactual_memory \
    --read knn --knn-top-k 4 --layers all --sink-prefix \
    --output-dir runs/delta-rule/knn-upper/1.7b --tag knn-k4
  echo "KNN QUEUE DONE"
}

# 2026-11-19 whitened keys for Variant 1 (README amendment "Whitened keys for Variant 1").
step_whiten() {
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  COMMON=(--banks-dir runs/delta-rule/banks-v2 --rule delta --beta 1 --alpha 1 --center-keys --center-queries
          --whiten --whiten-eps 0.1 --sink-prefix)
  declare -A CFG=([W]="" [WB]="--key-expand 16")
  O=runs/delta-rule/whiten/1.7b
  for c in W WB; do
    for g in 0.05 0.1 0.2 0.5 1; do
      "$PY" $E/run_banks.py "${COMMON[@]}" ${CFG[$c]} --gate $g --split calibration --limit 512 \
        --ladder 16 --conditions memory,shuffled_memory --output-dir $O/calib --tag $c-g$g
    done
    gate=$("$PY" $E/analyze.py select-gate $O/calib $c)
    echo "SELECTED $c gate $gate"
    "$PY" $E/run_banks.py "${COMMON[@]}" ${CFG[$c]} --gate "$gate" --split eval --ladder 1,4,16,64 \
      --conditions closed_book,memory,shuffled_memory,counterfactual_memory --output-dir $O/eval-$c --tag $c
  done
  echo "WHITEN QUEUE DONE"
}

# 2026-11-19 sanity checks: self-read and QA-pair memory (README amendment "Two more Variant 1 sanity checks").
step_sanity3() {
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  O=runs/delta-rule/sanity3
  "$PY" $E/sanity.py selfread --configs A,B,W,WB --output $O/selfread.json
  COMMON=(--banks-dir runs/delta-rule/banks-v2 --rule delta --beta 1 --alpha 1 --center-keys --sink-prefix)
  declare -A CFG=([A]="" [B]="--key-expand 16 --center-queries")
  for c in A B; do
    for g in 0.05 0.1 0.2 0.5 1; do
      "$PY" $E/run_banks.py "${COMMON[@]}" ${CFG[$c]} --gate $g --split calibration --limit 512 \
        --ladder 1 --conditions qa_memory,shuffled_qa_memory --output-dir $O/calib --tag $c-g$g
    done
    gate=$("$PY" $E/analyze.py select-gate $O/calib $c 1 qa_memory --skip-collapsed)
    echo "SELECTED $c gate $gate"
    "$PY" $E/run_banks.py "${COMMON[@]}" ${CFG[$c]} --gate "$gate" --split eval --ladder 1,4,16,64 \
      --conditions closed_book,qa_memory,shuffled_qa_memory,counterfactual_qa_memory --output-dir $O/eval-$c --tag $c
    "$PY" $E/run_banks.py "${COMMON[@]}" ${CFG[$c]} --gate "$gate" --split eval --ladder 1 \
      --conditions memory --output-dir $O/eval-$c --tag $c
  done
  echo "SANITY3 QUEUE DONE"
}

# 2026-11-20 Variant 1T: evaluate trained feature maps (README amendment "Trained retrieval for the delta-rule memory").
step_trained() {
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  FM=runs/delta-rule/featmap/1.7b/fm.pt
  "$PY" $E/run_banks.py --banks-dir runs/delta-rule/banks-v2 --rule delta --beta 1 --alpha 1 --sink-prefix \
    --feature-map $FM --gate 1 --split eval --ladder 1,4,16,64 \
    --conditions closed_book,memory,shuffled_memory,counterfactual_memory \
    --output-dir runs/delta-rule/featmap/1.7b/eval-T --tag T
  "$PY" $E/sanity.py cloze --configs T --feature-map $FM --output-dir runs/delta-rule/cloze
  echo "TRAINED QUEUE DONE"
}

# 2026-11-23 sanity check 6 (README amendment "answer the question, retrieve with the passage").
step_passage_query() {
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  O=runs/delta-rule/passage-query/1.7b
  COMMON=(--banks-dir runs/delta-rule/banks-v2 --rule delta --beta 1 --alpha 1 --sink-prefix)
  C=passage_query_memory
  declare -A CFG=([A]="--center-keys" [B]="--center-keys --center-queries --key-expand 16"
                  [WB]="--center-keys --center-queries --whiten --whiten-eps 0.1 --key-expand 16")
  # upper bound first: uncompressed softmax memory, no gate
  "$PY" $E/run_banks.py "${COMMON[@]}" --read knn --knn-top-k 4 --split eval --ladder 1,4,16,64 \
    --conditions closed_book,$C,shuffled_$C,counterfactual_$C --output-dir $O/eval-K --tag K
  for c in A B WB; do
    for n in 1 4 16 64; do
      for g in 0.05 0.1 0.2 0.5 1; do
        "$PY" $E/run_banks.py "${COMMON[@]}" ${CFG[$c]} --gate $g --split calibration --limit 512 \
          --ladder $n --conditions $C,shuffled_$C --output-dir $O/calib --tag $c-g$g
      done
      gate=$("$PY" $E/analyze.py select-gate $O/calib $c $n $C --skip-collapsed)
      echo "SELECTED $c N=$n gate $gate"
      "$PY" $E/run_banks.py "${COMMON[@]}" ${CFG[$c]} --gate "$gate" --split eval --ladder $n \
        --conditions closed_book,$C,shuffled_$C,counterfactual_$C --output-dir $O/eval-$c --tag $c-N$n
    done
  done
  echo "PASSAGE QUERY QUEUE DONE"
}

# 2026-11-23 sanity check 6, fixed gate 0.05 for every N (README amendment "fixed-gate row").
step_passage_query_fixed() {
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  O=runs/delta-rule/passage-query/1.7b
  COMMON=(--banks-dir runs/delta-rule/banks-v2 --rule delta --beta 1 --alpha 1 --sink-prefix --gate 0.05)
  C=passage_query_memory
  declare -A CFG=([A]="--center-keys" [B]="--center-keys --center-queries --key-expand 16"
                  [WB]="--center-keys --center-queries --whiten --whiten-eps 0.1 --key-expand 16")
  for c in A B WB; do
    "$PY" $E/run_banks.py "${COMMON[@]}" ${CFG[$c]} --split eval --ladder 1,4,16,64 \
      --conditions $C,shuffled_$C,counterfactual_$C --output-dir $O/fixed-g0.05 --tag $c-fixed
    echo "FIXED $c DONE"
  done
  echo "FIXED QUEUE DONE"
}

# 2026-11-24 V1-LoRA on small banks (README amendment "V1-LoRA on small banks").
step_lora_banks() {
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  O=runs/delta-rule/lora-banks/1.7b
  for c in none unrelated; do
    [[ -f $O/lora-$c.pt ]] || "$PY" $E/train_lora_banks.py --control $c --output $O/lora-$c.pt
    echo "TRAINED $c"
  done
  for c in none unrelated; do
    "$PY" $E/run_banks.py --banks-dir runs/delta-rule/banks-v2 --rule delta --beta 1 --alpha 1 --sink-prefix \
      --center-keys --lora $O/lora-$c.pt --split eval --ladder 1,4,16,64 \
      --conditions closed_book,memory,shuffled_memory,counterfactual_memory --output-dir $O/eval-$c --tag L-$c
    echo "EVAL $c DONE"
  done
  echo "LORA BANKS QUEUE DONE"
}

# 2026-11-24 V1-LoRA + learned beta, option 1 (README amendment "V1-LoRA + learned β, option 1").
step_lora_beta() {
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  O=runs/delta-rule/lora-banks/1.7b
  for c in none unrelated; do
    [[ -f $O/lora-beta-$c.pt ]] || "$PY" $E/train_lora_banks.py --learn-beta head --control $c --output $O/lora-beta-$c.pt
    echo "TRAINED beta $c"
  done
  for c in none unrelated; do
    "$PY" $E/run_banks.py --banks-dir runs/delta-rule/banks-v2 --rule delta --beta 1 --alpha 1 --sink-prefix \
      --center-keys --lora $O/lora-beta-$c.pt --split eval --ladder 1,4,16,64 \
      --conditions closed_book,memory,shuffled_memory,counterfactual_memory --output-dir $O/eval-beta-$c --tag Lb-$c
    echo "EVAL beta $c DONE"
  done
  echo "LORA BETA QUEUE DONE"
}

# 2026-11-24 V1-LoRA + learned beta, option 2 (README amendment "V1-LoRA + per-token β, option 2").
step_lora_tbeta() {
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  O=runs/delta-rule/lora-banks/1.7b
  for c in none unrelated; do
    [[ -f $O/lora-tbeta-$c.pt ]] || "$PY" $E/train_lora_banks.py --learn-beta token --lr-beta 1e-4 --control $c --output $O/lora-tbeta-$c.pt
    echo "TRAINED tbeta $c"
  done
  for c in none unrelated; do
    "$PY" $E/run_banks.py --banks-dir runs/delta-rule/banks-v2 --rule delta --beta 1 --alpha 1 --sink-prefix \
      --center-keys --lora $O/lora-tbeta-$c.pt --split eval --ladder 1,4,16,64 \
      --conditions closed_book,memory,shuffled_memory,counterfactual_memory --output-dir $O/eval-tbeta-$c --tag Lt-$c
    echo "EVAL tbeta $c DONE"
  done
  echo "LORA TOKEN-BETA QUEUE DONE"
}

# 2026-11-24 per-token beta + bigger memory (config B, DPFP nu 16) (README amendment "per-token β + bigger memory").
step_lora_dtbeta() {
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  O=runs/delta-rule/lora-banks/1.7b
  B=(--key-expand 16 --center-queries)
  for c in none unrelated; do
    [[ -f $O/lora-dtbeta-$c.pt ]] || "$PY" $E/train_lora_banks.py --learn-beta token --lr-beta 1e-4 "${B[@]}" \
      --control $c --output $O/lora-dtbeta-$c.pt
    echo "TRAINED dtbeta $c"
  done
  for c in none unrelated; do
    "$PY" $E/run_banks.py --banks-dir runs/delta-rule/banks-v2 --rule delta --beta 1 --alpha 1 --sink-prefix \
      --center-keys "${B[@]}" --lora $O/lora-dtbeta-$c.pt --split eval --ladder 1,4,16,64 \
      --conditions closed_book,memory,shuffled_memory,counterfactual_memory --output-dir $O/eval-dtbeta-$c --tag Ld-$c
    echo "EVAL dtbeta $c DONE"
  done
  echo "LORA DPFP TOKEN-BETA QUEUE DONE"
}

# 2026-11-24 sanity check: passages in context (README amendment "passages in the context instead of memory").
step_context_check() {
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  O=runs/delta-rule/lora-banks/1.7b
  COMMON=(--banks-dir runs/delta-rule/banks-v2 --split eval)
  "$PY" $E/run_banks.py "${COMMON[@]}" --ladder 1 --conditions oracle_passage --output-dir $O/context-frozen-repro
  echo "FROZEN REPRO DONE"
  "$PY" $E/run_banks.py "${COMMON[@]}" --lora $O/lora-tbeta-none.pt --ladder 1,4,16,64 \
    --conditions closed_book,oracle_passage,counterfactual_oracle,full_context --output-dir $O/context-tbeta
  echo "CONTEXT CHECK DONE"
}

# 2026-11-25 Variant 2 on small banks, step A (README amendment "Variant 2 on small banks").
step_v2_banks() {
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  O=runs/delta-rule/v2-banks
  L=runs/delta-rule/lora-banks/1.7b/lora-tbeta-none.pt
  declare -A CK=([d512]=runs/delta-rule/v2/d512-s0 [d1024]=runs/delta-rule/v2/d1024-s0 [d2048]=runs/delta-rule/v2/d2048-s0
                 [d4096]=runs/delta-rule/v2/d4096-s0 [v2b]=runs/delta-rule/v2b-pilot/d1024-fewshot)
  for c in v2b d512 d1024 d2048 d4096; do
    "$PY" $E/eval_v2.py banks --checkpoint ${CK[$c]}/interface.pt --output-dir $O/$c
    "$PY" $E/eval_v2.py banks --checkpoint ${CK[$c]}/interface.pt --lora $L --output-dir $O/$c-lora
    echo "V2 BANKS $c DONE"
  done
  echo "V2 BANKS QUEUE DONE"
}

# 2026-11-25 Variant 2 step B (README amendment "Variant 2, step B").
step_v2q() {
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  O=runs/delta-rule/v2q
  V1=runs/delta-rule/lora-banks/1.7b/lora-tbeta-none.pt
  COMMON=(--banks-dir runs/delta-rule/banks-v2 --rule delta --beta 1 --alpha 1 --sink-prefix --center-keys --split eval
          --ladder 1,4,16,64 --conditions closed_book,memory,shuffled_memory,counterfactual_memory)
  for c in none unrelated; do
    [[ -f $O/v2q-$c.pt ]] || "$PY" $E/train_lora_banks.py --task cloze --writer-rank 8 --learn-beta token --lr-beta 1e-4 \
      --control $c --output $O/v2q-$c.pt
    echo "TRAINED v2q $c"
  done
  for c in none unrelated; do
    "$PY" $E/run_banks.py "${COMMON[@]}" --lora $O/v2q-$c.pt --output-dir $O/eval-$c --tag B-$c
    echo "EVAL v2q $c DONE"
  done
  "$PY" $E/run_banks.py "${COMMON[@]}" --lora $O/v2q-none.pt --extra-lora $V1 --output-dir $O/eval-none-v1lora --tag B-v1lora
  echo "V2Q QUEUE DONE"
}

# 2026-11-26 Variant 2 step B with bigger keys, d 1024 and 4096 (README amendment "step B, bigger keys — first two widths").
# Usage: run_followup.sh v2q-d [nu ...]   (default: 4 16, i.e. d = 1024, 4096)
step_v2q_d() {
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  if [[ $# -gt 0 ]]; then NUS=("$@"); else NUS=(4 16); fi
  for nu in "${NUS[@]}"; do
    d=$((256 * nu)); O=runs/delta-rule/v2q/d$d
    B=(--key-expand "$nu" --center-queries)
    for c in none unrelated; do
      [[ -f $O/v2q-$c.pt ]] || "$PY" $E/train_lora_banks.py --task cloze --writer-rank 8 --learn-beta token --lr-beta 1e-4 \
        "${B[@]}" --control $c --output $O/v2q-$c.pt
      echo "TRAINED v2q d$d $c"
    done
    for c in none unrelated; do
      "$PY" $E/run_banks.py --banks-dir runs/delta-rule/banks-v2 --rule delta --beta 1 --alpha 1 --sink-prefix --center-keys \
        "${B[@]}" --lora $O/v2q-$c.pt --split eval --ladder 1,4,16,64 \
        --conditions closed_book,memory,shuffled_memory,counterfactual_memory --output-dir $O/eval-$c --tag Bd$d-$c
      echo "EVAL v2q d$d $c DONE"
    done
  done
  echo "V2Q-D QUEUE DONE"
}

# 2026-11-26 interference diagnostic, part 2 (README amendment "is one passage already stored lossily").
# Stage 1: choose lambda on calibration (N 1, 512 q); stage 2: eval with the chosen lambda.
step_exact_write() {
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  L=runs/delta-rule/lora-banks/1.7b
  O=runs/delta-rule/exact-write
  base=(--banks-dir runs/delta-rule/banks-v2 --rule delta --beta 1 --alpha 1 --sink-prefix --center-keys)
  cfg_d128=(--lora $L/lora-tbeta-none.pt)
  cfg_d4096=(--lora $L/lora-dtbeta-none.pt --key-expand 16 --center-queries)
  for d in d128 d4096; do
    declare -n cfg="cfg_$d"
    ladder=1; [[ $d == d4096 ]] && ladder=1,4,16
    for w in exact exact_beta; do
      for lam in 1e-3 1e-2 1e-1 1 10; do
        "$PY" $E/run_banks.py "${base[@]}" "${cfg[@]}" --write $w --exact-ridge $lam --split calibration --limit 512 \
          --ladder $ladder --conditions memory --output-dir $O/calib-$d --tag $w-l$lam
      done
    done
  done
  echo "CALIB DONE"
  "$PY" $E/diag_interference.py select-ridge $O > $O/selected.json
  cat $O/selected.json
  for d in d128 d4096; do
    declare -n cfg="cfg_$d"
    ns=(1); [[ $d == d4096 ]] && ns=(1 4 16)
    for w in exact exact_beta; do
      for n in "${ns[@]}"; do
        lam=$("$PY" -c "import json;print(json.load(open('$O/selected.json'))['$d']['$w']['N$n'])")
        "$PY" $E/run_banks.py "${base[@]}" "${cfg[@]}" --write $w --exact-ridge $lam --split eval --ladder $n \
          --conditions memory,shuffled_memory,counterfactual_memory --output-dir $O/eval-$d --tag $w
      done
    done
  done
  echo "EVAL DONE"
  "$PY" $E/diag_interference.py self-read --output $O/selfread.json
  echo "EXACT-WRITE QUEUE DONE"
}

# Variant R (README amendment 2026-11-30): eval of the SQuAD-trained reader network on banks-v2 eval.
step_reader() {
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  O=runs/delta-rule/reader
  "$PY" $E/run_banks.py --banks-dir runs/delta-rule/banks-v2 --rule delta --beta 1 --alpha 1 --sink-prefix \
    --center-keys --reader $O/reader-squad.pt --split eval --ladder 1,4,16,64 \
    --conditions closed_book,memory,shuffled_memory,counterfactual_memory --output-dir $O/eval --tag R
  echo "READER EVAL DONE"
}

# 2026-11-30 control (README amendment "the V1 option-2 recipe trained on SQuAD instead of TriviaQA").
step_lora_squad() {
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  O=runs/delta-rule/lora-squad
  mkdir -p $O
  [[ -f $O/lora-tbeta-squad.pt ]] || "$PY" $E/train_lora_banks.py --task squad --learn-beta token --lr-beta 1e-4 \
    --output $O/lora-tbeta-squad.pt
  echo "TRAINED"
  "$PY" $E/run_banks.py --banks-dir runs/delta-rule/banks-v2 --rule delta --beta 1 --alpha 1 --sink-prefix \
    --center-keys --lora $O/lora-tbeta-squad.pt --split eval --ladder 1,4,16,64 \
    --conditions closed_book,memory,shuffled_memory,counterfactual_memory --output-dir $O/eval --tag Ls
  echo "LORA SQUAD QUEUE DONE"
}

# Reader v2 (README amendment 2026-11-30): QueryReader from Qwen's own query, SQuAD-trained, with the direct
# retrieval loss (lambda 0.1) and the lambda 0 ablation; eval as the SQuAD control.
step_reader2() {
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  O=runs/delta-rule/reader2
  mkdir -p $O
  for spec in "ret 0.1" "noret 0"; do
    set -- $spec
    name=$1; w=$2
    [[ -f $O/reader2-$name.pt ]] || "$PY" $E/train_lora_banks.py --task squad --learn-beta token --lr-beta 1e-4 \
      --reader2 --retrieval-weight "$w" --output $O/reader2-$name.pt
    echo "TRAINED $name"
    "$PY" $E/run_banks.py --banks-dir runs/delta-rule/banks-v2 --rule delta --beta 1 --alpha 1 --sink-prefix \
      --center-keys --lora $O/reader2-$name.pt --split eval --ladder 1,4,16,64 \
      --conditions closed_book,memory,shuffled_memory,counterfactual_memory --output-dir $O/eval-$name --tag R2$name
    echo "EVAL DONE $name"
  done
  echo "READER2 QUEUE DONE"
}

# Reader v2 with the bigger memory (README amendment 2026-11-30, config B: DPFP nu 16, D 4,096).
# Reader v2 (lambda 0.1) trained on SQuAD; eval as the SQuAD control.
step_reader2_b() {
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  O=runs/delta-rule/reader2-b
  B=(--key-expand 16 --center-queries)
  mkdir -p $O
  for spec in "ret 0.1"; do
    set -- $spec
    name=$1; w=$2
    [[ -f $O/reader2-$name.pt ]] || "$PY" $E/train_lora_banks.py --task squad --learn-beta token --lr-beta 1e-4 \
      --reader2 --retrieval-weight "$w" "${B[@]}" --output $O/reader2-$name.pt
    echo "TRAINED $name"
    "$PY" $E/run_banks.py --banks-dir runs/delta-rule/banks-v2 --rule delta --beta 1 --alpha 1 --sink-prefix \
      --center-keys "${B[@]}" --lora $O/reader2-$name.pt --split eval --ladder 1,4,16,64 \
      --conditions closed_book,memory,shuffled_memory,counterfactual_memory --output-dir $O/eval-$name --tag R2B$name
    echo "EVAL DONE $name"
  done
  echo "READER2-B QUEUE DONE"
}

# Slotted memory with learned routing, shared addresses (README amendments 2026-12-01): reader v2 (lambda 0.1)
# over 16 D 128 delta-rule slots; SQuAD-trained; eval as the SQuAD control.
step_slots() {
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  O=runs/delta-rule/slots
  mkdir -p $O
  [[ -f $O/slots16.pt ]] || "$PY" $E/train_lora_banks.py --task squad --learn-beta token --lr-beta 1e-4 \
    --reader2 --retrieval-weight 0.1 --slots 16 --sizes 1,4,16,64 --output $O/slots16.pt
  echo "TRAINED"
  "$PY" $E/run_banks.py --banks-dir runs/delta-rule/banks-v2 --rule delta --beta 1 --alpha 1 --sink-prefix \
    --center-keys --lora $O/slots16.pt --split eval --ladder 1,4,16,64 \
    --conditions closed_book,memory,shuffled_memory,counterfactual_memory --output-dir $O/eval --tag S16
  echo "SLOTS QUEUE DONE"
}

# Empty-slot mask at read (README amendment 2026-12-01): eval only, slotted checkpoint from step slots.
step_slots_mask() {
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  O=runs/delta-rule/slots
  "$PY" $E/run_banks.py --banks-dir runs/delta-rule/banks-v2 --rule delta --beta 1 --alpha 1 --sink-prefix \
    --center-keys --lora $O/slots16.pt --mask-empty-slots --split eval --ladder 1,4,16,64 \
    --conditions memory,shuffled_memory,counterfactual_memory --output-dir $O/eval-mask --tag S16m
  echo "SLOTS MASK DONE"
}

# Keys built for the linear read (README amendment 2026-12-01): run 1 fixed key shift (KS), run 2 learned
# width-4 key writer (KW); both = masked slotted memory setup of steps slots / slots-mask otherwise.
step_keys() {
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  PY=.venv/bin/python
  E=experiments/issue-6-delta-rule-memory
  O=runs/delta-rule/keys
  mkdir -p $O
  COMMON="--task squad --learn-beta token --lr-beta 1e-4 --reader2 --retrieval-weight 0.1 --slots 16 --sizes 1,4,16,64"
  [[ -f $O/shift.pt ]] || "$PY" $E/train_lora_banks.py $COMMON --key-shift 0.5 --output $O/shift.pt
  echo "TRAINED KS"
  [[ -f $O/writer.pt ]] || "$PY" $E/train_lora_banks.py $COMMON --key-writer-rank 32 --output $O/writer.pt
  echo "TRAINED KW"
  for spec in shift:KS writer:KW; do
    name=${spec%%:*}; tag=${spec##*:}
    "$PY" $E/run_banks.py --banks-dir runs/delta-rule/banks-v2 --rule delta --beta 1 --alpha 1 --sink-prefix \
      --center-keys --lora $O/$name.pt --mask-empty-slots --split eval --ladder 1,4,16,64 \
      --conditions memory,shuffled_memory,counterfactual_memory --output-dir $O/eval-$name --tag $tag
    echo "EVAL $tag DONE"
  done
  echo "KEYS QUEUE DONE"
}

# Sharpness diagnostic at N 1 (README amendment 2026-12-01): fixed memory weight, kernel varies the content split.
step_sharpness() {
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  O=runs/delta-rule/sharpness
  mkdir -p $O
  for spec in softmax_rope:1:A softmax_free:1:B softmax_unit:1:C \
              softmax_cos:3:D3 softmax_cos:10:D10 softmax_cos:30:D30 softmax_cos:100:D100 \
              poly:1:E1 poly:2:E2 poly:4:E4 poly:16:E16 poly:64:E64; do
    IFS=: read -r kernel power tag <<< "$spec"
    .venv/bin/python experiments/issue-6-delta-rule-memory/run_banks.py --banks-dir runs/delta-rule/banks-v2 \
      --split eval --ladder 1 --conditions memory --read knn --knn-top-k 0 --layers all --sink-prefix --center-keys \
      --knn-kernel $kernel --knn-power $power --output-dir $O --tag $tag
  done
  echo "SHARPNESS QUEUE DONE"
}

step="${1:-}"
fn="step_${step//-/_}"
if [[ -z $step ]] || ! declare -F "$fn" > /dev/null; then
  echo "usage: $(basename "$0") <step> [args]; steps: knn-upper whiten sanity3 trained passage-query passage-query-fixed lora-banks lora-beta lora-tbeta lora-dtbeta context-check v2-banks v2q v2q-d exact-write reader lora-squad reader2 reader2-b slots slots-mask keys sharpness" >&2
  exit 1
fi
shift
"$fn" "$@"
