#!/bin/bash
# Issue #16: every run of stages 0-6, in the order they were made.  Usage: run.sh <stage> [...]
#   stages: 0 1 2 2b 3 4 5 6 analyze   (run.sh 6  reruns stage 6; run.sh analyze  rewrites every analysis table)
# Arguments are the ones recorded in each run's config.json and in runs/issue-16/logs/*.log (packed in
# records/runs.jsonl; `pack_records.py unpack` restores them). One RTX 5090 (24 GB); GPU time where recorded.
# Judging is not scripted: Claude labels every gen-*.jsonl with the stage-0 rules (README, "Stage 0") using
# `judge.py rubric|batch|check`, writing judgments-<same name>.jsonl next to it. The labels used in RESULTS.md are
# in records/runs.jsonl; a rerun has to be judged again before `run.sh analyze`.
set -e
cd "$(dirname "$0")/../.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=experiments/issue-16-sequential-memory
R=runs/issue-16
PY=.venv/bin/python
M17=Qwen/Qwen3-1.7B:70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
M4=Qwen/Qwen3-4B:1cfa9a7208912126459214e8b04321603b3df60c

stage0() {  # gap check: full history in context, official prompts, all 500 oracle questions
  for m in $M17 $M4; do
    for p in plain cot; do
      $PY $P/run_generation.py --model ${m%%:*} --revision ${m##*:} --prompt $p
    done
  done
}

stage1() {  # per-session records trained on generated dialogues, LongMemEval as evaluation only
  $PY $P/gen_dialogues.py --out $R/synth --train 6000 --val 500 --seed 0
  $PY $P/train_stage1.py --mode sidecar --out $R/stage1-sidecar
  $PY $P/train_stage1.py --mode lora-context --out $R/stage1-lora-context
  $PY $P/eval_stage1.py --checkpoint $R/stage1-sidecar
  $PY $P/eval_stage1.py --checkpoint $R/stage1-lora-context
  $PY $P/diagnose_records.py $R/stage1-sidecar
}

stage2() {  # custom split, copy gate G, model-format targets, LoRA control
  $PY $P/make_data.py split                              # writes split_v1.json (committed)
  $PY $P/train_stage2.py --mode lora-context --out $R/stage2-lora-context-gold
  $PY $P/train_stage2.py --mode copy --out $R/stage2-copy
  $PY $P/train_stage2.py --mode copy --cells 32 --out $R/stage2-copy-32cells
  $PY $P/diagnose_records.py $R/stage2-copy
  $PY $P/diagnose_records.py $R/stage2-copy-32cells
  $PY $P/make_data.py targets                            # writes train_targets_v1.json (committed); needs stage-0 judgments
  $PY $P/train_stage2.py --mode lora-context --targets $P/train_targets_v1.json --out $R/stage2-lora-context
  $PY $P/eval_stage2.py --checkpoint $R/stage2-lora-context
  # The gold-target control's outputs are stored as gen-lora-context-gold.jsonl; the original command for this
  # step was not recorded, this is the equivalent:
  $PY $P/eval_stage2.py --checkpoint $R/stage2-lora-context-gold --out $R/stage2-eval-gold
  mv $R/stage2-eval-gold/gen-lora-context.jsonl $R/stage2-eval/gen-lora-context-gold.jsonl
}

stage2b() {  # step B: answer training with the history only in memory
  T="--targets $P/train_targets_v1.json"
  $PY $P/train_stage2.py --mode qa --init $R/stage2-copy $T --out $R/stage2-qa
  $PY $P/eval_stage2.py --checkpoint $R/stage2-qa
  $PY $P/diagnose_records.py $R/stage2-qa
  $PY $P/train_stage2.py --mode qa --init $R/stage2-copy $T --out $R/stage2-qa-100ep --epochs 100 --lr-floor 0.01
  $PY $P/eval_stage2.py --checkpoint $R/stage2-qa-100ep --out $R/stage2-eval-100ep
  $PY $P/diagnose_records.py $R/stage2-qa-100ep
  # from scratch; stopped by the user at epoch 71 (step 4,170), not evaluated
  $PY $P/train_stage2.py --mode qa $T --out $R/stage2-qa-100ep-scratch --epochs 100 --lr-floor 0.01
}

stage3() {  # oracle attention spotlight on the evidence turns, frozen model
  $PY $P/spotlight.py --partition validation --targets none evidence --bias 1 2 4 8 --layers all 0-6 7-13 14-20 21-27
  $PY $P/spotlight.py --partition test --targets none evidence random --bias 2 --layers 7-13
}

stage4() {  # linear probes from middle-layer states back to the input token (~2 min)
  $PY $P/probe_layers.py
}

stage5() {  # cell memory with the history in the prompt, from the copy checkpoint (~4.3 h; the run was interrupted once and
           # continued with the same command plus --resume $R/stage5-qa-context)
  $PY $P/train_stage2.py --mode qa-context --init $R/stage2-copy --targets $P/train_targets_v1.json --out $R/stage5-qa-context
  $PY $P/eval_stage2.py --checkpoint $R/stage5-qa-context --out $R/stage5-eval
}

stage6() {  # four runs from one initialization, final checkpoints, no selection (2.7 + 3.8 + 3.8 + 1.6 h)
  COMMON="--targets $P/train_targets_v1.json --lr 1e-4 --epochs 20 --batch 4 --seed 0 --aux-weight 0"
  run() {  # name, train args, eval conditions
    $PY $P/train_stage2.py $2 $COMMON --out $R/$1
    $PY $P/eval_stage2.py --checkpoint $R/$1 --weights last.pt --conditions $3 --out $R/$1-eval
  }
  run stage6-lora-ctx     "--mode lora-context"                      "lora-context"
  run stage6-mem-ctx      "--mode qa-context --freeze-lora"          "sequential null shuffled"
  run stage6-mem-lora-ctx "--mode qa-context"                        "sequential null shuffled"
  run stage6-mem-noctx    "--mode qa --freeze-lora --filter-context" "sequential null shuffled"
}

analyze() {  # CPU only; reads the judged outputs, writes the tables quoted in RESULTS.md
  $PY $P/analyze.py stage0 --prompt plain                # -> runs/issue-16/analysis-plain.md
  $PY $P/analyze.py stage1                               # -> stage1-eval/analysis.md
  $PY $P/analyze.py stage2                               # -> stage2-eval/analysis.md
  $PY $P/analyze.py stage2 --eval-dir $R/stage2-eval-100ep
  $PY $P/analyze.py stage5                               # -> stage5-eval/analysis.md
  $PY $P/analyze.py stage6                               # -> stage6-analysis.md
}

[ $# -gt 0 ] || { sed -n 2,3p "$0"; exit 1; }
for s in "$@"; do
  case $s in
    0|1|2|2b|3|4|5|6) "stage$s" ;;
    analyze) analyze ;;
    *) echo "unknown stage: $s"; exit 1 ;;
  esac
done
