# Issue #20: causal state-swap runbook

This is the Direction C protocol, not a result. It asks whether the model uses a
story-end hidden state to answer a question about the current world. The primary
comparison is the directional change in the model's own answer likelihood after
swapping a state from a counterfactual story. No probe or trained decoder is used
at evaluation time.

**Prompt amendment (2026-12-07).** The original `legacy_raw` scoring format
preferred one room name for both members of most counterfactual pairs, and the
held-out `test_combined` split has already been inspected. The evaluator now
defaults to `chat_choice`: Qwen's chat template with thinking disabled and
two room options, answered by a single token `A` or `B`. The room options are
alphabetically ordered and stay the same in both directions of each pair.
This avoids comparing room names with different token counts. Validate this new
format on `validation` before further test runs. Treat reruns on the already
inspected `test_combined` split as exploratory; a confirmatory claim needs a
fresh held-out test. Existing checkpoints and stories can be reused for this
prompt diagnostic. Aux was trained on plain stories, so chat formatting also
changes its input context; report that limitation.

The earlier bAbI experiments already removed the source story from the
application context and answered through trained writer/reader memory cells,
with null, shuffled and counterfactual-memory controls. This run does not
repeat that channel check. It isolates a different question: whether content
supervision makes a *single hidden representation* more causally useful to the
model. A positive swap effect is not yet evidence that this vector improves
the existing memory system. That requires a later matched writer/reader
comparison using base, LoRA-only and Aux source representations.

## 0. Freeze the setup

Run the model evaluations and training on the GPU machine, from the repository
root, with a CUDA GPU and BF16 support. CPU runs here only check data and code;
they do not produce model results. The default model is Qwen3-4B revision
`1cfa9a7208912126459214e8b04321603b3df60c`.

```bash
uv python install 3.13
uv sync --extra dev --python 3.13
.venv/bin/hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c
.venv/bin/python -c "import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name(0))"
```

On an offline machine, transfer the complete snapshot and pass `--model
/absolute/path/to/snapshot` to every model-loading command. Use the same model,
tokenizer, prompt, pair selection and four depth fractions (25%, 50%, 75%, 90%)
for base, LoRA-only and Aux. The evaluator records actual zero-based block
indices. It leaves a downstream block so question tokens can attend to the
modified story token.

The 90%-depth block is the **primary layer**: Aux's training decoder reads its
sentence-end vectors, and the causal evaluation patches that same block. For
36 decoder blocks, this is block 32 (zero-based index 31). The 25%, 50% and
75% locations are secondary exploratory layers. Existing Aux checkpoints
trained from the final-layer vector do not implement this protocol and must
be retrained. The dataset itself can be reused.

Before final tests, freeze dataset and script hashes, training steps and seeds,
answer prompt, layer fractions, comparison rule and general-text NLL corpus.
Report every preselected layer; never pick the best layer on the final test.

## 1. Use the existing dataset or generate it

Existing `content-supervision-v2` data can be reused when its manifest hashes
match the current generator. The evaluator pairs `context_0` and `context_1`
by family, surface variant and paraphrase. Each pair has the same final sentence
and different final object rooms. Only story text and a generated question go
to Qwen; entities and state labels are evaluation metadata.

If data does not yet exist:

```bash
.venv/bin/python experiments/issue-20-content-supervision/generate_dataset.py \
  --output-dir datasets/issue-20-v2 --seed 0
.venv/bin/python -m unittest discover \
  -s experiments/issue-20-content-supervision -p 'test_*.py' -v
```

The `probe_train` split remains in existing manifests for compatibility but is
unused here. Do not put entity tables, state labels or answers in the model input.

## 2. Run the frozen base model first

Use validation for a smoke run and inspection. The evaluator wraps the story
and question in Qwen's chat template with `enable_thinking=False`, asks
`Which room is the {object} in now?`, lists two room options, and scores the
single-token answers `A` and `B`. `chat_room` remains available to inspect
room-name answers, but it is not the primary comparison because room names
have different token lengths.
The margin is donor-room score minus target-room score. A positive swap effect
therefore means movement toward the donor answer.

```bash
.venv/bin/python experiments/issue-20-content-supervision/evaluate_state_swap.py \
  --dataset-dir datasets/issue-20-v2 --split validation --variant base \
  --prompt-style chat_choice --max-families 10 \
  --output runs/issue-20/base-validation-chat_choice-smoke.jsonl
.venv/bin/python experiments/issue-20-content-supervision/evaluate_state_swap.py \
  --dataset-dir datasets/issue-20-v2 --split validation --variant base \
  --prompt-style chat_choice --output runs/issue-20/base-validation-chat_choice.jsonl
```

Each JSONL has a neighboring `.summary.json`. Inspect clean accuracy and the
mean self-patch effect. If the clean model cannot favor the correct room, the
swap result is difficult to interpret. Replacing a state with its own state
should reproduce the clean result within numerical tolerance; a large
difference indicates an implementation or tokenization problem. Fix the
procedure using validation only and record the amendment before final tests.

For each pair and layer, the evaluator runs A→B and B→A. It captures a hidden
vector after the chosen transformer block at the last story token and inserts
it at the same point while processing the target story and question. A patch
after the last block would not reach the question.
The chat prefix, story, question suffix and each candidate answer are tokenized
separately and their token IDs concatenated. This keeps the story token
sequence identical in the capture and scoring passes even when the tokenizer
would otherwise merge punctuation at the story/question boundary. Use
`--prompt-style legacy_raw` only to reproduce the earlier raw-prompt scores;
never mix prompt styles in a comparison. The separately tokenized `A` and `B`
answers are each one token with the pinned Qwen3-4B tokenizer.

### Exploratory joint swap after the base run

After the full base `validation` command above has finished, test whether
patching two story-end states together changes more than patching layer 17
alone. This uses the already inspected validation result to select zero-based
layers 17 and 26, so the joint comparison is **exploratory**. The second layer
is not a learned weight or an average of hidden vectors. Both donor vectors
are inserted at their original layers in the same forward pass. The script
reads the existing single-layer JSONL to compare effects on exactly the same
counterfactual pairs; it also patches both target vectors back as a control.

```bash
.venv/bin/python experiments/issue-20-content-supervision/evaluate_joint_state_swap.py \
  --dataset-dir datasets/issue-20-v2 --split validation \
  --single-results runs/issue-20/base-validation-chat_choice.jsonl \
  --output runs/issue-20/base-validation-chat_choice-joint-17-26.jsonl
```

Inspect the neighboring `.summary.json`: compare `mean_joint_effect` with
`mean_single_17_effect`, compare `joint_new_donor_flips` with
`single_17_new_donor_flips`, and check that `mean_joint_self_effect` and
`joint_self_new_donor_flips` stay near zero. A larger mean effect without more
answer flips is a weaker result. This test only checks whether combining two
specific intervention points helps on these room questions; it cannot show a
universal or reusable world representation. If useful, repeat the fixed 17+26
comparison on `test_names`, `test_compositions` and `test_combined_long` after
producing their matching base single-layer files. Require transfer across
unseen names, event compositions and longer stories before claiming a broadly
usable state. Any final confirmation needs a fresh held-out split because the
validation and `test_combined` results have already informed this choice.

## 3. Train matched variants

The loss definitions and matched training schedule remain the same; the Aux
decoder now reads the primary intermediate block. Train seeds 0, 1, 2 for
LoRA-only (text loss) and Aux (text plus content-state decoder loss). Match model revision,
story order, steps, batch, exposure, LoRA rank and optimizer settings. Qwen's
original weights and LM head remain frozen. The Aux decoder is discarded for
causal evaluation.

```bash
for seed in 0 1 2; do
  for variant in lora_only aux; do
    .venv/bin/python experiments/issue-20-content-supervision/run_training.py \
      --dataset-dir datasets/issue-20-v2 \
      --output-dir runs/issue-20/$variant-seed-$seed \
      --variant "$variant" --seed "$seed" \
      --steps 10000 --batch-size 1 --grad-accum 1 \
      --lora-lr 1e-4 --decoder-lr 1e-3 \
      --lambda-state 1 --lambda-explicit-event 1 --lambda-context-event 1
  done
done
```

Use the fixed final-step checkpoint. If VRAM requires another batch or
accumulation setting, change it for both variants before final tests.

### Check whether the saved Aux decoder reconstructs unseen states

This uses the original plain stories, with no question or A/B options. It
loads the Aux checkpoint, reads the output of block 31 at the final sentence,
and evaluates its saved decoder against the final entity slots. Predicted
entity identities must match the gold identities before any field counts as
correct; the evaluator does not use gold identities to assign decoder slots.
Run a small training subset first to check that the saved decoder works, then
evaluate held-out splits. `test_names` changes names but keeps trained event
compositions; `test_compositions` keeps trained names but changes composition.

```bash
for split in adapter_train validation test_names test_compositions; do
  extra=()
  if [ "$split" = adapter_train ]; then extra=(--max-examples 100); fi
  .venv/bin/python experiments/issue-20-content-supervision/evaluate_decoder_state.py \
    --dataset-dir datasets/issue-20-v2 --split "$split" \
    --checkpoint runs/issue-20/aux-seed-0/checkpoint.pt \
    --output "runs/issue-20/aux-seed-0-$split-decoder-state.json" \
    "${extra[@]}"
done
```

Each summary JSON reports object-room accuracy, exact final-state accuracy,
identity and field accuracy. A neighboring JSONL contains predictions and
gold fields for each story. Low training accuracy means the saved decoder is
not being reproduced; high training accuracy with low held-out accuracy means
the learned decoding does not transfer. These are reconstruction measurements,
not evidence that Qwen uses the decoded state to answer without the story.

## 4. Evaluate all variants with the same intervention

First run validation for all checkpoints and inspect clean accuracy and
self-patch effects. The following rerun of the already inspected
`test_combined` split is exploratory. Use new output names to preserve the
earlier raw-prompt files:

```bash
.venv/bin/python experiments/issue-20-content-supervision/evaluate_state_swap.py \
  --dataset-dir datasets/issue-20-v2 --split test_combined --variant base \
  --prompt-style chat_choice \
  --output runs/issue-20/base-test_combined-chat_choice.jsonl
for seed in 0 1 2; do
  for variant in lora_only aux; do
    .venv/bin/python experiments/issue-20-content-supervision/evaluate_state_swap.py \
      --dataset-dir datasets/issue-20-v2 --split test_combined --variant "$variant" \
      --prompt-style chat_choice \
      --checkpoint runs/issue-20/$variant-seed-$seed/checkpoint.pt \
      --output runs/issue-20/$variant-seed-$seed-test_combined-chat_choice.jsonl
  done
done
.venv/bin/python experiments/issue-20-content-supervision/compare_state_swaps.py \
  --base runs/issue-20/base-test_combined-chat_choice.jsonl \
  --lora-only runs/issue-20/lora_only-seed-{0,1,2}-test_combined-chat_choice.jsonl \
  --aux runs/issue-20/aux-seed-{0,1,2}-test_combined-chat_choice.jsonl \
  --output runs/issue-20/state-swap-comparison-chat_choice.json
```

The comparison averages both directions and surface variants inside each
family, then uses a paired family bootstrap. Report base, LoRA-only and Aux
effects at each layer, both directions separately, Aux minus LoRA-only per
seed, self-patch effects, and absolute source-answer log probabilities.
Repeat on `test_names`, `test_compositions` and `test_combined_long` as
secondary checks using the frozen procedure.

A positive causal result requires a directional shift toward the donor answer
in both directions, with a near-zero self-patch effect. It supports causal use
of the swapped representation at that layer. Failure at these four one-token
interventions does not establish absence of world information: it may be
distributed across positions or layers. Report clean answer accuracy separately.

## 5. General-text NLL gate

Keep one fixed external general-text JSONL corpus (nonempty `text` per row,
at most 2048 tokens) for base, LoRA-only and Aux. Record origin, license,
version, filtering and SHA256. This repository does not bundle that corpus.
The path below is a placeholder: first prepare your own corpus file and replace
`/path/to/general-text.jsonl` with its real absolute path. Do not use the
synthetic issue-20 stories as this general-text check.

```bash
.venv/bin/python experiments/issue-20-content-supervision/evaluate_nll.py \
  --corpus /path/to/general-text.jsonl --variant aux \
  --checkpoint runs/issue-20/aux-seed-0/checkpoint.pt \
  --output runs/issue-20/aux-seed-0-general-nll.json
```

Repeat for all checkpoints and base. Use `check_nll.py` for the paired Aux vs
LoRA-only gate (mean Aux increase at most 0.05 nats/token). This concerns general
language quality, not world-state causality.

## 6. Record results

Save dataset and script hashes, model/tokenizer revision, versions, all seeds
and checkpoints, per-pair JSONL, summaries, bootstrap output, NLL corpus hash,
peak VRAM and timing. Record protocol amendments and results in issue #20 and
`docs/decisions.md`. The experiment tests a local causal effect of a hidden
vector; it does not by itself establish a complete or durable world model.
