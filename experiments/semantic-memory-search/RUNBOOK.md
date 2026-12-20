# Recurrent vector memory runbook

Run from the repository root in Bash. This trains writer/update, fact decoder and
reader together around frozen Qwen. It does not train a text-to-JSON extractor.
No previous extraction adapter is loaded. Each run creates a new output directory.

## 1. Environment

Create `.venv` only if needed, then install the project:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
```

Use a CUDA-enabled PyTorch build compatible with the host. Select a free GPU;
physical GPU 3 was the free card on the user's machine, but inspect it again:

```bash
nvidia-smi
export CUDA_VISIBLE_DEVICES=3
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export MEMORY_DATA=runs/semantic-memory-search/worlds/data
export MEMORY_RUN=runs/semantic-memory-search/worlds/recurrent-seed42
set -o pipefail

.venv/bin/python - <<'PYTHON'
import torch
assert torch.cuda.is_available()
assert torch.cuda.is_bf16_supported()
print(torch.__version__, torch.cuda.get_device_name(0))
PYTHON
```

`export` applies to subsequent commands in this shell. Keep `--device cuda`;
visible device zero now corresponds to the selected physical card.

Cache the pinned model while network access is available:

```bash
.venv/bin/python - <<'PYTHON'
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-1.7B', revision='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e')
PYTHON
```

Runtime model/tokenizer loading is local-only. Do not copy `.venv` between hosts.

## 2. Generate and inspect the dataset

Use one data directory. The command below builds the main training dataset,
replacing the earlier small generated dataset in that same directory. `--replace`
only accepts a directory containing exactly the four generated dataset files;
it will refuse a directory containing weights or other files. Do not regenerate
while training/evaluation is reading that directory. A prepared dataset can be
transferred in full to the GPU host instead of regenerated there.

```bash
.venv/bin/python experiments/semantic-memory-search/worlds.py \
  --output "$MEMORY_DATA" --train 10000 --validation 500 --test 500 --seed 42 --replace

.venv/bin/python - <<'PYTHON'
import json, os
from pathlib import Path
root = Path(os.environ['MEMORY_DATA'])
with (root / 'train.jsonl').open() as stream:
    world = json.loads(stream.readline())
for episode in world['episodes']:
    print(episode['id'], episode['kind'], episode['text'])
for check in world['checks']:
    print('\nCHECK', check['label'], 'after', check['after'])
    print('STATE', check['facts'])
    for question in check['questions'] + check['probes']:
        print(question['question'], '=>', question['answer'])
PYTHON
```

The dataset has **10,000 training worlds, 500 validation worlds and 500 test
worlds**. Each world has four state checkpoints and 42 QA targets across those
checkpoints, plus one counterfactual QA target. Thus training has 420,000 ordinary
QA targets plus 10,000 counterfactual targets. Initial/repeated checks deliberately
share some questions; these are not 420,000 unique phrasings. Counterfactual QA is
currently an evaluation control, not an additional training loss.

Training worlds have 4-12 people, 3-6 companies, new-entity additions, 6-16 value
changes and repeated confirmations. Ordinary source clauses use four phrasings
per relation; ordinary QA uses two templates per group question type. All names
are disjoint between splits. Test has 125 worlds in each profile: ordinary unseen
names, two reserved four-update relation orders, long histories (80-96 messages,
up to 16 people/eight companies), and held-out clause/QA wordings. The order test
holds out exact update-order patterns, not every possible logical composition.
`manifest.json` records actual message counts/ranges, per-type QA counts, file
sizes/hashes and most-frequent-answer fractions. The yes/no groups are sampled
to reduce constant-answer shortcuts; report per-type scores, not just averages.

Inspect that multiple entities/companies occur in questions, updates really
change facts, repeats preserve state and the untouched probes retain their
answers. These are synthetic explicit updates, not a natural-data benchmark.
The labels and operations are targets/audit metadata, never writer inputs.

## 3. Software tests and tokenizer-only preflight

```bash
.venv/bin/python -m pytest experiments/semantic-memory-search/test_memory.py -q

.venv/bin/python experiments/semantic-memory-search/run.py train \
  --data "$MEMORY_DATA" --output runs/semantic-memory-search/worlds/preflight-host \
  --dry-run --val-worlds 500 --max-length 4096
```

Preflight checks all train/validation examples and test sequence shapes. It loads
only the tokenizer; no model, optimizer or training. It rejects
oversized sequences and never truncates. Tests check gradients from both losses
through recurrent memory into earlier writes, frozen base parameters, input
separation, data consistency, multi-entity answer labels and archive generation.
Test backward passes do not run optimizer steps or measure model quality.

## 4. Provenance and two-step smoke

```bash
mkdir -p "$MEMORY_RUN"
git rev-parse HEAD > "$MEMORY_RUN/commit.txt"
git status --short > "$MEMORY_RUN/git-status.txt"
git diff --binary > "$MEMORY_RUN/working-tree.patch"
.venv/bin/python -m pip freeze > "$MEMORY_RUN/environment.txt"
cp "$MEMORY_DATA/manifest.json" "$MEMORY_RUN/data-manifest.json"
tar --exclude='__pycache__' -czf "$MEMORY_RUN/code.tar.gz" \
  experiments/semantic-memory-search src pyproject.toml

.venv/bin/python -u experiments/semantic-memory-search/run.py train \
  --data "$MEMORY_DATA" --output "$MEMORY_RUN/smoke" --device cuda \
  --steps 2 --val-every 1 --val-worlds 2 --questions-per-state 1 \
  --slots 32 --width 128 --fact-weight 1 --seed 42 \
  2>&1 | tee "$MEMORY_RUN/smoke.log"
```

This is real training, to be run only by the user on the GPU machine. Inspect
finite answer/fact CE, gradient norm, `smoke/completed.json`, `best.pt`, `last.pt`
and `checkpoint.json`. CPU tests cannot guarantee GPU peak memory or convergence.
One optimizer step processes a world prefix and several reads, not one document.

Check checkpoint loading and generation on two worlds:

```bash
.venv/bin/python -u experiments/semantic-memory-search/run.py evaluate \
  --data "$MEMORY_DATA" --checkpoint "$MEMORY_RUN/smoke/best.pt" \
  --output "$MEMORY_RUN/smoke-evaluation" --device cuda --limit 2 \
  --questions-per-state 1 --conditions memory,null --decode-facts \
  --max-new-tokens 256 --fact-max-new-tokens 1024 \
  2>&1 | tee "$MEMORY_RUN/smoke-evaluation.log"
```

Each world has four state checkpoints. Even two worlds mean multiple generations:
ordinary questions plus changed/untouched probes, fact decoding and a
counterfactual read. Fact decoding is longer than short QA. Every generation logs
world/stage/type, generated-token count and elapsed time. Inspect speed before
increasing `--limit`; there is no automatic full-dataset generation.

## 5. Main joint training

Start fresh, not from smoke weights:

```bash
.venv/bin/python -u experiments/semantic-memory-search/run.py train \
  --data "$MEMORY_DATA" --output "$MEMORY_RUN/train" --device cuda \
  --organization recurrent --slots 32 --width 128 \
  --epochs 4 --val-every 500 --val-worlds 32 --questions-per-state 2 \
  --lr 1e-4 --fact-weight 1 --max-length 4096 --seed 42 \
  2>&1 | tee "$MEMORY_RUN/train.log"
```

The main run uses **four shuffled passes over all 10,000 worlds: 40,000 optimizer
steps**, not 100 smoke steps. Every world is visited once per pass. The state
checkpoint rotates so each of a world's initial, repeated, updated and final states
is trained once across the four passes. Each step writes the complete selected
prefix, reads sampled questions and the changed/untouched probes, and decodes the
complete current fact state. Writer inputs contain no question or gold labels.

Loss is mean QA CE plus fact CE (weight 1). Full gradient unrolling through the
prefix is used; base Qwen stays frozen. This is a declared starting training
budget, not a guarantee of convergence. One step contains multiple source passes
and several read passes. Estimate runtime from the first steps and validation
cycle on your GPU; there is no measured runtime or peak VRAM claim yet. Training
logs step, epoch, total steps, losses, gradient norm and elapsed seconds.

`--steps` is an explicit override used for the two-step smoke. Do not include it
in the main command if you want all four epochs. Sampling questions does not
expose every QA target on every visit; this is recorded by the fixed seed and
sampling code. Longer histories and complete QA evaluation are separate from
increasing the training budget.

Validation CE uses 32 fixed randomly selected validation worlds and fixed
checkpoints/questions every 500 steps, including step 0. Their IDs are saved in
`run.json`. It does not generate answers on all 500 validation worlds each time.
`best.pt` is selected by combined CE; `last.pt` records final weights. Generation metrics
remain necessary to judge content fidelity. Checkpoints contain learned module
weights, not runtime memory. Optimizer/RNG resume is not implemented.

## 6. Small validation with controls

```bash
.venv/bin/python -u experiments/semantic-memory-search/run.py evaluate \
  --data "$MEMORY_DATA" --checkpoint "$MEMORY_RUN/train/best.pt" \
  --output "$MEMORY_RUN/validation" --device cuda --split validation --limit 4 \
  --questions-per-state 2 --decode-facts \
  --conditions memory,null,shuffled,full_context,no_source \
  --max-new-tokens 256 --fact-max-new-tokens 1024 \
  2>&1 | tee "$MEMORY_RUN/validation.log"
```

Set `--questions-per-state 0` only when intentionally evaluating all question
types. Sample selection is deterministic and shared across controls. A `--limit`
less than two is rejected because shuffled-memory controls need another world.
Do not tune on test. Choose settings using validation, then use the explicit
held-out test command in section 8.

Outputs:

- `predictions.jsonl`: immediately flushed per generation; includes errors and targets.
- `summary.json`: updated after each prediction; per-type/stage/profile exact match and fact P/R/F1.
- `episodes.jsonl`: original text and token IDs; not used by memory-only reads.
- `memory.pt`: latent tensors per world/checkpoint, with world IDs and prefix lengths.
- `run.json`: checkpoint hash, model revision, data hashes, code hashes and arguments.
- `storage.json`: semantic-state and episodic-archive bytes.
- `completed.json`: written only after all requested evaluation work finishes.

A stopped run retains partial results but cannot resume automatically. Do not
mistake its summary for a complete comparison. The memory condition must beat
zero/shuffled controls and follow counterfactual writes. Also inspect changed
and untouched facts, repeated-message checks, group questions and provenance.
A result better than no-source alone is insufficient.

## 7. Matched independent-record control

For the organization comparison, train the independent organization with
identical data, seed, steps, width and slots:

```bash
.venv/bin/python -u experiments/semantic-memory-search/run.py train \
  --data "$MEMORY_DATA" --output "$MEMORY_RUN/independent-train" --device cuda \
  --organization independent --slots 32 --width 128 \
  --epochs 4 --val-every 500 --val-worlds 32 --questions-per-state 2 \
  --lr 1e-4 --fact-weight 1 --max-length 4096 --seed 42 \
  2>&1 | tee "$MEMORY_RUN/independent-train.log"

.venv/bin/python -u experiments/semantic-memory-search/run.py evaluate \
  --data "$MEMORY_DATA" --checkpoint "$MEMORY_RUN/independent-train/best.pt" \
  --output "$MEMORY_RUN/independent-validation" --device cuda --split validation --limit 4 \
  --questions-per-state 2 --decode-facts \
  --conditions memory,null,shuffled,full_context,no_source \
  --max-new-tokens 256 --fact-max-new-tokens 1024 \
  2>&1 | tee "$MEMORY_RUN/independent-validation.log"
```

Both banks contain 32 x 128 float32 values; reader capacity is matched, module
parameter counts are recorded and are not identical. The episodic archive and
prefix metadata are additional storage. The semantic bank is not guaranteed to
be smaller than source text: this setup cannot establish compression. It also does not
establish learned source-pointer allocation, unrestricted identity resolution,
uncertain updates or natural-language generalization.

## 8. Held-out test after validation

Freeze the checkpoint, generation settings and evaluation budget before opening
test results. This command uses the selected `train/best.pt` without further
training. GPU selection follows the exported `CUDA_VISIBLE_DEVICES` from section 1.

```bash
.venv/bin/python -u experiments/semantic-memory-search/run.py evaluate \
  --data "$MEMORY_DATA" --checkpoint "$MEMORY_RUN/train/best.pt" \
  --output "$MEMORY_RUN/test" --device cuda --split test --limit 4 \
  --questions-per-state 2 --decode-facts \
  --conditions memory,null,shuffled,full_context,no_source \
  --max-length 4096 --max-new-tokens 256 --fact-max-new-tokens 1024 \
  2>&1 | tee "$MEMORY_RUN/test.log"
```

This is a **small test evaluation**, not the full test benchmark. The first four
worlds contain one of each profile: `standard`, `new_order`, `long_history`,
`new_wording`. One world per profile cannot support a reliable generalization
claim. With the current generator this command makes 340 generations, including
all controls, probes, fact decoding and counterfactual reads; inspect the logged
progress rather than estimating runtime from the world count alone.

For the full held-out evaluation, decide that budget in advance and change
`--limit 4` to `--limit 500`, `--questions-per-state 2` to
`--questions-per-state 0`, and use `--output "$MEMORY_RUN/test-full"` with
`tee "$MEMORY_RUN/test-full.log"`. That evaluates all 125 worlds per profile and
all question types: **107,500 generations** with the five conditions and fact
decoding. This is a separate, potentially long evaluation, never automatically
started by training. Do not select settings based on the small test scores.

Check `test/completed.json` and `test/summary.json` (or `test-full/` for the full
run). The summary contains per-profile keys such as
`memory/profile=long_history/group_employers`, as well as per-type and per-stage
scores. Preserve `predictions.jsonl`, `memory.pt` and `episodes.jsonl` for errors
and provenance. Partial summaries without `completed.json` are incomplete runs.

If the independent-record control was trained, run the same test command with
`--checkpoint "$MEMORY_RUN/independent-train/best.pt"`, a distinct output/log
name such as `independent-test`, and exactly the same world/question budget.

Report results by test profile as well as by question type. The test set is for
final evaluation after validation-based choices; do not choose hyperparameters
on its new-order, long-history or new-wording scores. Generated data lives under
ignored `runs/`; Git transfers the generator and runbook, not the dataset files.
