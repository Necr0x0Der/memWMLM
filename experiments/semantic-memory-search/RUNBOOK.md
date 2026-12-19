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

Use one data directory. If already prepared with this generator, reuse it.
Generation rejects an existing output directory rather than replacing your data.

```bash
.venv/bin/python experiments/semantic-memory-search/worlds.py \
  --output "$MEMORY_DATA" --train 128 --validation 24 --test 24 --seed 42

.venv/bin/python - <<'PYTHON'
import json, os
from pathlib import Path
root = Path(os.environ['MEMORY_DATA'])
world = json.loads((root / 'train.jsonl').read_text().splitlines()[0])
for episode in world['episodes']:
    print(episode['id'], episode['kind'], episode['text'])
for check in world['checks']:
    print('\nCHECK', check['label'], 'after', check['after'])
    print('STATE', check['facts'])
    for question in check['questions'] + check['probes']:
        print(question['question'], '=>', question['answer'])
PYTHON
```

Inspect that multiple entities/companies occur in questions, updates really
change facts, repeats preserve state and the untouched probes retain their
answers. These are synthetic explicit updates, not a natural-data benchmark.
The labels and operations are targets/audit metadata, never writer inputs.

## 3. Software tests and tokenizer-only preflight

```bash
.venv/bin/python -m pytest experiments/semantic-memory-search/test_memory.py -q

.venv/bin/python experiments/semantic-memory-search/run.py train \
  --data "$MEMORY_DATA" --output runs/semantic-memory-search/worlds/preflight-host \
  --dry-run --val-worlds 24 --max-length 2048
```

Preflight loads only the tokenizer; no model, optimizer or training. It rejects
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
  --max-new-tokens 96 --fact-max-new-tokens 1024 \
  2>&1 | tee "$MEMORY_RUN/smoke-evaluation.log"
```

Each world has four state checkpoints. Even two worlds mean multiple generations:
ordinary questions plus changed/untouched probes, fact decoding and a
counterfactual read. Fact decoding is longer than short QA. Every generation logs
world/stage/type, generated-token count and elapsed time. Inspect speed before
increasing `--limit`; there is no automatic full-dataset generation.

## 5. Short joint-learning pilot

Start fresh, not from smoke weights:

```bash
.venv/bin/python -u experiments/semantic-memory-search/run.py train \
  --data "$MEMORY_DATA" --output "$MEMORY_RUN/train" --device cuda \
  --organization recurrent --slots 32 --width 128 \
  --steps 100 --val-every 20 --val-worlds 4 --questions-per-state 2 \
  --lr 1e-4 --fact-weight 1 --max-length 2048 --seed 42 \
  2>&1 | tee "$MEMORY_RUN/train.log"
```

Each step samples one world and one of its four checkpoints, writes the entire
prefix without seeing its questions, then reads that same state for sampled
questions, diagnostic probes and complete fact reconstruction. Loss is mean QA
CE plus fact CE (weight 1). Full gradient unrolling through the prefix is used;
base Qwen stays frozen. This is a 100-step pilot, not a claimed convergence budget.

Validation CE uses fixed worlds/checkpoints/questions, including step 0. `best.pt`
is selected by combined CE; `last.pt` records final weights. Generation metrics
remain necessary to judge content fidelity. Checkpoints contain learned module
weights, not runtime memory. Optimizer/RNG resume is not implemented.

## 6. Small validation with controls

```bash
.venv/bin/python -u experiments/semantic-memory-search/run.py evaluate \
  --data "$MEMORY_DATA" --checkpoint "$MEMORY_RUN/train/best.pt" \
  --output "$MEMORY_RUN/validation" --device cuda --split validation --limit 4 \
  --questions-per-state 2 --decode-facts \
  --conditions memory,null,shuffled,full_context,no_source \
  --max-new-tokens 96 --fact-max-new-tokens 1024 \
  2>&1 | tee "$MEMORY_RUN/validation.log"
```

Set `--questions-per-state 0` only when intentionally evaluating all question
types. Sample selection is deterministic and shared across controls. A `--limit`
less than two is rejected because shuffled-memory controls need another world.
Do not tune on test. Choose limits/settings using validation, then explicitly
repeat with `--split test` and a new output directory.

Outputs:

- `predictions.jsonl`: immediately flushed per generation; includes errors and targets.
- `summary.json`: updated after each prediction; per-type exact match, fact P/R/F1.
- `episodes.jsonl`: original text and token IDs; not used by memory-only reads.
- `memory.pt`: latent tensors per world/checkpoint, with world IDs and prefix lengths.
- `run.json`: checkpoint hash, model revision, data hashes, code hashes and arguments.
- `completed.json`: written only after all requested evaluation work finishes.

A stopped run retains partial results but cannot resume automatically. Do not
mistake its summary for a complete comparison. The memory condition must beat
zero/shuffled controls and follow counterfactual writes. Also inspect changed
and untouched facts, repeated-message checks, group questions and provenance.
A result better than no-source alone is insufficient.

## 7. Matched independent-record control

Only after the pilot is informative, train the independent organization with
identical data, seed, steps, width and slots:

```bash
.venv/bin/python -u experiments/semantic-memory-search/run.py train \
  --data "$MEMORY_DATA" --output "$MEMORY_RUN/independent-train" --device cuda \
  --organization independent --slots 32 --width 128 \
  --steps 100 --val-every 20 --val-worlds 4 --questions-per-state 2 \
  --lr 1e-4 --fact-weight 1 --max-length 2048 --seed 42 \
  2>&1 | tee "$MEMORY_RUN/independent-train.log"

.venv/bin/python -u experiments/semantic-memory-search/run.py evaluate \
  --data "$MEMORY_DATA" --checkpoint "$MEMORY_RUN/independent-train/best.pt" \
  --output "$MEMORY_RUN/independent-validation" --device cuda --split validation --limit 4 \
  --questions-per-state 2 --decode-facts \
  --conditions memory,null,shuffled,full_context,no_source \
  --max-new-tokens 96 --fact-max-new-tokens 1024 \
  2>&1 | tee "$MEMORY_RUN/independent-validation.log"
```

Both banks contain 32 x 128 float32 values; reader capacity is matched, module
parameter counts are recorded and are not identical. The episodic archive and
prefix metadata are additional storage. Default worlds do not exceed the memory
budget in raw bytes: this pilot cannot establish compression. It also does not
establish learned source-pointer allocation, unrestricted identity resolution,
uncertain updates or natural-language generalization.

Do not extend training automatically. First inspect whether the mechanism works,
then choose longer runs, tighter budgets and harder data with explicit controls.
