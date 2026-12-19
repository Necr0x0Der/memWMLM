# Re-DocRED extraction training and memory-write runbook

Run from the repository root in Bash. All Python commands use `.venv/bin/python`.
The user runs GPU training. Local preparation does not train a model.

This is the active extraction-first experiment under issue #33. The old
`run.py train` trains a vector interface and must not be used for this task.
The active entry point is **`extract.py`**.

## 1. Environment and GPU selection

Transfer the current branch and uncommitted/new experiment files to the GPU
machine; `git pull` alone does not transfer uncommitted files. Keep
`experiments/issue-22-record-fidelity/record_model.py`: only its tested LoRA linear
wrapper is reused, not its memory architecture. Do not copy `.venv` between hosts.

Create the environment only if it does not exist:

```bash
python3 -m venv .venv
```

Use a CUDA-enabled PyTorch build compatible with the host's driver, then:

```bash
.venv/bin/python -m pip install -e '.[dev]'
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
set -o pipefail

nvidia-smi
.venv/bin/python - <<'PYTHON'
import torch, transformers
print('torch:', torch.__version__, 'transformers:', transformers.__version__)
assert torch.cuda.is_available(), 'CUDA is unavailable'
assert torch.cuda.is_bf16_supported(), 'BF16 support is required'
print('GPU:', torch.cuda.get_device_name(0))
PYTHON
```

The variable is `CUDA_VISIBLE_DEVICES`, with a trailing `S`. For physical GPU 1,
set it to `1`; keep `--device cuda` in the commands below. The trainer uses one GPU,
not DDP. Peak VRAM has not yet been measured on a real training run.

Cache the pinned model revision while network access is available:

```bash
.venv/bin/python - <<'PYTHON'
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-1.7B',
                  revision='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e')
PYTHON
```

Model loading is local-only. On an offline host, transfer the complete cached
snapshot first. No additional PEFT dependency is required.

## 2. Fetch pinned source data

Repeat these environment variables in a new terminal:

```bash
export EXT_RAW=runs/semantic-memory-search/redocred/raw
export EXT_DATA=runs/semantic-memory-search/redocred/data-v2
export EXT_RUN=runs/semantic-memory-search/extraction-seed42-v2
export EXT_REV=ccfb54f5ddf5836027c87badda10f6dfc56efaac
export EXT_REL_REV=3eec8f2c6b12232e05d610b1e2758a34c566616e
```

If the prepared `EXT_DATA` directory was transferred with its manifest, do not
regenerate it. Otherwise fetch the source files, or transfer the same files from
`runs/semantic-memory-search/redocred/raw/` on the preparation machine:

```bash
mkdir -p "$EXT_RAW"
for filename in train_revised.json dev_revised.json test_revised.json; do
  curl -L --fail \
    "https://raw.githubusercontent.com/tonytan48/Re-DocRED/$EXT_REV/data/$filename" \
    -o "$EXT_RAW/$filename" || exit 1
done
curl -L --fail \
  "https://raw.githubusercontent.com/ridiculouz/TaG/$EXT_REL_REV/data/docred/rel_info.json" \
  -o "$EXT_RAW/rel_info.json" || exit 1

.venv/bin/python - <<'PYTHON'
import hashlib, os
from pathlib import Path
root = Path(os.environ['EXT_RAW'])
expected = {
    'train_revised.json': 'c40a137a1c57f3e2daaf5ebf511eaa1518f9305ffaa3052d46271921a91826f2',
    'dev_revised.json': '051ee1d057204a5d08ef5502beacdadf191245b5eaf0e29ec2c607cf002c016f',
    'test_revised.json': 'ea673b7ef91e16510d7eb88863d3903e47318dc5653ef361266f27ae3b84723c',
    'rel_info.json': '5ecf4e5e55c179fc83a3a3d19baa01efffecb26ba5edc0b4ac5a54ddf61fe3de',
}
for name, digest in expected.items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name
print('Pinned source hashes match')
PYTHON

.venv/bin/python experiments/semantic-memory-search/prepare_extraction.py \
  --source "$EXT_RAW" --output "$EXT_DATA"
```

The relation dictionary is a published DocRED metadata copy in TaG, pinned
separately. The converter records input hashes and both revisions. Output
must not already exist. Source texts are tokenized sentences, not original
Wikipedia HTML; both these tokens and a readable rendering are preserved.

Expected conversion: **3,019 train / 490 validation / 490 test documents**,
with **85,079 / 16,918 / 17,109 facts**. One training article (`Lark Force`) is
excluded because its title overlaps validation. Held-out titles and content stay
reserved even when their documents are quarantined.

The converter excludes entire documents with conflicting entity types or exactly
duplicate typed-span clusters. It does **not** choose types by majority vote,
break ties alphabetically, or merge entity clusters. It quarantines **33 train /
10 validation / 10 test documents**: respectively 29/9/9 type conflicts and 4/1/1
duplicate clusters. `quarantine.jsonl` preserves each excluded document's full
source annotation, split, source index, ID, title and detected issues. The
manifest records its hash and per-split counts. Unexpected conversion errors
still stop preparation rather than being silently skipped.

This is a deterministic filtered subset, not a manually corrected or guaranteed
error-free dataset. Evaluation covers the retained 490-document splits; do not
compare it directly with old 500-document results or official benchmark scores.
The exclusion rule is fixed before model evaluation and does not depend on its
predictions. Keep the quarantine file for later manual review.

**Migration:** regenerate into `data-v2`; do not overwrite or reuse `data-v1`.
The loader rejects the old majority-normalized data schema, and evaluation rejects
checkpoints from that schema. Use new run directories and train a fresh adapter.
A transferred dataset must contain the complete v2 directory, including
`quarantine.jsonl`. Verify it before training:

```bash
.venv/bin/python - <<'PYTHON'
import json, os, sys
from pathlib import Path
sys.path.insert(0, 'experiments/semantic-memory-search')
from prepare_extraction import load_split
root = Path(os.environ['EXT_DATA'])
expected = {'train': (3019, 85079), 'validation': (490, 16918), 'test': (490, 17109)}
for split, (documents, facts) in expected.items():
    rows, manifest = load_split(root, split)
    assert len(rows) == documents, split
    assert sum(len(row['target']['facts']) for row in rows) == facts, split
assert manifest['quarantine']['documents'] == {'train': 33, 'validation': 10, 'test': 10}
for line in (root / 'quarantine.jsonl').read_text().splitlines():
    row = json.loads(line)
    print(row['split'], row['title'], row['issues'])
print('Prepared v2 counts and hashes match')
PYTHON
```

Only tokenized document text and the fixed 96-relation/type schema enter the
model. Titles, gold spans, gold entities, relations, source evidence labels,
quarantine records and downstream questions do not enter the prompt.

## 3. Software checks and tokenization-only preflight

```bash
.venv/bin/python -m pytest experiments/semantic-memory-search/test_extraction.py -q

.venv/bin/python experiments/semantic-memory-search/extract.py train \
  --data "$EXT_DATA" --output runs/semantic-memory-search/redocred/preflight-data-v2-gpu-host \
  --dry-run --max-length 8192 --val-documents 490
```

`--dry-run` tokenizes all selected train and validation examples and writes
`preflight.json` / `run.json`. It does not load model weights or create an
optimizer. In the local check, maximum prompt-plus-target lengths were 5,796
train and 5,167 validation tokens. No example was truncated. Over-limit examples
cause an explicit failure with their IDs; they are not silently skipped.

## 4. Run directory and provenance

Choose a new `EXT_RUN` for each attempt. Do not create the result subdirectories:
training/evaluation create them and reject existing destinations.

```bash
mkdir -p runs/semantic-memory-search
mkdir "$EXT_RUN"
git rev-parse HEAD > "$EXT_RUN/commit.txt"
git status --short > "$EXT_RUN/git-status.txt"
git diff --binary > "$EXT_RUN/working-tree.patch"
.venv/bin/python -m pip freeze > "$EXT_RUN/environment.txt"
cp "$EXT_DATA/manifest.json" "$EXT_RUN/data-manifest.json"
cp experiments/semantic-memory-search/RUNBOOK.md "$EXT_RUN/RUNBOOK.md"
tar --exclude='__pycache__' --exclude='.pytest_cache' -czf "$EXT_RUN/code.tar.gz" \
  experiments/semantic-memory-search \
  experiments/issue-22-record-fidelity/record_model.py src pyproject.toml
```

The archive includes new files that `git diff` omits. Use a persistent terminal
session such as tmux. `pipefail` prevents `tee` from hiding a Python failure.

## 5. Frozen-base extraction smoke

This measures the same task and schema without an adapter. It does not use gold
entities. Eight validation documents are a smoke sample, not the full baseline.

```bash
.venv/bin/python -u experiments/semantic-memory-search/extract.py evaluate \
  --data "$EXT_DATA" --output "$EXT_RUN/base-smoke" \
  --device cuda --split validation --limit 8 \
  --max-length 8192 --max-new-tokens 8192 \
  2>&1 | tee "$EXT_RUN/base-smoke.log"
```

A successful process can still produce invalid JSON or wrong spans; those are
measured failures. Check `summary.json`, `predictions.jsonl`, and `memory.sqlite`.
Invalid/truncated predictions retain the source episode but write no entities or
facts. The program never substitutes the gold extraction.

## 6. Training smoke, then the main run

The smoke uses actual Qwen weights, eight train documents, two validation
examples and two optimizer steps. Run this only on the GPU machine:

```bash
.venv/bin/python -u experiments/semantic-memory-search/extract.py train \
  --data "$EXT_DATA" --output "$EXT_RUN/train-smoke" --device cuda \
  --train-documents 8 --val-documents 2 --steps 2 --val-every 1 \
  --rank 16 --alpha 32 --lr 2e-4 --accumulation 1 --head-chunk 128 \
  --max-length 8192 --seed 42 \
  2>&1 | tee "$EXT_RUN/train-smoke.log"

.venv/bin/python -u experiments/semantic-memory-search/extract.py evaluate \
  --data "$EXT_DATA" --checkpoint "$EXT_RUN/train-smoke/best.pt" \
  --output "$EXT_RUN/trained-smoke" --device cuda --split validation --limit 8 \
  --max-length 8192 --max-new-tokens 8192 \
  2>&1 | tee "$EXT_RUN/trained-smoke.log"
```

Confirm `train-smoke/completed.json`, `best.pt`, and the evaluated SQLite file.
Smoke weights are not used to initialize the main run:

```bash
.venv/bin/python -u experiments/semantic-memory-search/extract.py train \
  --data "$EXT_DATA" --output "$EXT_RUN/train" --device cuda \
  --rank 16 --alpha 32 --steps 2000 --lr 2e-4 --accumulation 4 \
  --head-chunk 128 --max-length 8192 --val-every 100 --val-documents 32 --seed 42 \
  2>&1 | tee "$EXT_RUN/train.log"
```

The base Qwen is frozen; LoRA q/k/v/o projections are active during training and
inference. Loss is mean response-token CE per document, including EOS, averaged
over four sampled documents per optimizer step. Prompt tokens are not targets.
There is no QA loss, gold routing, vector writer, memory-token training or memory
projector. AdamW uses zero weight decay and clipping 1; there is no scheduler.
Gradient checkpointing and chunked/checkpointed output-head CE reduce memory use.

Validation CE uses a fixed random sample of 32 documents; its IDs are recorded.
Checkpoints are selected by lowest CE, including step 0. `best.pt` is atomically
updated on improvement; `checkpoint.json` records its hash and selected step.
`completed.json` is written only after all requested steps finish.

**Resume is not implemented.** Optimizer and RNG state are not saved. A saved
`best.pt` remains evaluable after interruption; it is not a full resume checkpoint.
Passing `--checkpoint` to train is rejected. After OOM, keep the old logs and use
an explicitly revised configuration and new output directory. Lowering
`--head-chunk` may reduce output-head memory; lowering accumulation does not reduce
per-document activation memory. Do not silently truncate documents.

## 7. Full validation comparison

Use exactly the same validation documents and generation limits for base and
trained extraction:

```bash
.venv/bin/python -u experiments/semantic-memory-search/extract.py evaluate \
  --data "$EXT_DATA" --output "$EXT_RUN/base-validation" --device cuda \
  --split validation --max-length 8192 --max-new-tokens 8192 \
  2>&1 | tee "$EXT_RUN/base-validation.log"

.venv/bin/python -u experiments/semantic-memory-search/extract.py evaluate \
  --data "$EXT_DATA" --checkpoint "$EXT_RUN/train/best.pt" \
  --output "$EXT_RUN/trained-validation" --device cuda \
  --split validation --max-length 8192 --max-new-tokens 8192 \
  2>&1 | tee "$EXT_RUN/trained-validation.log"

.venv/bin/python - <<'PYTHON'
import json, os
from pathlib import Path
root = Path(os.environ['EXT_RUN'])
for condition in ('base-validation', 'trained-validation'):
    report = json.loads((root / condition / 'summary.json').read_text())
    print(condition, 'documents:', report['documents'], 'invalid:', report['invalid_rate'])
    for name, result in report['metrics'].items():
        print(name, {k: round(result[k], 4) for k in ('precision', 'recall', 'f1')})
PYTHON
```

Primary diagnostic: `relations_linked` micro F1, alongside invalid-output rate,
entity/mention metrics and `relations_strict` F1. Linked scoring aligns predicted
entities to gold only **after generation**, through an exact typed span shared
with exactly one gold cluster. Ambiguous matches do not align. Strict relations
require exact complete typed mention clusters. Duplicate aligned predictions do
not earn extra true positives. Failed documents have zero predicted facts and
still contribute all their gold facts to the recall denominator.

These are custom end-to-end metrics, **not official DocRED gold-entity F1**. Report
all of them. A higher F1 is evidence about extraction, not entity matching across
messages, memory updates, storage compression or RAG superiority. Memory-swap
controls do not apply yet because this stage does not answer questions from memory;
the frozen-base condition is the relevant initial control.

## 8. Inspect the written memory

Evaluation writes `memory.sqlite` from predictions before calculating scores.
Every document is an independent memory namespace. The source text is preserved
even for extraction failures. This command checks references and displays a few
predicted facts with their source text:

```bash
.venv/bin/python - <<'PYTHON'
import json, os, sqlite3
from pathlib import Path
path = Path(os.environ['EXT_RUN']) / 'trained-validation' / 'memory.sqlite'
db = sqlite3.connect(f'{path.resolve().as_uri()}?mode=ro', uri=True)
assert not db.execute('PRAGMA foreign_key_check').fetchall()
for table in ('episodes', 'entities', 'facts', 'extraction_status'):
    print(table, db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0])
for subject, relation, obj, episode, text in db.execute('''
    SELECT s.mentions, f.relation, o.mentions, f.episode_id, e.text
    FROM facts f JOIN entities s ON f.subject=s.id
    JOIN entities o ON f.object=o.id JOIN episodes e ON f.episode_id=e.id
    ORDER BY f.id LIMIT 5
'''):
    print(json.loads(subject), relation, json.loads(obj), episode, text[:300])
db.close()
PYTHON
```

The database stores source token arrays, readable text, predicted mention spans
with recovered surface strings, entity types and fact endpoints. It contains no
gold relations. A schema-valid prediction can still be factually wrong; inspect
it against its source and the held-out extraction metrics.

## 9. Held-out test and artifacts

Freeze configuration after validation. Run both conditions on the full test
split, with new output directories:

```bash
.venv/bin/python -u experiments/semantic-memory-search/extract.py evaluate \
  --data "$EXT_DATA" --output "$EXT_RUN/base-test" --device cuda \
  --split test --max-length 8192 --max-new-tokens 8192 \
  2>&1 | tee "$EXT_RUN/base-test.log"

.venv/bin/python -u experiments/semantic-memory-search/extract.py evaluate \
  --data "$EXT_DATA" --checkpoint "$EXT_RUN/train/best.pt" \
  --output "$EXT_RUN/trained-test" --device cuda \
  --split test --max-length 8192 --max-new-tokens 8192 \
  2>&1 | tee "$EXT_RUN/trained-test.log"
```

Keep the data manifest, `quarantine.jsonl`, preflight report, environment/code archive, training
logs, `best.pt`, `checkpoint.json`, `completed.json`, and each evaluation's
`run.json`, `summary.json`, `predictions.jsonl`, and `memory.sqlite`. Repeat seeds
43 and 44 with the same prepared data and fixed settings before making a robust
quality claim. No automatic retraining, publication or push is part of these commands.
