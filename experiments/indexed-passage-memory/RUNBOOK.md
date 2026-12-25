# Indexed passage memory runbook

No `export`, `PYTHONPATH`, or virtualenv activation is required. Commands below
use the project interpreter directly. Start in the repository root:

```bash
cd /media/sveta/hdisk6/singnet/memWMLM
```

Scripts locate the local `src/` package and default data directories relative
to their own location, even when called from another working directory. Explicit
relative path overrides still resolve against the current working directory.

Every new run/bank/report needs a new output
path; commands refuse to overwrite existing directories. Preserve old results.
Qwen3-1.7B must already be in the local Hugging Face cache at the revision in the
config. The loader uses `local_files_only=True`. A CUDA device is required for
practical full-size training; `--device cpu` is intended for diagnosis only.

## 1. Environment and data

The existing project environment supplies Torch, Transformers and memwmlm.
The added index dependency is `faiss-cpu`; tested locally with version 1.16.0.
If missing, install into the project environment:

```bash
.venv/bin/python -m pip install -r experiments/indexed-passage-memory/requirements.txt
```

```bash
.venv/bin/python experiments/indexed-passage-memory/fetch_data.py
.venv/bin/python experiments/indexed-passage-memory/prepare.py
.venv/bin/python -m pytest -q experiments/indexed-passage-memory/test_indexed.py
```

The download defaults to `datasets/indexed-passage-memory/quail-raw`; preparation
writes `runs/indexed-passage-memory/quail-data`. Training and bank commands use
that prepared dataset by default. Override with `--output`/`--raw`/`--data-dir`
only when needed.

Data preparation has already been run in the current workspace. Reuse that
prepared directory; do not run `prepare.py` over it. Raw data and runs are ignored
by Git. The manifest records source revision, hashes, filtering and split counts.

## 2. Establish the text ceiling

Start with 32 questions as a smoke check, not a reportable result:

```bash
.venv/bin/python experiments/indexed-passage-memory/bank.py baseline \
  --split validation \
  --limit-questions 32 \
  --output runs/indexed-passage-memory/text-smoke
```

Inspect `report.json` and `predictions.jsonl`, including invalid answer letters.
For the complete 896-question validation use `--limit-questions 0` and a new
output directory. Both correct-text and no-source conditions use the same
frozen Qwen and questions. A low text ceiling is a reason to diagnose before a
long training run.

## 3. Smoke train, then a bounded pilot

Create a separate two-step config without changing the main one:

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
p = Path('experiments/indexed-passage-memory/qwen3-1.7b.json')
cfg = json.loads(p.read_text())
cfg.update(steps=2, validation_every=1, validation_questions=2)
out = Path('runs/indexed-passage-memory/smoke-config.json')
with out.open('x') as stream:
    json.dump(cfg, stream, indent=2)
PY
.venv/bin/python experiments/indexed-passage-memory/run.py \
  --config runs/indexed-passage-memory/smoke-config.json \
  --output runs/indexed-passage-memory/train-smoke
```

The default pilot uses 10,000 steps, with four questions per step and validation
every 100 steps. This is a training budget, not a guarantee of convergence.
Review the ceiling and smoke first, then monitor retrieval and reading progress.

```bash
.venv/bin/python experiments/indexed-passage-memory/run.py \
  --output runs/indexed-passage-memory/train-learned-128
```

Inspect `train.jsonl`: answer loss, retrieval loss, gradient norm, oracle fraction,
number of questions sharing the write, source hit@1/@k, and oracle answer CE.
`best.pt` and `last.pt` include config, source hashes and dataset identity.
Resume an interrupted run in its original directory:

```bash
.venv/bin/python experiments/indexed-passage-memory/run.py \
  --output runs/indexed-passage-memory/train-learned-128 \
  --resume runs/indexed-passage-memory/train-learned-128/last.pt
```

Resume restores the saved config and RNG states; it does not extend the budget.
The only search representation is a separately learned key (`key_width: 128`).
The content writer still produces eight vectors of width 1024 for reading.
There is no mean-content search or key-mode switch. Checkpoint format v3 rejects
older checkpoints; start a fresh run and rebuild its bank.

## 4. Freeze memory and build both indexes

```bash
.venv/bin/python experiments/indexed-passage-memory/bank.py build \
  --split validation \
  --checkpoint runs/indexed-passage-memory/train-learned-128/best.pt \
  --output runs/indexed-passage-memory/bank-validation-best
```

This encodes all 56 validation passages and creates `bank.pt`, `hnsw.faiss`,
`exact.faiss` and a manifest. The same records/keys feed both indexes. Encoding
and index construction are timed separately. Indexes are tied to the exact
checkpoint hash. To evaluate `last.pt`, build a separate bank from it.

## 5. Separate retrieval errors from reading errors

```bash
.venv/bin/python experiments/indexed-passage-memory/bank.py evaluate \
  --checkpoint runs/indexed-passage-memory/train-learned-128/best.pt \
  --bank runs/indexed-passage-memory/bank-validation-best \
  --limit-questions 32 \
  --output runs/indexed-passage-memory/eval-validation-smoke
```

Then use `--limit-questions 0` and a new output directory for all validation
questions. Defaults compare `hnsw,exact,oracle,null,shuffled,oracle_text`.
Reports contain raw correct/total/invalid counts; retrieval hit@1/@k; HNSW
agreement with exact top-k; lookup, question encoding and generation timings.
`predictions.jsonl` and `retrieval.jsonl` retain per-question evidence. An ANN
recall measurement is not a QA score.

To vary lookup accuracy/cost on the same bank, add `--ef-search 128`. To vary how
many blocks the reader sees, add `--top-k 8`; this also changes reading cost and
differs from the training top-k. Use distinct report directories. No index
rebuild is required for these two search-time parameters. Do not select settings
on test results.

## 6. New questions on known passages, then unseen test passages

```bash
.venv/bin/python experiments/indexed-passage-memory/bank.py build \
  --split train --question-set probe \
  --checkpoint runs/indexed-passage-memory/train-learned-128/best.pt \
  --output runs/indexed-passage-memory/bank-train-probe
.venv/bin/python experiments/indexed-passage-memory/bank.py evaluate \
  --checkpoint runs/indexed-passage-memory/train-learned-128/best.pt \
  --bank runs/indexed-passage-memory/bank-train-probe \
  --output runs/indexed-passage-memory/eval-train-probe
```

This bank contains all 503 train passages, queried by the 1,546 held-out questions.
Once protocol/settings are fixed on validation, repeat build with `--split test`
and a fresh bank path, then evaluate that bank with a fresh report path. All
1,924 local test questions will run by default. Do not pool smoke, validation,
train-probe and test scores into one comparison.
