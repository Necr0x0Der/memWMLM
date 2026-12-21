# Running Stage A

Run commands from the repository root using the existing `.venv` environment.
PyTorch, Transformers, and pytest from `pyproject.toml` are required. The tokenizer
and Qwen3-1.7B are loaded only from the local Hugging Face cache, at revision
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. The script downloads nothing.
The user runs GPU training after the checks. CPU tests use tiny random Qwen and
do not require loading the 1.7B model.

## 1. Implementation checks

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -m pytest experiments/semantic-memory-search/test_memory.py -q
```

Checks cover selective replacement and unchanged rows, gradients to the writer,
no gradients to frozen Qwen, exclusion of gold values from writer inputs,
reader content sensitivity, row-order invariance, controls, generator labels,
and a training/evaluation cycle with a tiny model. These are software checks,
not evidence of learned answering ability.

## 2. Small diagnostic dataset

```bash
.venv/bin/python experiments/semantic-memory-search/worlds.py \
  --output runs/semantic-memory-search/stage-a/diagnostic-data \
  --train 64 --validation 16 --test 16 --seed 42
```

An existing directory is not overwritten. The old `worlds/data` dataset is
incompatible with the new format. `--replace` is allowed only for a directory
containing exactly the generator's four files; do not use it on saved runs.

## 3. Tokenizer preflight without loading the model

```bash
.venv/bin/python experiments/semantic-memory-search/run.py train \
  --data runs/semantic-memory-search/stage-a/diagnostic-data \
  --output runs/semantic-memory-search/stage-a/preflight-address-key \
  --dry-run --val-worlds 16
```

This checks train and validation, including alternative writes. Text and targets
are never truncated. The new implementation has no `--width`, `--slots`, or
`--fact-weight`: width is `model.config.hidden_size`, and the number of rows is
the number of live addresses. Address representations are stored in addition
to value vectors.

## 4. Short GPU smoke test

Select an available GPU through `CUDA_VISIBLE_DEVICES` in your environment.

```bash
.venv/bin/python -u experiments/semantic-memory-search/run.py train \
  --data runs/semantic-memory-search/stage-a/diagnostic-data \
  --output runs/semantic-memory-search/stage-a/smoke-address-key \
  --device cuda --steps 6 --val-every 3 --val-worlds 2 \
  --generation-worlds 1 --questions-per-state 3 --seed 42
```

Six steps exercise all three curriculum phases but do not train useful memory.
Check finite loss/gradients and the creation of `best.pt`, `last.pt`,
`metrics.jsonl`, `validation-*.json`, and `completed.json`.

## 5. Diagnostic training

```bash
.venv/bin/python -u experiments/semantic-memory-search/run.py train \
  --data runs/semantic-memory-search/stage-a/diagnostic-data \
  --output runs/semantic-memory-search/stage-a/diagnostic-train-address-key \
  --reader-key address --device cuda --steps 1000 --val-every 100 --val-worlds 8 \
  --generation-worlds 2 --questions-per-state 3 --lr 1e-4 --seed 42
```

This run tests address-only reader keys against the earlier content-key run.
Reuse the same dataset; do not regenerate it. Keep 1,000 steps, seed 42, and the
same validation settings for the first comparison. This is a fresh training run,
not a continuation of the previous checkpoint. To reproduce the original key
construction, use `--reader-key address_content` and another fresh output path.
Evaluation reads the mode from the checkpoint, including legacy content-key checkpoints.

This is an initial diagnostic budget, not a convergence guarantee. Do not
continue a long run merely because CE decreases: inspect free answers,
memory/null/shuffled comparisons, and retention of untouched facts.
`run.json` records the model, revision, configuration, seed, library versions,
source hashes, and data manifest. `checkpoint.json` records the selected step
and weight hash. Checkpoints contain learned interface weights, not world
contents. Optimizer-state resume is not implemented; every run starts training anew.

## 6. Validation evaluation

```bash
.venv/bin/python -u experiments/semantic-memory-search/run.py evaluate \
  --data runs/semantic-memory-search/stage-a/diagnostic-data \
  --checkpoint runs/semantic-memory-search/stage-a/diagnostic-train-address-key/best.pt \
  --output runs/semantic-memory-search/stage-a/diagnostic-validation-address-key \
  --device cuda --split validation --limit 4 --questions-per-state 0 \
  --conditions memory,null,shuffled,no_source,full_context
```

`predictions.jsonl` is written as generation proceeds; `summary.json` reports
metrics by question type and list completeness. `storage.json` counts live
values, address representations, and logical IDs. Original messages are not
copied into a memory archive, and old values are not retained after SET.

`full_context` may require a larger `--max-length`; the script refuses
truncation. `--max-new-tokens` must also fit the gold answers. If the baseline
fails to follow the output format, investigate on validation rather than
interpreting its zero score as memory outperforming text.

For final evaluation after fixing settings, replace `--split validation` with
`--split test`, choose the agreed `--limit`, and use a new `--output` directory.
Test is not used for training or checkpoint selection. For a larger run, create
a new dataset with more worlds and record the protocol/budget in advance.
Do not mix this implementation's metrics with the previous recurrent-memory experiment.
