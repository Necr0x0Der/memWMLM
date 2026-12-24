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

## 7. Diagnose writing/reading with one correct record

Use this after the full-bank runs fail to demonstrate content-dependent answers.
No dataset regeneration or model change is needed. This is an **oracle diagnostic**:
the evaluator uses the annotated subject/relation to select one existing record.
It never supplies the target value, source text, or support episode to the reader.
Only direct current-fact questions and before/after/untouched probes are eligible;
group and inverse questions are deliberately excluded.

### 7.1 Evaluate the existing address-key checkpoint on validation

```bash
.venv/bin/python -u experiments/semantic-memory-search/run.py evaluate \
  --data runs/semantic-memory-search/stage-a/diagnostic-data \
  --checkpoint runs/semantic-memory-search/stage-a/diagnostic-train-address-key/best.pt \
  --output runs/semantic-memory-search/stage-a/oracle-diagnostic-validation \
  --device cuda --split validation --limit 4 --question-set direct \
  --questions-per-state 0 --max-new-tokens 64 \
  --conditions memory,null,shuffled,oracle,oracle_null,oracle_shuffled
```

This evaluates exactly the same direct questions with full-bank and single-record
reads. `oracle` preserves the writer's value. `oracle_null` zeroes it but keeps the
correct address. `oracle_shuffled` permutes values within each relation in the
**whole bank before selecting** the correct address; shuffling after selecting one
record would do nothing. Some donors may have an identical value; this control
is not guaranteed to change every answer. Paired alternative writes are scored
for every requested memory condition, including oracle controls.

`predictions.jsonl` includes `read_records`: one for oracle conditions, the full
record count for ordinary memory conditions. `summary.json` reports each condition
separately. A gain under oracle selection implicates addressing/interference among
records. Failure under oracle selection does not alone prove that the writer lost
the value: a full-bank-trained reader may fail with this changed input distribution.
For a single record, softmax assigns weight 1; whether the key includes content
therefore does not affect that read. This is not a test of learned retrieval.

### 7.2 Check free answers on training worlds

```bash
.venv/bin/python -u experiments/semantic-memory-search/run.py evaluate \
  --data runs/semantic-memory-search/stage-a/diagnostic-data \
  --checkpoint runs/semantic-memory-search/stage-a/diagnostic-train-address-key/best.pt \
  --output runs/semantic-memory-search/stage-a/oracle-diagnostic-train \
  --device cuda --split train --limit 4 --question-set direct \
  --questions-per-state 0 --max-new-tokens 64 \
  --conditions memory,null,shuffled,oracle,oracle_null,oracle_shuffled
```

These are in-sample diagnostics, not generalization results. They distinguish low
teacher-forced training CE from correct free-generation answers on familiar worlds.
The two commands above do not train or modify the checkpoint. Do not use test for
this diagnosis. To inspect the previous content-key model, change only the checkpoint
path to `diagnostic-train/best.pt` and use fresh output directories; its key mode is
restored automatically.

### 7.3 If necessary, train a separate oracle reader/writer experiment

```bash
.venv/bin/python -u experiments/semantic-memory-search/run.py train \
  --data runs/semantic-memory-search/stage-a/diagnostic-data \
  --output runs/semantic-memory-search/stage-a/oracle-train \
  --reader-key address --read-scope oracle \
  --device cuda --steps 300 --val-every 50 --val-worlds 8 \
  --generation-worlds 2 --questions-per-state 3 --max-new-tokens 64 \
  --lr 1e-4 --seed 42
```

This starts the interfaces **from scratch**, not from the failed checkpoint.
The shared frozen Qwen still encodes each full message. All facts are written to
their usual gold addresses; only the answering read is restricted to the correct
record. Answer loss still trains the writer and value-reading path. Address-based
selection is supplied, so this run does not train or validate a search mechanism.

Unlike the ordinary curriculum, `--read-scope oracle` uses direct QA throughout
and samples all four state checkpoints from the start. When the updated checkpoint
is selected, it also supervises the previous checkpoint; eligible prefixes include
the counterfactual write. Validation CE and generation use the same oracle read
scope, with `oracle`, `oracle_null`, and `oracle_shuffled` reported separately.
The read scope is recorded in checkpoint/run metadata. Three hundred steps is a
small diagnostic budget, not a promise of convergence or a matched comparison to
the earlier 1,000-step runs. GPU training is not automatically started by tests.

### 7.4 Evaluate the separately trained oracle checkpoint

```bash
.venv/bin/python -u experiments/semantic-memory-search/run.py evaluate \
  --data runs/semantic-memory-search/stage-a/diagnostic-data \
  --checkpoint runs/semantic-memory-search/stage-a/oracle-train/best.pt \
  --output runs/semantic-memory-search/stage-a/oracle-trained-validation \
  --device cuda --split validation --limit 4 --question-set direct \
  --questions-per-state 0 --max-new-tokens 64 \
  --conditions oracle,oracle_null,oracle_shuffled,no_source
```

Repeat with `--split train` and a fresh output directory to inspect in-sample
answers. Require correct direct values, updates, and an advantage over oracle
null/shuffled controls before claiming the value channel works. Even success
here does not establish full-bank retrieval, group reasoning, or inverse lookup.

## 8. Troubleshooting: HTTP 429 while switching to training

If the traceback reaches `model.train()`, `kernels_mode`, and a Hub URL such as
`kernels-community/rotary`, an optional kernel request has hit the Hub rate limit.
This is separate from loading the cached Qwen weights. Depending on the installed
Transformers version, switching model modes can trigger kernel loading.

The loader explicitly disables optional Hub kernels where that API is available.
`System.train()` switches only the writer and readers; the frozen Qwen stays in
evaluation mode. Gradients through the answer network to the memory interfaces
remain enabled. This fixes an unnecessary mode transition, not the previously
observed answer-quality problems.

Update the code before retrying. Keep the failed run for inspection and choose a
fresh `--output` directory. Training starts from scratch: this runner does not
resume optimizer state. For a 10,000-step run, use `--steps 10000`; the ordinary
full-memory curriculum then allocates 2,000 steps to each of its first two phases
and 6,000 to the mixed phase. This budget does not guarantee convergence.

## 9. Combined diagnostic: nonlinear values and supervised addressing (#31)

This fresh 1,000-step experiment combines two changes; it cannot attribute a gain
independently to either change. Use the existing diagnostic data, seed 42, frozen
Qwen3-1.7B, and address-only keys. Do not initialize from the old checkpoint.

`--reader-value concat_mlp` replaces the additive read payload with
`Linear(4096, 2048) -> GELU -> Linear(2048, 2048)` applied to concatenated,
normalized address and value vectors. Runtime memory still stores them separately.

`--address-loss-weight 0.1` adds supervised addressing for current-fact questions,
including update probes and eligible counterfactual questions. At the final prompt
position (before any answer token), each reader averages its eight heads' attention
probabilities and penalizes `-log(probability of the gold record)`. The loss is
averaged over readers and eligible questions. It uses subject/relation annotations,
not the answer value. Group/inverse questions receive answer loss only. Gold read
addresses never restrict the bank and are not passed during evaluation/generation.
Oracle read scope rejects this loss because selecting one record makes it trivial.

Training logs contain `answer_ce`, `address_ce`, `address_questions`, and
`total_loss = answer_ce + 0.1 * address_ce`. Validation CE and best-checkpoint
selection still use answer CE only, comparable to previous runs. This initial
coefficient is a diagnostic choice, not a tuned optimum. Existing checkpoints
without these options retain the additive payload and zero auxiliary weight.

```bash
.venv/bin/python -u experiments/semantic-memory-search/run.py train \
  --data runs/semantic-memory-search/stage-a/diagnostic-data \
  --output runs/semantic-memory-search/stage-a/train-concat-address-loss-1000 \
  --reader-key address --reader-value concat_mlp --address-loss-weight 0.1 \
  --read-scope full --device cuda --steps 1000 \
  --val-every 100 --val-worlds 8 --generation-worlds 2 \
  --questions-per-state 3 --max-new-tokens 512 --lr 1e-4 --seed 42
```

The ordinary curriculum remains 200 direct steps, 200 update steps, and 600 mixed
steps. The run is not gated on successful addressing. GPU training must be launched
on a CUDA-capable machine. Use a fresh output directory for each run.

```bash
.venv/bin/python -u experiments/semantic-memory-search/run.py evaluate \
  --data runs/semantic-memory-search/stage-a/diagnostic-data \
  --checkpoint runs/semantic-memory-search/stage-a/train-concat-address-loss-1000/best.pt \
  --output runs/semantic-memory-search/stage-a/train-concat-address-loss-1000-validation \
  --device cuda --split validation --limit 16 \
  --question-set all --questions-per-state 0 --max-new-tokens 512 \
  --conditions memory,null,shuffled
```

Assess direct answers, changed/untouched facts, counterfactual answers, and paired
memory versus shuffled predictions on validation, not just total exact match or
training auxiliary loss. A drop in address loss alone is not evidence that values
can be decoded. If retrieval improves without factual answer gains, the combined
change has not solved the memory task. This is exploratory, single-seed validation;
keep test untouched and make no general memory claim. To isolate causes later,
compare `sum`/`concat_mlp` crossed with auxiliary weights `0`/`0.1` at equal budgets.

## 10. Localizing the Stage-A read failure (2026-12-24)

Run from the repository root. These commands retain the current addressed
architecture. Existing run directories are never overwritten. Choose a new
`DIAG_ROOT` for a repeat. CUDA is required for the practical Qwen runs below.
The diagnostic code has CPU software tests; those tests do not establish model
quality. Reader layer indices are zero-based, and injection is after the block.

```bash
DATA=runs/semantic-memory-search/stage-a/diagnostic-data
CKPT=runs/semantic-memory-search/stage-a/train-concat-address-loss-1000/best.pt
DIAG_ROOT=runs/semantic-memory-search/stage-a/read-diagnosis-20261224
```

### Step 1. Text reference on the same direct questions

Evaluate all direct questions and update probes in the first 16 validation
worlds. Counterfactual questions now run for text/no-source controls as well as
memory controls. Earlier outputs that omitted those baseline rows remain intact.
The text reference receives the complete message history up to each checkpoint.
It tests comprehension of the task and updates with the source available.

```bash
.venv/bin/python -u experiments/semantic-memory-search/run.py evaluate \
  --data "$DATA" --checkpoint "$CKPT" --output "$DIAG_ROOT/text-validation" \
  --device cuda --split validation --limit 16 --question-set direct \
  --questions-per-state 0 --max-new-tokens 64 --max-length 4096 \
  --conditions full_context,no_source
```

Inspect `summary.json` and `predictions.jsonl`. Report each condition's numerator
and denominator, direct relation types, changed, untouched, and counterfactual
questions separately. If text fails, inspect the actual predictions before
attributing the problem to memory. This runner still constructs writer states
for baseline-only evaluation, so the baseline command includes unnecessary write
computation but does not expose those states to the text/no-source answer model.

### Step 2. Current checkpoint, full bank versus oracle on train and validation

This does not train anything. Oracle retains the correct existing record.
Oracle-shuffled permutes values within each relation BEFORE selecting that row,
so the original address remains while its content changes.

```bash
for SPLIT in train validation; do
  .venv/bin/python -u experiments/semantic-memory-search/run.py evaluate \
    --data "$DATA" --checkpoint "$CKPT" --output "$DIAG_ROOT/memory-$SPLIT" \
    --device cuda --split "$SPLIT" --limit 16 --question-set direct \
    --questions-per-state 0 --max-new-tokens 64 --max-length 4096 \
    --conditions memory,null,shuffled,oracle,oracle_null,oracle_shuffled
 done
```

Compare oracle with memory to assess the contribution of routing. Compare oracle
with oracle-null and oracle-shuffled to assess dependence on the value channel.
Oracle failure alone does not distinguish a poor writer from a poor reader.
Compare the same validation questions with step 1. Train scores are in-sample.

### Step 3. Fixed-example capacity diagnostic, free values versus writer

These runs start from scratch. Use the same first train world, initial state,
ten direct questions, seed, readers, learning rate, and budget in both arms.
There are no updates in this experiment. Each question receives its correct
record. The `free` arm directly optimizes one vector per address plus readers;
the writer is bypassed and frozen. The `writer` arm trains the usual writer plus
readers. Free values start from the same initial writer outputs as the writer arm.
Thus step-zero generation should match between these two arms at the same layers.

```bash
for VALUES in free writer; do
  .venv/bin/python -u experiments/semantic-memory-search/capacity.py \
    --data "$DATA" --output "$DIAG_ROOT/capacity-$VALUES-early" \
    --device cuda --values "$VALUES" --layers 0 1 2 3 --world 0 \
    --steps 100 --eval-every 50 --lr 1e-4 --seed 42 --max-new-tokens 64
 done
```

Read `evaluation-0.json`, `evaluation-50.json`, and `evaluation-100.json`.
Every evaluation includes oracle/null/shuffled generation, raw answers, and
teacher-forced diagnostics. `questions.json` records the fixed questions.
`last.pt` has a separate diagnostic format and is not accepted by `run.py evaluate`.

Success here means capacity to fit these examples only. Reader weights may
memorize the answers, so success without a null/shuffled gap does not demonstrate
reading. Free-value success with a control gap but writer failure points to the
additional source-to-value mapping difficulty. Failure after 100 steps is a
budget-limited result, not proof of architectural impossibility. Keep this table
separate from the 16-world evaluations. The free arm has different optimization
constraints and trainable parameter counts from the writer arm.

### Step 4. Per-reader and per-head measurements on the existing checkpoint

Start with two validation worlds to inspect logs. Use 16 in a fresh directory
if reporting aggregate measurements over the full validation subset.

```bash
.venv/bin/python -u experiments/semantic-memory-search/run.py evaluate \
  --data "$DATA" --checkpoint "$CKPT" --output "$DIAG_ROOT/attention-validation" \
  --device cuda --split validation --limit 2 --question-set direct \
  --questions-per-state 0 --max-new-tokens 64 --max-length 4096 \
  --conditions memory,null,shuffled,oracle --diagnostics
```

`diagnostics.jsonl` has one record per question and condition. Each reader reports
`gate`, `gold_mass[head][position]`, `top_record[head][position]`, entropy, and
`update_to_residual[position]` (L2 norm of the gated addition divided by the
pre-addition hidden-state norm). `chance_mass` is the uniform reference.
Positions predict the JSON answer tokens, excluding EOS. Position zero in these
arrays is the final prompt position, which predicts the first answer token.
Later positions have gold answer prefixes (teacher forcing); these measurements
must not be described as free-generation attention. Free-generation accuracy is
recorded separately in `predictions.jsonl`.

`answer_ce`, `address_ce`, and `weighted_address_ce` are recorded separately.
The address loss uses the checkpoint's configuration. Existing checkpoints retain
prompt-only supervision and mean head probability before the logarithm. The code
already computes each reader's logarithm separately and then averages losses.
Loss magnitudes do not establish relative gradient strength. A large gate or
correct attention does not establish that the transmitted content is useful.

### Step 5. Matched middle-layer comparison

Qwen3-1.7B has 28 blocks. Repeat step 3 with layers 12-15. Both arms are fresh
runs with the same seed and budget. Do not move pretrained reader weights to new
layers. The test changes injection location only relative to the matching early
arm; it does not change auxiliary supervision or checkpoint selection.

```bash
for VALUES in free writer; do
  .venv/bin/python -u experiments/semantic-memory-search/capacity.py \
    --data "$DATA" --output "$DIAG_ROOT/capacity-$VALUES-middle" \
    --device cuda --values "$VALUES" --layers 12 13 14 15 --world 0 \
    --steps 100 --eval-every 50 --lr 1e-4 --seed 42 --max-new-tokens 64
 done
```

Compare final-step generation and control gaps with the corresponding early-layer
run. This tests fitting the fixed examples. It does not establish generalization
or identify the best layers for memory. Proceed to larger training only after
interpreting these diagnostics. All runs keep the held-out test split untouched.

For concise output from evaluation files:

```bash
.venv/bin/python experiments/semantic-memory-search/diagnostic_report.py \
  "$DIAG_ROOT/text-validation" "$DIAG_ROOT/memory-validation"
```

The same command accepts capacity `evaluation-100.json` files and directories
containing `diagnostics.jsonl`.

Alternatively, the launcher supplies all arguments above. Run one step at a time:

```bash
bash experiments/semantic-memory-search/diagnostic_steps.sh 1
bash experiments/semantic-memory-search/diagnostic_steps.sh 2
bash experiments/semantic-memory-search/diagnostic_steps.sh 3
bash experiments/semantic-memory-search/diagnostic_steps.sh 4
bash experiments/semantic-memory-search/diagnostic_steps.sh 5
```

The launcher uses the data/checkpoint/output paths shown at the start of this
section and CUDA. Override `DATA`, `CKPT`, `DIAG_ROOT`, `DEVICE`, or `PYTHON` in
its environment when needed, for example `DIAG_ROOT=runs/diagnosis-repeat bash
experiments/semantic-memory-search/diagnostic_steps.sh 1`. Shell variables set
without `export` are not inherited by the launcher. Steps 3 and 5 each launch two
100-step training runs; the other steps only evaluate. No step runs automatically.
