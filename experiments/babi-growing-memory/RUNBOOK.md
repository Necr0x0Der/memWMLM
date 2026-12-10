# Run the bAbI growing-memory experiment

## Available steps

Data download, preparation, QA1 training, resume and evaluation are runnable.
The experiment protocol and planned controls are recorded in [README.md](README.md).

Run the commands below from the repository root on branch
`experiment/babi-growing-memory`, using the existing `.venv/bin/python`.
Data preparation uses the Python standard
library. Python 3.12+ supports the archive extraction filter used by the existing
downloader. Network access is needed for the initial download.

```bash
git branch --show-current
.venv/bin/python --version
```

## 1. Check episode preparation

```bash
.venv/bin/python -m unittest discover \
  -s experiments/babi-growing-memory -p 'test_prepare.py' -v
.venv/bin/python experiments/babi-growing-memory/prepare.py --help
```

Expected result is four passing tests. They check question boundaries, mapping
of supporting facts to memory records, splitting whole episodes, output hashes
and protection against overwriting prepared datasets.

## 2. Obtain original bAbI data

```bash
.venv/bin/python scripts/download_babi.py --output-dir artifacts/babi
```

Use the English 10k directory
`artifacts/babi/tasks_1-20_v1-2/en-10k`. If the archive is already extracted
elsewhere, supply its `en-10k` path in the preparation command. The downloader
reuses an existing extracted dataset directory. Preparation checks for the
requested task files.

## 3. Prepare the first QA1 experiment

```bash
.venv/bin/python experiments/babi-growing-memory/prepare.py \
  --data-dir artifacts/babi/tasks_1-20_v1-2/en-10k \
  --output-dir runs/babi-growing-memory/data-qa1-seed42 \
  --tasks 1 \
  --val-fraction 0.1 \
  --seed 42
```

The output directory contains `train.jsonl`, `validation.jsonl`, `test.jsonl`
and `manifest.json`. Training episodes are split into train and validation.
All questions from one episode remain together. Official test episodes retain
their split. The printed counts are episodes, questions and sentences for each
output. Counts of questions can differ from a 90/10 ratio because splitting
operates on whole episodes.

The command requires a new output directory. To reuse an existing preparation,
verify it with the next step. For changed settings, choose another directory.

## 4. Verify prepared artifacts and inspect one training episode

```bash
.venv/bin/python - <<'PY'
import hashlib
import json
from pathlib import Path

root = Path("runs/babi-growing-memory/data-qa1-seed42")
manifest = json.loads((root / "manifest.json").read_text())
for split, expected in manifest["outputs"].items():
    path = root / f"{split}.jsonl"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected["sha256"], split
    counts = {"episodes": 0, "questions": 0, "sentences": 0}
    with path.open() as stream:
        for line in stream:
            episode = json.loads(line)
            counts["episodes"] += 1
            visible = 0
            for event in episode["events"]:
                if event["type"] == "write":
                    assert event["record_index"] == visible
                    visible += 1
                    counts["sentences"] += 1
                else:
                    assert event["type"] == "question"
                    assert event["visible_record_count"] == visible
                    assert all(0 <= i < visible for i in event["supporting_record_indices"])
                    counts["questions"] += 1
    assert all(count == expected[name] for name, count in counts.items()), split
    print(split, counts, "verified")
with (root / "train.jsonl").open() as stream:
    print(json.dumps(json.loads(next(stream)), indent=2))
PY
```

Each episode is a chronological list of `write` and `question` events.
`visible_record_count` specifies how much of the story exists at each question.
The model runner must process this order. Feeding the entire episode to the
writer before answering its first question would expose future events.

The answer and support fields provide supervision and evaluation targets.
Only write-event text enters the source encoder. The question enters a fresh
application pass after writing, with memory as the source-information channel.

## 5. Prepare additional tasks

```bash
.venv/bin/python experiments/babi-growing-memory/prepare.py \
  --data-dir artifacts/babi/tasks_1-20_v1-2/en-10k \
  --output-dir runs/babi-growing-memory/data-five-tasks-seed42 \
  --tasks 1 2 3 11 14 \
  --val-fraction 0.1 \
  --seed 42
```

To inspect this preparation, change `root` in step 4 to the new output path.
Each episode carries a `task` field for per-task training and reporting.
Keep the dataset manifest with every model run.

## 6. Set up the GPU environment

Use the existing `.venv` in the repository root. Invoke its interpreter
explicitly for installation, tests, training and evaluation.

```bash
.venv/bin/python -c 'import sys; print(sys.executable)'
.venv/bin/python -m pip install -e .
.venv/bin/python -c 'import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.is_bf16_supported())'
.venv/bin/python -m unittest discover -s experiments/babi-growing-memory -p 'test_*.py' -v
```

If this existing environment lacks pip, install it into the same environment,
then repeat the project installation command.

```bash
.venv/bin/python -m ensurepip --upgrade
```

Confirm CUDA availability before running training. If it is false, inspect
`nvidia-smi` and the installed PyTorch build for driver compatibility.

The model tests construct tiny random Qwen instances locally and run on CPU.
The default pilot uses bf16 for Qwen. If bf16 is unsupported, copy `qa1.json`
and select `float32`, allowing for its higher GPU memory use. Trainable modules
use fp32 in both cases. The first model load downloads Qwen3-1.7B and its tokenizer.
For an offline machine, set `model` to the local pretrained model directory.

## 7. Train the QA1 pilot

```bash
.venv/bin/python experiments/babi-growing-memory/run.py train \
  --config experiments/babi-growing-memory/qa1.json \
  --data-dir runs/babi-growing-memory/data-qa1-seed42 \
  --output runs/babi-growing-memory/qa1-seed42 \
  --device cuda
```

Defaults are 2000 optimizer steps, one episode per step, AdamW learning rate
1e-4, gradient clipping at 1.0, record width 1024, eight attention heads and
reader injection after blocks 0–3. One episode includes all its questions.
The source window is 512 tokens. Validation runs every 100 steps over a fixed
seeded subset of up to 32 validation episodes. Model weights stay frozen.

The output directory must be new. It receives `run.json`, `train.jsonl`,
`last.pt` and `best.pt`. Checkpoints first appear at validation. `best.pt` is
selected by validation CE. Hub revision, code hashes and dataset hashes are
recorded. Preserve these files when moving the run between machines.

GPU memory use depends on the number of questions and story length. All question
losses for an episode share the writer graph. A long episode may use more memory
than a single question training example. GPU peak memory has not been measured.

For a short installation check, copy the JSON config and set `steps` to 2,
`validation_every` to 1 and `validation_episodes` to 1. Give that run its own
output directory. Use the original config and a new directory for the pilot.

## 8. Resume an interrupted run

```bash
.venv/bin/python experiments/babi-growing-memory/run.py train \
  --resume runs/babi-growing-memory/qa1-seed42/last.pt \
  --data-dir runs/babi-growing-memory/data-qa1-seed42 \
  --output runs/babi-growing-memory/qa1-seed42 \
  --device cuda
```

Resume restores the checkpoint config, optimizer, RNG states and step. Use the
same run directory and dataset manifest. It continues toward the original step
limit. Steps after the last checkpoint are replayed; their earlier log lines may
remain in `train.jsonl`, so use the latest occurrence of a step when plotting.

## 9. Evaluate on validation, then test

To diagnose fit on the training data, evaluate 32 training episodes. This uses
the same generation and control conditions as validation/test evaluation.
`--limit` counts complete histories; each can contain several questions. Use
`--limit 0` to evaluate the entire training split. Report these scores as training
accuracy. The evaluation pass keeps model weights fixed.

```bash
.venv/bin/python experiments/babi-growing-memory/run.py evaluate \
  --checkpoint runs/babi-growing-memory/qa1-seed42/best.pt \
  --data-dir runs/babi-growing-memory/data-qa1-seed42 \
  --split train --limit 32 \
  --output runs/babi-growing-memory/qa1-seed42-train32 \
  --device cuda
```

Evaluate a validation subset with the following command.

```bash
.venv/bin/python experiments/babi-growing-memory/run.py evaluate \
  --checkpoint runs/babi-growing-memory/qa1-seed42/best.pt \
  --data-dir runs/babi-growing-memory/data-qa1-seed42 \
  --split validation --limit 20 \
  --output runs/babi-growing-memory/qa1-seed42-validation20 \
  --device cuda
```

After selecting the model/configuration on validation, run the full official test
split. The default limit of 0 evaluates every episode.

```bash
.venv/bin/python experiments/babi-growing-memory/run.py evaluate \
  --checkpoint runs/babi-growing-memory/qa1-seed42/best.pt \
  --data-dir runs/babi-growing-memory/data-qa1-seed42 \
  --split test \
  --output runs/babi-growing-memory/qa1-seed42-test \
  --device cuda
```

Each command produces `predictions.jsonl` and `report.json`. Conditions include
original memory, null memory, shuffled memory, counterfactual memory, original
full context and counterfactual full context. All answers are greedily generated
with a limit of 16 new tokens. EM lowercases, strips whitespace and trailing
sentence punctuation. Counterfactual EM measures following the permuted answer.
Predictions also retain the original answer for diagnosing prior-answer errors.

The counterfactual permutes all six QA1 location names bijectively. Shuffling
selects another episode with the same number of visible records; skipped cases
are reported when no donor exists. Full-context comparisons use the frozen
backbone with the source prefix visible at that question. Memory conditions
start each answer with only its question prompt and the stored vectors.

## 10. Run with Qwen3-4B

Create a separate configuration using the same prepared QA1 data. Run from the
repository root. The command creates `qa1-4b.json`; if that file already exists,
inspect and use it or choose a new config filename.

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path

folder = Path("experiments/babi-growing-memory")
config = json.loads((folder / "qa1.json").read_text())
config["model"] = "Qwen/Qwen3-4B"
with (folder / "qa1-4b.json").open("x") as stream:
    json.dump(config, stream, indent=2)
    stream.write("\n")
PY
```

Train a fresh memory interface for the 4B backbone. The different hidden size
requires its own writer and reader parameters. GPU memory demand is higher than
for 1.7B. The initial comparison uses the same training settings and seed.

```bash
.venv/bin/python experiments/babi-growing-memory/run.py train \
  --config experiments/babi-growing-memory/qa1-4b.json \
  --data-dir runs/babi-growing-memory/data-qa1-seed42 \
  --output runs/babi-growing-memory/qa1-4b-seed42 \
  --device cuda
```

Resume this run using its own checkpoint and original output directory.

```bash
.venv/bin/python experiments/babi-growing-memory/run.py train \
  --resume runs/babi-growing-memory/qa1-4b-seed42/last.pt \
  --data-dir runs/babi-growing-memory/data-qa1-seed42 \
  --output runs/babi-growing-memory/qa1-4b-seed42 \
  --device cuda
```

Evaluation loads the model name, revision and architecture from the checkpoint.
First check validation, then evaluate the selected configuration on test.

```bash
.venv/bin/python experiments/babi-growing-memory/run.py evaluate \
  --checkpoint runs/babi-growing-memory/qa1-4b-seed42/best.pt \
  --data-dir runs/babi-growing-memory/data-qa1-seed42 \
  --split validation --limit 20 \
  --output runs/babi-growing-memory/qa1-4b-seed42-validation20 \
  --device cuda

.venv/bin/python experiments/babi-growing-memory/run.py evaluate \
  --checkpoint runs/babi-growing-memory/qa1-4b-seed42/best.pt \
  --data-dir runs/babi-growing-memory/data-qa1-seed42 \
  --split test \
  --output runs/babi-growing-memory/qa1-4b-seed42-test \
  --device cuda
```

## 11. Compare one and four vectors on 32 training histories

Use the existing QA1 data directory. Both supplied configs select the same
32 episodes from the training split, using seed 42. Each run trains for 2000
steps on that fixed subset. The model remains Qwen3-1.7B, with width 1024 and
one episode per optimizer step. Training histories are sampled repeatedly.

```bash
.venv/bin/python experiments/babi-growing-memory/run.py train \
  --config experiments/babi-growing-memory/qa1-overfit32-v1.json \
  --data-dir runs/babi-growing-memory/data-qa1-seed42 \
  --output runs/babi-growing-memory/qa1-overfit32-v1-seed42 \
  --device cuda

.venv/bin/python experiments/babi-growing-memory/run.py train \
  --config experiments/babi-growing-memory/qa1-overfit32-v4.json \
  --data-dir runs/babi-growing-memory/data-qa1-seed42 \
  --output runs/babi-growing-memory/qa1-overfit32-v4-seed42 \
  --device cuda
```

The new config fields are `train_episodes: 32` and `vectors_per_sentence: 1`
or `4`. Four queries produce four key/value pairs per sentence. Ten sentences
therefore yield 40 pairs. The reader can attend to each pair individually.
Missing fields in earlier configs/checkpoints mean the full train split and
one pair per sentence. A new vector count requires a fresh training run.

The first query and shared parameter initialization are matched across the
two runs. The extra three queries add 3072 trainable parameters. Runtime memory
for each sentence is 8 KiB for one pair or 32 KiB for four pairs. Source encoding
is identical. The increased reader/writer attention cost must be timed on the
GPU machine. Restricting the training set to 32 histories leaves the optimizer
step count at 2000, so training time is not reduced in proportion to dataset size.

Evaluate the final checkpoint on all 32 histories used for training. The
checkpoint saves their IDs, and `--split train` automatically selects them.
Here `last.pt` measures fit after the full training budget; `best.pt` is still
selected by held-out validation CE.

```bash
for vectors in 1 4; do
  .venv/bin/python experiments/babi-growing-memory/run.py evaluate \
    --checkpoint "runs/babi-growing-memory/qa1-overfit32-v${vectors}-seed42/last.pt" \
    --data-dir runs/babi-growing-memory/data-qa1-seed42 \
    --split train --limit 0 \
    --output "runs/babi-growing-memory/qa1-overfit32-v${vectors}-seed42-train" \
    --device cuda
done
```

This covers 160 questions per model in the original QA1 data and runs all six
conditions. Compare `original_memory` and `counterfactual_memory` in each
`report.json`, along with the null/shuffled and full-context references.
High accuracy on these fitted histories needs counterfactual and held-out
checks before drawing conclusions about storing unseen content.

Use the same final checkpoints for a held-out validation comparison.

```bash
for vectors in 1 4; do
  .venv/bin/python experiments/babi-growing-memory/run.py evaluate \
    --checkpoint "runs/babi-growing-memory/qa1-overfit32-v${vectors}-seed42/last.pt" \
    --data-dir runs/babi-growing-memory/data-qa1-seed42 \
    --split validation --limit 32 \
    --output "runs/babi-growing-memory/qa1-overfit32-v${vectors}-seed42-validation" \
    --device cuda
done
```

Each new output directory must be unused. If interrupted during training,
resume with the relevant `last.pt` and the original training output directory
as in step 8. The saved config restores both vector count and training subset.

## 12. Four vectors on the full training split: 10,000 steps

Run from the repository root with the existing virtual environment and prepared
QA1 data. This starts fresh sidecar weights with Qwen3-1.7B, four vectors per
sentence, width 1024, seed 42, and all 1800 training histories in the original
prepared split (`train_episodes: 0` means all). It does not resume the 32-history
checkpoint. One randomly sampled history is processed per optimizer step.

```bash
.venv/bin/python experiments/babi-growing-memory/run.py train \
  --config experiments/babi-growing-memory/qa1-full-v4-10k.json \
  --data-dir runs/babi-growing-memory/data-qa1-seed42 \
  --output runs/babi-growing-memory/qa1-full-v4-10k-seed42 \
  --device cuda
```

Validation CE is measured every 100 steps on the fixed 32 validation histories.
`best.pt` selects the lowest validation CE; `last.pt` saves the latest step.
After training, evaluate generated answers on the entire validation split,
including original, counterfactual, null, shuffled and full-context conditions:

```bash
.venv/bin/python experiments/babi-growing-memory/run.py evaluate \
  --checkpoint runs/babi-growing-memory/qa1-full-v4-10k-seed42/best.pt \
  --data-dir runs/babi-growing-memory/data-qa1-seed42 \
  --split validation --limit 0 \
  --output runs/babi-growing-memory/qa1-full-v4-10k-seed42-validation \
  --device cuda
```

If training is interrupted, resume in the same output directory:

```bash
.venv/bin/python experiments/babi-growing-memory/run.py train \
  --config experiments/babi-growing-memory/qa1-full-v4-10k.json \
  --resume runs/babi-growing-memory/qa1-full-v4-10k-seed42/last.pt \
  --data-dir runs/babi-growing-memory/data-qa1-seed42 \
  --output runs/babi-growing-memory/qa1-full-v4-10k-seed42 \
  --device cuda
```

The budget is 10,000 total steps, including steps completed before resuming.
This changes both data diversity and training duration relative to overfit32;
it is not an isolated comparison of training duration or vector count.

## Further implementation queue

| Stage | Required entry point and verification |
| --- | --- |
| Oracle reading | Add an optional supporting-record diagnostic to the dense-reader pilot. |
| Content fidelity | Extend the QA1 global location permutation to single-fact interventions and unaffected-answer checks. |
| Learned retrieval | Train question queries and keys with multiple positive supporting records. Evaluate top-8 recall and free-generation answer EM. |
| Updates | Produce explicit write-action supervision, then train address selection, action and gated content update with retained versions. |
| Growth | Keep target questions fixed while increasing distractor records to 10, 100, 1000 and 10000. Report retrieval and answer metrics with memory size and latency. |

Planned model seeds are 42, 43 and 44. Set the model seed in a copy of `qa1.json`
and use a distinct run directory for each. Keep the prepared dataset fixed.
Training on tasks beyond QA1 needs task-appropriate prompts and controls.

## Verification status

CPU verification uses small fixtures and tiny random Qwen weights. Full-scale
training and model-quality evaluation run on the user's GPU machine. GPU results are stored in the corresponding run directories; CPU tests verify
implementation behavior, not model quality.

## 13. Oracle supporting-record diagnostic

Reuse a trained checkpoint; no training is needed. Write each story normally,
then compare full memory against only the gold supporting sentence's existing
key/value pairs. Original order encodings are preserved; source text is never
added to the answer prompt. `--oracle-support` runs two conditions instead of
the usual six. For the full test split this means 2,000 answer generations.

```bash
.venv/bin/python experiments/babi-growing-memory/run.py evaluate \
  --checkpoint runs/babi-growing-memory/qa1-full-v4-10k-seed42/best.pt \
  --data-dir runs/babi-growing-memory/data-qa1-seed42 \
  --split test --limit 0 --oracle-support \
  --output runs/babi-growing-memory/qa1-full-v4-10k-seed42-test-oracle \
  --device cuda
```

Compare `original_memory` and `oracle_support_memory` in `report.json`.
`records` remains the number of sentences in the visible story; `read_records`,
`memory_vectors`, and `memory_bytes` describe the actual memory read in this
mode. The original prediction should match the ordinary evaluation for the
same checkpoint, split and decoding settings. A large gain implicates selection
or interference among records. A low oracle score motivates investigation of
the writer/reader channel, but is not proof of lost information: oracle filtering
changes the reader's input distribution. Gold supports are privileged labels;
this is a diagnostic, not deployable accuracy or evidence of learned retrieval.

## 14. Train a sentence selector on frozen memory

The selector learns from the full training split using gold supporting-record
indices. Qwen, writer and readers are frozen. Each sentence is represented by
its concatenated stored keys and values. The question uses the last hidden
state of its question-only prompt. Trainable key/query projections and a scorer
combine content with log-transformed record age. This scorer evaluates every
sentence and is not yet a graph-compatible nearest-neighbor index.

Training encodes train and validation once into RAM, then runs 20 epochs of
supervised selection cross-entropy, one question per optimizer step. For the
standard split this is 9,000 steps per epoch. Best checkpoint selection uses
full-validation top-1 retrieval accuracy. This pilot does not resume interrupted
training. Use a fresh output directory for each run.

```bash
.venv/bin/python experiments/babi-growing-memory/retrieve.py train \
  --checkpoint runs/babi-growing-memory/qa1-full-v4-10k-seed42/best.pt \
  --data-dir runs/babi-growing-memory/data-qa1-seed42 \
  --output runs/babi-growing-memory/qa1-selector-seed42 \
  --epochs 20 --device cuda

.venv/bin/python experiments/babi-growing-memory/retrieve.py evaluate \
  --checkpoint runs/babi-growing-memory/qa1-full-v4-10k-seed42/best.pt \
  --selector runs/babi-growing-memory/qa1-selector-seed42/best.pt \
  --data-dir runs/babi-growing-memory/data-qa1-seed42 \
  --split validation \
  --output runs/babi-growing-memory/qa1-selector-seed42-validation \
  --device cuda
```

Evaluation chooses a sentence without support labels, passes its original pairs
to the reader, and reports retrieval top-1 and answer exact match. Support
labels are used only for scoring during evaluation. To evaluate the official
test after validation, change `--split` to `test` and use a new output directory.
Compare against full-memory and oracle results for the same split/checkpoint.
