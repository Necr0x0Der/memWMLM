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

## 1. Download and prepare the dataset

**Purpose:** obtain passages with multiple questions and separate training data
from questions used only for evaluation. This step does not train a model.

`fetch_data.py` downloads QuAIL. `prepare.py` removes unanswerable questions,
merges duplicate passages, creates the splits and holds out some questions on
training passages. `pytest` checks the software on a tiny model; passing these
tests does not mean Qwen has learned to use memory.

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

## 2. Check Qwen answers with the original text

**Purpose:** find out how well frozen Qwen answers these questions when it gets
the correct passage directly in its prompt. No compression, memory reading or
retrieval is involved. Nothing is trained in this step.

The old name, "text ceiling", meant this reference score. It is not a guaranteed
mathematical upper bound on what a trained system can achieve.

The command evaluates the same questions in two conditions:

| Report condition | What Qwen receives | Why we measure it |
|---|---|---|
| `oracle_text` | Question, answer options and the correct original passage | Can Qwen solve the task when the needed text is available? |
| `no_source` | Question and answer options only | How much can it answer without the passage? |

If correct text helps substantially, memory has useful information to preserve.
If Qwen answers poorly even with correct text, inspect the prompt, examples and
answer format before attributing failures to the memory architecture.

Start with 32 questions as a smoke check, not a reportable result:

```bash
.venv/bin/python experiments/indexed-passage-memory/bank.py baseline \
  --split validation \
  --limit-questions 32 \
  --output runs/indexed-passage-memory/text-smoke
```

Inspect `report.json` and `predictions.jsonl`, including answer-format violations.
For the complete 896-question validation use `--limit-questions 0` and a new
output directory. Both correct-text and no-source conditions use the same
frozen Qwen and questions. A low correct-text score is a reason to diagnose before a
long training run.

## 3. Check that training runs, then train with automatic progress checks

**Purpose:** first verify that the training command works, then see whether
search and reading improve on questions excluded from training.

A "smoke" run is only two training steps: it checks execution, checkpoint saving
and report generation. Its answer accuracy is not a useful learning result.
The main run trains the content writer, key/query poolers and readers; Qwen
stays frozen. It has a total budget of 10,000 steps and reviews progress every
1,000 steps. It continues automatically while there is progress; no manual
restart is needed at each review.

Create a separate two-step config without changing the main one:

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
p = Path('experiments/indexed-passage-memory/qwen3-1.7b.json')
cfg = json.loads(p.read_text())
cfg.update(steps=2, validation_every=1, validation_questions=2, progress_questions=2)
out = Path('runs/indexed-passage-memory/smoke-config.json')
with out.open('x') as stream:
    json.dump(cfg, stream, indent=2)
PY
.venv/bin/python experiments/indexed-passage-memory/run.py \
  --config runs/indexed-passage-memory/smoke-config.json \
  --output runs/indexed-passage-memory/train-smoke
```

The total budget is 10,000 steps, with four questions per step and cheap
validation every 100 steps. **Reviews do not pause training.** Every 1,000 steps
it saves an immutable `step-001000.pt` (then `step-002000.pt`, etc.), runs the
progress review, and automatically continues or stops using the rule below.
The final budget step is also reviewed, including a two-step smoke run.
Review the correct-text results and the two-step execution check first.

```bash
.venv/bin/python experiments/indexed-passage-memory/run.py \
  --output runs/indexed-passage-memory/train-learned-128
```

Inspect `train.jsonl`: answer loss, retrieval loss, gradient norm, oracle fraction,
number of questions sharing the write, source hit@1/@k, and oracle answer CE.
`best.pt` and `last.pt` include config, source hashes and dataset identity.
At each review inspect `progress-001000.json` (then `progress-002000.json`, etc.)
and the corresponding `-predictions.jsonl`. The review uses the **same 128
validation questions** each time (or all questions when fewer are available):

- exact retrieval over all validation passages, with source hit@1/@k and loss;
- oracle answer CE;
- generated-answer correct/total/invalid counts for retrieved, oracle, null,
  foreign memory, and original source text;
- changes since the previous review, when one exists.

This is a fixed monitoring sample, not the full validation/test score. No review
question contributes training gradients. Foreign controls are deterministic and
matched to the number of retrieved blocks; oracle can have a different size.
The first review compares memory conditions and the earlier cheap validation
logs; later reviews also compare the same metrics to the previous boundary.
This review uses exact search to separate semantic retrieval from HNSW errors.
The separate bank evaluation below still measures HNSW and full-split QA.

**Automatic stopping rule:** the first review establishes a reference. Stop
after three consecutive subsequent reviews with no meaningful improvement in
any of these held-out metrics:

- retrieval loss or oracle answer CE: decrease of at least 1% relative;
- source hit@1/@k, oracle/retrieved answer accuracy, or retrieved accuracy minus
  null/foreign accuracy: increase of at least 0.01 (one percentage point).

Compare against each metric's best meaningful reference, not merely the previous
review. Any qualifying improvement resets the counter to zero. Smaller changes
can accumulate against the reference. On 128 questions, one extra correct answer
is less than one percentage point and does not by itself reset patience.
With completely flat metrics, reviews at 1,000/2,000/3,000/4,000 stop at 4,000.
One unchanged review never stops the run. The parameters are
`early_stopping_patience`, `early_stopping_loss_relative_delta` and
`early_stopping_score_delta` in the config. This rule controls the budget; it
does not certify that the model cannot improve later or that memory works.

Read `training-status.json` for `continuing`, `early_stopped` or `completed`,
the best metric values and the counter. `completed` means the step budget ended,
not that the memory experiment succeeded. The existing `best.pt` selection by
validation loss is unchanged; all review checkpoints are retained.

Use the following command only after an interruption or to continue a run
paused by the older code. It restores training and proceeds automatically:

```bash
.venv/bin/python experiments/indexed-passage-memory/run.py \
  --output runs/indexed-passage-memory/train-learned-128 \
  --resume runs/indexed-passage-memory/train-learned-128/last.pt
```

Resume restores the saved config and RNG states; it does not extend the total
10,000-step budget. A review does not modify weights or the training random
sequence. If a review itself fails, resume retries it before another training
step, then applies the stopping rule and continues if appropriate. Patience is
rebuilt from saved reports, so resuming an early-stopped run does not bypass the
stop. Old checkpoints receive the current default review/stopping settings when
those fields are missing; they no longer pause at each review. A change of scoring
version or question sample resets metric comparisons, not model weights.
The only search representation is a separately learned key (`key_width: 128`).
The content writer still produces eight vectors of width 1024 for reading.
There is no mean-content search or key-mode switch. Checkpoint format v3 rejects
older checkpoints; start a fresh run and rebuild its bank.

## 4. Create a saved memory bank and its search indexes

**Purpose:** turn passages into reusable memory records using one saved model
checkpoint. This is inference, not another training stage. "Freeze" means that
the writer and other learned parameters do not change while building this bank.

Each block produces eight content vectors and one search key. `bank.pt` stores
the records and evaluation metadata. The two FAISS files organize the same
keys: exact search checks all keys; HNSW uses an approximate graph search.
Creating these files does not establish that the model answers correctly; the
next section measures that.

The commands below choose `best.pt`. It was selected by a validation loss proxy,
not by proven memory use. For a particular review boundary, choose its saved
`step-001000.pt` (or later checkpoint) instead, in both build and evaluate, and
use a new bank/report directory. Every checkpoint needs its own matching bank.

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

## 5. Compare answer quality with different memory conditions

**Purpose:** find out whether errors come from searching for the passage,
reading its compressed contents, or the approximate index. This step generates
answers without updating any model parameters.

| Condition | Memory or text available to the model |
|---|---|
| `hnsw` | Content vectors from blocks selected by HNSW |
| `exact` | Content vectors from blocks selected by exact key search |
| `oracle` | All memory blocks of the correct passage; no search needed |
| `null` | No memory and no passage text |
| `shuffled` | Foreign memory blocks, matched to the number retrieved |
| `oracle_text` | The correct original passage as text, without memory |

"Oracle" here means we supply the correct source, **not the answer**. The
`shuffled` control uses other passages, not just reordered copies of the same
records. It is named `foreign` in the automatic 1,000-step progress reports.
The progress report's `retrieved` condition uses exact search.

Read the results as comparisons, not as automatic diagnoses:

- Good correct-text answers but poor oracle-memory answers suggest a content
  compression/reading problem, even before search is considered.
- Good oracle-memory answers but poor exact-search answers suggest a retrieval
  problem.
- Good exact-search answers but worse HNSW answers suggest index approximation
  is losing useful records.
- Similar performance with actual, absent and foreign memory does not demonstrate
  that the model uses the stored content.

Oracle includes all blocks of the source passage, so its memory length may
also differ from retrieved memory; this is one limit of the comparison.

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

## 6. Test new questions on familiar passages, then new passages

**Purpose:** distinguish answering unseen questions about familiar content from
using entirely new content. These are two different evaluations.

The first command below builds memory for the 503 training passages, but selects
only the 1,546 held-out questions. These questions never contributed training
loss. The second command asks those questions using that bank. It checks whether
the learned memory supports questions beyond the ones used to train it.

After selecting settings on validation, evaluate the separate test passages.
Those passages and their questions were not used for training or validation
selection. This is the final check of transfer to new content, not a source of
feedback for repeatedly choosing settings.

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

## How to read the reports

| Field or term | Meaning |
|---|---|
| `correct` / `count` | Correct leading answer letters out of all evaluated questions; explanations after the letter are allowed for this score |
| `strict_correct` | Correct responses containing only the target letter, without explanations |
| `invalid` | Format violations: response is not exactly one of A, B, C or D; it may still select the correct option |
| `unparsed` | Responses from which no leading option could be extracted; these count as incorrect |
| Answer CE / answer loss | Error on the correct answer tokens; lower is better, but this is not the number of wrong answers |
| Retrieval loss | Error used to teach keys and queries to retrieve the source passage; lower is better |
| Source hit@1 | Fraction of questions whose nearest block belongs to the correct passage |
| Source hit@k | Fraction whose selected blocks include at least one from the correct passage; k is four by default |
| HNSW overlap with exact top-k | How closely HNSW reproduces exact key search; this alone says nothing about whether those keys identify the correct passage |
| `retrieved_minus_null` / `retrieved_minus_foreign` | Answer accuracy with retrieved memory minus the corresponding control accuracy |
| `change_since_previous` | Current progress metrics minus those at the previous review; negative loss changes and positive accuracy/hit changes are improvements |
| Checkpoint | Saved trainable weights and training state, used to evaluate or resume without starting over |

Training loss is measured on examples used to update the model. Validation loss
and answers are measured on held-out examples with no updates. Both loss and
answer accuracy matter: loss can improve before a generated answer changes,
while lower training loss alone can reflect memorization. A small unchanged
accuracy count is not enough to prove a plateau.

Every 1,000 steps, inspect the fixed-sample report and the preceding validation
loss trend if desired; the run does not wait for manual approval. The automatic
rule above decides whether to continue and records its reason. Use full
validation to check uncertain findings and keep the test set for final evaluation.

### Answer scoring and training are separate

`scoring_version: leading-option-v1` extracts A-D only from the beginning of the
trimmed response, case-insensitively. The letter must be followed by the end of
the response, whitespace, a period or a closing parenthesis. For example,
`A. one hour`, `A)` and `A` all select A. `Apple`, `AB` and `The answer is A` do
not match; the scorer does not search arbitrary explanation text for letters.
The first leading option is treated as the selection, even if an explanation
follows. `correct` measures this selection; `invalid` separately counts violations
of the requested letter-only format. They can both increase on the same response.

This changes evaluation only. The training target remains the correct letter
followed by EOS; answer cross-entropy, retrieval loss, gradients and loss-based
checkpoint selection are unchanged. The model still learns to output only the
letter. The reported accuracy, memory-control differences and decisions about
continuing training can change because they now measure the selected option.

Old reports use strict scoring and must not be compared directly to new accuracy
counts. Preserve them and rescore saved predictions into a separate directory.
Progress reports omit accuracy deltas when the previous report has a different
scoring version, while still comparing unchanged loss/retrieval metrics.
