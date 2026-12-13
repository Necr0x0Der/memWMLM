# SQuAD content and address memory

Run commands from the repository root using the existing `.venv`. GPU training
and evaluation are intended for the user's GPU machine.

## 1. Environment and CPU verification

```bash
.venv/bin/python -m pip install -e .
.venv/bin/python -c 'import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.is_bf16_supported())'
.venv/bin/python -m unittest discover -s experiments/squad-address-memory -p 'test_*.py' -v
```

The default backbone and runtime storage use bf16. Trainable memory modules run
in fp32. Check GPU bf16 support before using the default configuration.

## 2. Download SQuAD 1.1

```bash
mkdir -p runs/squad-address-memory/raw
curl --fail --location --retry 3 \
  https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json \
  --output runs/squad-address-memory/raw/train-v1.1.json
curl --fail --location --retry 3 \
  https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json \
  --output runs/squad-address-memory/raw/dev-v1.1.json
```

## 3. Prepare article-disjoint splits

```bash
.venv/bin/python experiments/squad-address-memory/prepare.py \
  --train runs/squad-address-memory/raw/train-v1.1.json \
  --dev runs/squad-address-memory/raw/dev-v1.1.json \
  --output runs/squad-address-memory/data-seed42 \
  --paragraphs-per-group 8 --seed 42
```

Ten percent of official training articles form validation. The remaining
training articles form train. Official dev is the local test split because the
official test labels are unavailable. Consecutive groups of up to eight paragraphs
from one article form a memory episode, including all their questions. A short
final group is retained. All questions for a paragraph stay in its article split.
Answer spans are validated against the original text. Preparation writes source
and split hashes and refuses an existing output directory.

At write time each paragraph is independently tokenized and split into blocks
of at most 128 tokens. Boundaries are independent of answers and questions.
Each block is encoded independently. The final block may be shorter. Answer-span
containment alone does not establish sufficient evidence, so retrieval labels
identify the source paragraph. All its blocks are positive candidates for the
retrieval loss. Oracle reading includes every block of that paragraph.

## 4. Train

```bash
.venv/bin/python experiments/squad-address-memory/run.py train \
  --config experiments/squad-address-memory/qwen3-1.7b.json \
  --data-dir runs/squad-address-memory/data-seed42 \
  --output runs/squad-address-memory/qwen17b-seed42 \
  --device cuda
```

The supplied configuration uses 10,000 optimizer steps, one uniformly sampled
training question per step. Each step writes its entire paragraph group before
encoding the question. The writer never receives the question. Every question
associated with a group is eligible for sampling across training steps.

The frozen Qwen supplies final-layer token states. Separate trainable attention
poolers generate eight content vectors of width 1024, two address keys of width
256, and one question query of width 256. Query pooling processes the plain
question tokens. Address keys and queries are normalized. Record scores use a
temperature-controlled LogSumExp over the two key similarities, for both training
and inference. The reader receives the top four records, ordered by source
position. Records store content and address vectors in bf16 (17 KiB per full
record). Each of four fp32 readers derives its own attention K/V from content.

The loss is answer-token cross-entropy plus source-paragraph retrieval loss,
with weight 1.0. Retrieval loss maximizes total probability assigned to records
of the supporting paragraph. Hard top-k selection uses detached indices.
Retrieval supervision trains the query/address poolers. Answer loss trains the
content pooler and readers. Qwen has frozen weights and source states are detached.

For the first 1,000 steps, answer training reads the gold paragraph. Afterwards,
50% of steps read the gold paragraph and 50% read the predicted top four blocks.
In the latter case the answer can be missing from the selected records. This is
a limitation of the initial curriculum to inspect through retrieval metrics.

Validation runs every 250 steps on a fixed seeded sample of 64 validation
questions. `best.pt` minimizes oracle answer CE plus retrieval loss. `last.pt`
saves the latest validation boundary, optimizer and RNG states. Logs record both
losses and paragraph hit rates. This checkpoint criterion does not directly
optimize generated-answer EM. Full validation evaluation below measures EM/F1.

## 5. Resume

```bash
.venv/bin/python experiments/squad-address-memory/run.py train \
  --resume runs/squad-address-memory/qwen17b-seed42/last.pt \
  --data-dir runs/squad-address-memory/data-seed42 \
  --output runs/squad-address-memory/qwen17b-seed42 \
  --device cuda
```

Resume restores the saved configuration and runs to its total step budget.
Use the original output directory and dataset. Interrupted steps after the last
saved checkpoint are recomputed, and logs can therefore contain repeated steps.

## 6. Evaluate validation

Start with two groups to check runtime and output, then evaluate the whole split
in a separate directory.

```bash
.venv/bin/python experiments/squad-address-memory/run.py evaluate \
  --checkpoint runs/squad-address-memory/qwen17b-seed42/best.pt \
  --data-dir runs/squad-address-memory/data-seed42 \
  --split validation --limit-groups 2 \
  --output runs/squad-address-memory/qwen17b-validation-smoke \
  --device cuda

.venv/bin/python experiments/squad-address-memory/run.py evaluate \
  --checkpoint runs/squad-address-memory/qwen17b-seed42/best.pt \
  --data-dir runs/squad-address-memory/data-seed42 \
  --split validation \
  --output runs/squad-address-memory/qwen17b-validation \
  --device cuda
```

Each question has up to eight generations, under these conditions:

| Condition | Reader input |
| --- | --- |
| `learned` | Content of top four records from learned retrieval |
| `oracle` | All records of the gold paragraph |
| `full_memory` | All records of the memory group |
| `null` | Memory injection disabled |
| `full_context` | Raw text of the entire group in Qwen context |
| `oracle_text` | Raw text of the gold paragraph in Qwen context |
| `bm25` | Content of top four records selected by BM25 |
| `shuffled` | First records of the next foreign group in seeded order |

BM25 has access to raw block text as a lexical reference baseline. Its raw text
storage is additional to the neural memory budget. Ties use source order.
Foreign memory can have fewer records, and answer marginals are unmatched. A
single-group evaluation omits the shuffled condition. Full-context comparisons
require the group and generation to fit the backbone's context window.

`report.json` contains normalized SQuAD EM, token F1, paragraph hit@1/hit@k,
checkpoint and source hashes. A hit means a selected block belongs to the source
paragraph. It does not guarantee that the answer/evidence span was selected.
`predictions.jsonl` includes gold references, chosen record indices, paragraph
owners, actual read size, stored bytes and the bf16 input-embedding byte reference.
Token F1 and EM take the best match over annotated reference answers.

## 7. Evaluate test

After selecting the model/configuration using validation:

```bash
.venv/bin/python experiments/squad-address-memory/run.py evaluate \
  --checkpoint runs/squad-address-memory/qwen17b-seed42/best.pt \
  --data-dir runs/squad-address-memory/data-seed42 \
  --split test \
  --output runs/squad-address-memory/qwen17b-test \
  --device cuda
```

Read exact question and group counts from the prepared manifest. Evaluation can
be long because every question has up to eight generations of up to 32 tokens.

## Scope and next measurements

This first implementation measures original SQuAD text, learned/oracle/lexical
selection and answer use. Fact-swap augmentation and evaluation, answer-disjoint
subsets, larger distractor collections, updates and graph indexing remain future
work. Consequently results alone cannot establish fidelity against conflicting
parametric knowledge or preservation of arbitrary unseen facts. Splitting by
article also leaves possible entity and answer overlap between splits.

Content/addresses are newly initialized. The earlier bAbI checkpoint has a
different writer representation. Actual storage compression includes short final
blocks and address keys. Index overhead and metadata are excluded from reported
tensor bytes. The compression reference is source input embeddings in bf16.

To use Qwen3-4B, copy `qwen3-1.7b.json`, change `model` to `Qwen/Qwen3-4B`,
and supply that file with `--config` and a fresh output directory. Hidden sizes
are inferred from the backbone. Training time and GPU requirements must be
measured on the target machine.
