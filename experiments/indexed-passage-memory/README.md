# Indexed passage memory

A separate experiment adapted from `experiments/squad-address-memory/model.py`
and `run.py` on `experiment/babi-growing-memory`, commit
`3ef7a6074b2dd9a25e2da24c39b939e5a6310077`. The original experiments and results
are preserved. This directory uses QuAIL, not SQuAD, and does not load a #24 or
#26 checkpoint. No update/overwrite mechanism is implemented.

## Question

Can multiple questions about one passage teach a reusable search representation
and readable internal memory? Once those representations are frozen, can HNSW
replace exhaustive search without substantially losing answer quality?

This is an extension of earlier work, not a new compression architecture:

- #6 used routing into delta-rule matrices, mixing passages inside slots. Here
  each source block retains its own record; there is no delta-rule update.
- #22/#24 tested compressed passage content and internal reading; #24 showed
  counterfactual content transfer in its setting. It did not establish this
  multi-record index. Those checkpoints are not interchangeable with this code.
- #26 supplied the eight-vector block writer and readers. Its SQuAD address
  pilot already had learned search representations and top-k selection. The
  changes here are QuAIL multi-question training, held-out questions, a frozen
  corpus bank, HNSW versus exact search, and explicit retrieval/reading controls.
  The failed numeric-content diagnostic is not evidence this version will work.

## Architecture

1. Frozen Qwen3-1.7B encodes each block of at most 128 tokens independently.
2. A trainable attention writer creates **8 content vectors of width 1024** per
   block. The writer sees text only, never questions, answer letters, or labels.
3. A separate trainable attention pooler creates **one 128-dimensional search
   key per block**, directly from its frozen Qwen token states. A trainable
   question pooler maps the question plus answer options to the same
   128-dimensional space. Similarity is inner product of normalized vectors.
4. Exact search during training, or HNSW at inference, selects top-4 blocks.
5. All 32 content vectors from these blocks are concatenated. Four trainable
   readers after Qwen blocks 0–3 use multihead cross-attention over them. Thus
   reading is **weighted across multiple records**, not just the highest-ranked
   record. The selected records are not averaged before reading. Attention
   weights depend on the current hidden state, head and layer; retrieval scores
   are not imposed as the reader's weights.
6. Frozen Qwen generates one answer letter. Training updates the content writer,
   key/question poolers and readers, not Qwen.

The reader's internal K/V projections are different from the compact search key.
There are no entity/relation addresses. HNSW needs comparable keys and queries;
retrieval loss trains their two poolers. Answer loss trains the content writer
and readers. Both source poolers see the same frozen token states, but have
separate parameters. Hard top-k selection does not pass answer gradients to
the key/query poolers. Content is not averaged for search. The only supported
search representation is the learned key, with width 128 by default.

Four questions from the same passage share one memory write per training step.
Other passages in the group provide negatives. The search objective maximizes
probability mass on blocks belonging to the source passage. It does **not**
identify the specific answer-containing block. The reading objective is answer
cross-entropy. During the first 100 steps and on half of later steps, all source
blocks are added to top-k candidates so reading can learn before retrieval
works. Other steps use only retrieved blocks. Validation logs oracle answer CE
and source-passage hit@1/@k. `best.pt` minimizes oracle CE + retrieval loss;
this is a training proxy, not a demonstration of memory use.

The total budget is 10,000 steps. Every 1,000 steps, save a separate checkpoint
and evaluate the same 128 held-out validation questions. Training then continues
automatically unless three consecutive reviews show no meaningful improvement.
The first review establishes a reference, so with flat metrics the earliest
normal stop is step 4,000. Each review searches the whole validation corpus with
exact scores and reports retrieval loss/hits, oracle answer CE and answers with
retrieved/oracle/null/foreign memory and original source text.

The stopping rule compares each metric with its best meaningful reference:
a loss decrease of at least 1% relative, or a score increase of at least 0.01
(one percentage point), resets patience. Metrics are retrieval loss, oracle
answer CE, source hit@1/@k, oracle/retrieved answer accuracy, and retrieved
accuracy minus null/foreign accuracy. Any one can justify continuing. Small
changes accumulate against the reference; rebounds below earlier best values
do not reset patience. This is a conservative budget heuristic, not a proof of
convergence. Defaults are configurable. `training-status.json` records the
reason, best values and number of reviews without improvement. Resume restores
the decision from saved reviews; it does not reset patience. Different scoring
versions or question samples start a new comparison history.

Cheap 32-question group-level validation still runs every 100 steps. Monitoring
samples are not a substitute for full validation or the untouched final test.

## Why HNSW

Start with FAISS HNSW Flat (M=32, efConstruction=200, efSearch=64) and retain
FAISS FlatIP as the exact reference. HNSW needs no fitted codebook and can index
new frozen records. It uses extra graph memory and does not guarantee 99%
recall or a speedup for our bank size. IVF and PQ normally require fitting
centroids/codebooks; PQ additionally changes vector precision. LSH introduces
hashing tradeoffs without addressing whether the learned space works.
See the [FAISS index guide](https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index).

Training uses differentiable exact scores over the current group, not a stale
HNSW graph. After training, freeze the checkpoint, write all passages of a split,
and build both indexes over identical keys. A changed checkpoint requires
rewriting memory and rebuilding indexes; hashes enforce this. Train groups have
at most eight passages; inference searches the **whole split**, so a larger
candidate pool may expose a generalization gap.

Timing separates question encoding, vector lookup, and answer generation. HNSW
can speed up lookup only; it does not eliminate Qwen question encoding or reader
computation. Evaluation logs overlap with exact top-k separately from retrieval
of the correct source passage. A perfect ANN overlap can still retrieve the
wrong passage. Small banks and one-at-a-time queries may favor FlatIP. Timings
are diagnostic, not a rigorous throughput benchmark (no batching/warmup sweep).

## Data: QuAIL

Pinned [QuAIL v1.3](https://github.com/text-machine-lab/quail) revision
`e2b0705a2099f44b60fad0bad5a947913b181bbd` provides narratives and other passages
with multiple questions. Fetching preserves its license in the raw directory.
Unanswerable questions are excluded; exact duplicate passages are merged before
splitting. No answers are synthesized. Official train is split by passage into
train/validation; official dev is our local test. Test is not used for checkpoint
selection. This is our protocol, not the official QuAIL benchmark split/score.

Prepared data on 2026-12-25:

| Local split | Unique passages | Training/evaluation questions | Held-out questions on known passages |
|---|---:|---:|---:|
| Train | 503 | 6,653 | 1,546 |
| Validation | 56 | 896 | 0 |
| Test | 119 | 1,924 | 0 |

Usually 16 answerable questions per passage; merged duplicates have more.
Held-out train questions never enter a training loss. Evaluate them with a bank
of train passages to distinguish learning question wording from learning a
reusable passage representation. Validation/test use unseen passages. Exact
text deduplication does not guarantee unrelated source articles across splits.

**This is four-option multiple-choice QA, not free-form mushroom-story QA.**
Both retriever and answer model see all four options; the correct option is
never flagged in their input. Labels supervise losses only. Options may reveal
source information or enable shortcuts: measure `no_source`/`null`, do not treat
25% as the actual model baseline. Some questions use pronouns or generic wording
and may be ambiguous outside their passage. There are repeated question strings.
This corpus tests the proposed pipeline but does not establish unconstrained
retrieval, exact retention of arbitrary facts, or free-answer generation.

## Evaluation and storage

`bank.py baseline` compares frozen Qwen with the correct original text versus no
source, before training. `bank.py evaluate` compares HNSW, exact, oracle memory,
null memory, foreign memory of matched length, and the original source text on
the **same questions**. Oracle includes every block of the correct passage, so
it may contain more/fewer vectors than top-k. Record IDs and vector counts are
logged. `shuffled` means sampled foreign blocks, not a permutation of the same
set (cross-attention is invariant to record order without record positions).

- Poor text ceiling: inspect the data/prompt/task before training more.
- Good text but poor oracle memory: compression/reading remains a bottleneck.
- Good oracle but poor exact retrieval: focus on the search representation.
- Good exact but poor HNSW: tune the index, rather than retrain the writer first.
- Similar correct/foreign/null answers: no demonstrated use of memory.

Content is stored as bf16; search keys are quantized to bf16 by the writer and
stored in float32 for FAISS. Reports include actual content/key/index bytes.
`bank.pt` also holds original text and gold metadata **for controls and scoring**;
HNSW/exact model inputs use only query text and selected vectors. That diagnostic
file is not a minimal deployment store. Index-only compression does not reduce
the 8x1024 content storage. Full-paragraph consistency across independently
encoded blocks is not guaranteed.

See [RUNBOOK.md](RUNBOOK.md) for executable commands. CPU toy tests exercise learned-key
search, separate search/content gradients, index persistence, split integrity and a complete tiny
train/build/evaluate path. These software tests do not establish learned QA
quality. No Qwen training result is reported here.

Answer accuracy uses a shared leading-option scorer: `A. explanation` selects A,
while exact letter-only compliance is reported separately (`strict_correct`,
`invalid`, `unparsed`). All baseline, bank and progress conditions use this rule.
Training still targets the letter plus EOS; its losses are unchanged. Reports
record the scoring version so a scoring change is not mistaken for learning.
