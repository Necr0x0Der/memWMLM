# Handoff — 2026-12-19

GPU instructions added in [RUNBOOK.md](RUNBOOK.md), following the project's
existing runbooks: `.venv/bin/python`, `CUDA_VISIBLE_DEVICES`, pinned Qwen cache,
provenance, smoke, graph training/evaluation, and EverMemBench transfer evaluation.
The user explicitly requested documentation and will run training on their GPU
machine. No training was run while preparing the runbook. Direct EverMemBench
training is explicitly marked unsupported until its annotation/split gap is closed.

EverMemBench topic 01 is now imported: 10,222 chronological messages and 488 QA,
all reference IDs resolve. `evermem_data.py`, `retrieval_check.py` and
`test_evermem.py` were added. 30 current pilot/search/import tests passed. Input:
`runs/semantic-memory-search/evermem-topic01-v1/`; CPU retrieval results:
`runs/semantic-memory-search/evermem-retrieval-v2/`. This is a question-without-options
BM25 diagnostic, NOT answer accuracy, learned memory evaluation or training.
GPU checked again: nvidia-smi fails and torch CUDA availability is false.
No real trained memory checkpoint exists for this corpus. README documents the
development-only split, annotation gap and incompatible old comparison metric.

Latest data inspection: see [DATA_AUDIT.md](DATA_AUDIT.md). PersonaMem-v2 text
training has 18,549 questions for 800 personas, but all 3,617 `updated=True` rows
are forgetting requests. It is not selected as the primary fact-update corpus.
One training history also contains a supplied persona in its system message;
do not leak that gold profile into a question-blind memory experiment. Audit
script and hashes are recorded; no model was trained on these data.

Implemented locally on `experiment/semantic-memory-oracle`. Main inference uses
automatic Qwen extraction/addressing; the branch name does not imply gold routing
in the main condition. No GitHub publication or model-quality experiment yet.

## Verified on this host

- 30 CPU tests passed: the 16 pilot tests plus 14 existing #22 record tests.
- Tiny randomly initialized Qwen: 20 optimizer steps, validation selection,
  checkpoint save and reload completed.
- All seven conditions completed on both counterfactual twins: 44 questions per
  condition, 308 predictions. This is a software check, NOT a factual-memory score.
- Persistent/evidence limits in that check: 2048 bytes / 64 tokens, enforced by
  code. The deliberately one-token JSON generation limit produces parser errors
  in automatic conditions; the check verifies safe failure without gold fallback.
- Successful automatic-write/two-address/copy paths are additionally tested with
  controlled JSON outputs and real tiny-model vector encoding. A copy changes
  only the target row; subsequent source changes do not mutate copied values.

Artifacts (local, ignored):

```text
runs/semantic-memory-search/software-check-v2/data/
runs/semantic-memory-search/software-check-v2/train-final/
runs/semantic-memory-search/software-check-v2/eval-final/
```

## GPU work remaining

Follow README for fresh data, real Qwen training and validation comparison. CUDA
is unavailable here (`torch.cuda.is_available() == False`; nvidia-smi cannot
communicate with the driver). No real Qwen training, parser-quality measurement,
VRAM measurement or semantic-memory-versus-RAG result was obtained.

Read PROTOCOL.md before interpreting results. In particular:

- Only the writer/projector is trained on generated annotations. Extraction and
  routing currently use the frozen pretrained Qwen with fixed JSON prompts.
- RAG is lexical BM25, not every possible retrieval baseline. Its decoder has no
  trained adaptation; parameter/training budgets differ from the vector sidecar.
- A short stream need not evict the source. Use actual availability/eviction logs
  and separately declared longer streams to test retention after source expiry.
- Unknown questions with no record provide no trainable gradient and are excluded
  from optimizer sampling, counted in training metadata, retained in evaluation.
- Test-set tuning is not allowed. The tiny software check used validation worlds.
- No edits to previous experiments or user files. #22 code is imported read-only;
  its hash is recorded with each run. New code/configuration lives in this folder.

Before a model-quality run, publish/link this local protocol to a dedicated
experiment record under #33 with authorization to post. Select budget policy on
validation, freeze it, then evaluate test and repeat seeds before a claim.

## Later clarification and changes, 2026-12-19

The maintainer clarified that universal information organization must be tested
on repeated observations and actual updates; SQuAD is not a suitable primary
corpus for that claim. Its official train file was downloaded to
`runs/semantic-memory-search/real-text/raw/train-v1.1.json` but not used to train
or evaluate a model. No real-stream dataset has yet been selected/annotated.

The runtime now supports iterative relation traversal and an iterative BM25
comparison. No rule dispatches on "group", "employer" or a fixed relation list.
The new graph generator is an auxiliary synthetic mechanism check. It includes
groups larger than four, changed rosters, incomplete rosters and held-out relation
names. Full-value read CE was added for training the traversal interface. It needs
new training; existing tiny checkpoints are not evidence of its quality.

25 current pilot/search tests passed, including traversal of 12 people, a
non-group two-link query, explicit incomplete-budget reporting, cycle termination,
iterative text retrieval, order-independent list scoring and whole-paragraph
import without answer-conditioned cropping. Tests use controlled controller
outputs to check orchestration; this does not measure learned search success.
