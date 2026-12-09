# Growing sentence memory on bAbI

Branch `experiment/babi-growing-memory`, based on `issue-20-query-reading` at
`57750d4`. Initial experiment record dated 2026-12-09.

Commands for preparing and checking the data are in [RUNBOOK.md](RUNBOOK.md).

## Status

The episode preparation script and protocol tests are implemented. The neural
writer, indexed retrieval, update controller and training runner are pending.
No training or benchmark evaluation has run. This README holds the local
experiment record for a future GitHub issue. Related evidence is in
[issue #24](https://github.com/Necr0x0Der/memWMLM/issues/24).

## Claim and protocol

Test whether a frozen Qwen3-1.7B with a trainable memory interface can answer
bAbI questions through persistent sentence records and preserve answer accuracy
as additional records accumulate. Record accuracy curves before drawing any
conclusion about capacity or generalization.

An episode starts with empty runtime memory. Process events in their original
order. A write event adds one sentence record. A question event runs a fresh
application pass with only the question and latent memory. The original source
tokens and source KV cache are unavailable to that pass. Resume writing after
answering; questions, answers and support labels never enter the writer input.
Reset memory at the next episode. Training retains autograd through the written
values to the writer. Test-time writes use fixed weights.

Each JSONL line contains one complete episode. Each question includes
`visible_record_count`, original `supporting_fact_ids`, and zero-based
`supporting_record_indices`. Original IDs include question lines, so subtracting
one from a supporting fact ID would yield incorrect indices. Support annotations
are training targets and oracle diagnostic inputs only.

The preparer splits complete training episodes into train/validation per task.
All questions sharing a story remain together. Official test episodes retain
their original split. Different episodes can still share synthetic vocabulary
or facts; this split measures held-out stories, not unseen names or templates.

## Planned architecture and training

- Contextualize incoming sentences with a bounded causal source context. Pool
  states belonging to each sentence into one record. Specify context length,
  overlap and token budgets before the model run. Record width and the number
  of internal value vectors are experimental parameters.
- Train sentence writer and gated cross-attention readers by answer token CE
  across questions in each episode. Start with oracle supporting records and
  use paired source changes to test whether answers follow the stored content.
  Original and counterfactual variants stay within their parent episode split.
- Train question queries and read keys using supporting-record supervision.
  Treat all supporting records as positives. Include similar people, objects
  and locations as negative examples. Test learned top-k retrieval separately
  from oracle selection. Prototype top-k is 8.
- Begin with append operations. Then train write-address queries and the
  add/update decision on episodes with explicit update supervision. bAbI QA
  support labels identify evidence; they do not supply write-action labels.
  Obtain those labels from a declared simulator or separately validated
  task-specific annotation procedure.
- For an update, compute candidate content from the new input and selected old
  content, apply a learned gate, retain the previous version and move the current
  version pointer. Train on questions about changed and unaffected attributes.
  Temporal questions must be able to access previous versions. A sentence may
  contain several attributes; partial updates need preservation checks.
- Runtime records are created from input. Learnable parameters belong to the
  writer, query/key projections, reader and updater. Base Qwen stays frozen in
  the initial comparison. Declare any source/application LoRA as an amendment.

Existing `src/memwmlm/models/memory_qwen.py` and
`src/memwmlm/memory/embedding_memory.py` provide the source/application boundary
and reader interface. The sentence writer and growing store belong in this
experiment directory. The existing per-token checkpoint is a comparison option;
its writer is incompatible with sentence compression without adaptation.

## Data preparation

Use the original bAbI v1.2 English 10k files. Tasks are 1, 2, 3, 11 and 14.
First validate QA1, then report every additional task separately.

Run from the repository root with Python 3.10+.

```bash
python scripts/download_babi.py --output-dir artifacts/babi
python experiments/babi-growing-memory/prepare.py \
  --data-dir artifacts/babi/tasks_1-20_v1-2/en-10k \
  --output-dir runs/babi-growing-memory/data \
  --tasks 1 2 3 11 14 --val-fraction 0.1 --seed 42
python -m unittest discover -s experiments/babi-growing-memory -p 'test_*.py' -v
```

The output includes train/validation/test JSONL and a manifest with source and
output SHA256 hashes and counts. Existing output directories are rejected.
Use a new output directory for another dataset variant.

## Evaluation recorded before model results

- Primary metrics are answer exact match, recall of all supporting records at
  top-8, and counterfactual answer follow rate. Report per-task sample counts and
  uncertainty. Log memory bytes, write/read latency and trainable parameters.
- Compare full-context Qwen, question-only Qwen, oracle latent records, learned
  retrieval, null memory and shuffled memory. Shuffle whole stores across
  distinct episodes within task and record-count strata using a fixed seed.
  Report omitted strata and answer distributions. Null/shuffle controls alone
  cannot establish content fidelity.
- Construct source counterfactuals with recomputed answers. Validate them against
  the task semantics and text-in-context Qwen. Preserve paired originals for
  scoring unaffected answers. This generator remains to be implemented.
- Fix target questions and target records, then add 10, 100, 1000 and 10000
  distractor sentences. Use disjoint entities for the unrelated-growth condition.
  Report similar-entity interference separately. Distinguish insertion before
  encoding from append-after-writing because they change different mechanisms.
- Use dataset seed 42 and planned model seeds 42, 43 and 44. Select checkpoints
  by validation answer CE. Report a single-seed pilot as such. Declare training
  steps, optimizer, dimensions, prompts, model revision and source window in a
  committed run config before evaluating the official test split.
- Source-dependent QA fails the initial criterion if paired memory changes do
  not change the answer appropriately. Report the measured degradation with
  memory size. A claim of unchanged accuracy requires a predeclared equivalence
  margin and adequate uncertainty estimates before a confirmatory run.

## Handoff

`prepare.py` is usable without model dependencies. Tests cover chronology,
support mapping, episode splitting and output provenance on small fixtures.
The full official dataset preparation and all model experiments remain pending.
Next implement and verify sentence writing and oracle reading, including
gradient flow and strict source isolation, before adding learned retrieval and
updates. Training evidence for reliable compression, update addressing and
retention at increasing scale is still required.
