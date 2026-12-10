# Growing sentence memory on bAbI

Branch `experiment/babi-growing-memory`, based on `issue-20-query-reading` at
`57750d4`. Initial experiment record dated 2026-12-09.

Commands for preparing and checking the data are in [RUNBOOK.md](RUNBOOK.md).

## Status

Episode preparation, the sentence writer, dense reader, training, checkpoint
resume and controlled evaluation are implemented. Indexed retrieval and the
write-update controller remain pending. CPU checks use a tiny random Qwen.
Qwen3-1.7B training and benchmark evaluation are to run on the user's GPU machine.
This README holds the local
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

### Fixed-32-episode capacity comparison, 2026-12-10

`qa1-overfit32-v1.json` and `qa1-overfit32-v4.json` select the same 32 training
episodes deterministically with seed 42. Each run samples only these episodes
for 2000 steps. Both use width 1024 and otherwise identical settings. This
diagnostic tests fitting a small fixed set before further full-dataset runs.

`vectors_per_sentence` controls the number of learned pooling queries. Each
query produces a key/value pair. Four queries produce four pairs for each
sentence. The reader attends to the flattened pairs, with the same sentence
position encoding for all pairs belonging to a sentence. Existing checkpoints
without this setting use one query. Old records remain intact when appending.
Shared writer/reader parameters and the first query have identical initial
values across the two configurations under the same seed. The extra three
queries add 3072 parameters. Runtime storage grows from 8192 to 32768 bytes per
sentence in fp32.

`train_episodes` defaults to 0 (the full training split). Selected episode IDs
are saved in the run record and checkpoint. Evaluation with `--split train`
uses the checkpoint's training episode IDs when present. For this diagnostic,
evaluate `last.pt` on all 32 fitted episodes and on validation. `best.pt`
continues to mean best held-out validation CE. Measure train EM and
counterfactual EM for both capacities. High training EM alone can reflect
answers stored in trained parameters. Counterfactuals and held-out evaluation
remain necessary to assess content transfer.

### QA1 pilot amendment, 2026-12-09

The first runnable pilot trains writer and reader jointly with dense attention
over every visible sentence record. The original oracle-first schedule below
remains a possible diagnostic. The pilot uses answer CE without support-label
inputs. Base Qwen is frozen, with fp32 writer/readers and a bf16 backbone.
An optimizer step averages question losses within each sampled episode, then
averages episodes. Validation selection uses mean per-question answer CE.

`model.py` pools each sentence using one learned query and multihead attention.
The source pass sees a rolling 512-token suffix of preceding source sentences
and the entire current sentence. Only the current sentence's states are pooled.
A sentence longer than the source window raises an error. A sinusoidal record
position is added to keys and values to preserve event order. There is one
1024-dimensional key and value per sentence, occupying 8192 bytes in fp32.
The store grows by appending records; four readers inject after layers 0–3.

`run.py` trains this channel and performs greedy QA1 evaluation with original,
null, shuffled and location-permuted memory. Frozen text-in-context references
are evaluated on original and permuted stories. The location permutation changes
every standard QA1 location consistently and preserves movement semantics.
Shuffled records come from another episode with the same visible record count.
The donor rule is deterministic; it does not guarantee identical answer
frequencies. Predictions include donor IDs. This pilot supports QA1 only.

`qa1.json` fixes the first run's hyperparameters. Model revision is resolved
on initial load and saved for evaluation/resume. Training logs, source hashes,
manifest hash, trainable parameter count and checkpoint selection are recorded.
Each checkpoint contains the memory parameters, optimizer and RNG states.
The runbook contains the executable commands.

### Further stages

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

`prepare.py` is usable without model dependencies. `test_model.py` uses a tiny
random Qwen to check writer gradients, frozen backbone, source isolation,
generation, checkpoint resume and evaluation. `run.py` is ready for the QA1
pilot on the user's GPU machine. Official-data training results, indexed
retrieval, explicit updates, growth evaluation and cross-task transfer are
pending. Training evidence for reliable sentence compression is still required.

## Protocol amendment: full-data four-vector pilot (2026-12-10)

`qa1-full-v4-10k.json` trains fresh sidecar weights on the full QA1 training
split for 10,000 optimizer steps, with four vectors per sentence and seed 42.
All other settings match `qa1-overfit32-v4.json`. This pilot tests whether more
varied training and a longer budget improve held-out answer accuracy and
content fidelity; it does not isolate those two factors. Select `best.pt` by
validation CE and evaluate the full validation split using all six existing
conditions. Primary readouts are original-memory and counterfactual-memory
exact match, interpreted against null/shuffled and full-context controls.
Training-fit gains alone do not establish success. Official test results from
the earlier pilot have already been inspected; this is exploratory work.
No new training or evaluation has been run locally for this configuration.
See RUNBOOK section 12 for launch, evaluation and resume commands.

## Protocol amendment: oracle supporting-record diagnostic

After observing 47% original-memory test EM in the full-data four-vector run,
compare that same checkpoint on the same questions with full memory versus gold
supporting-record memory. Both conditions use exactly the same normally encoded
story; select stored pairs by zero-based `supporting_record_indices`, preserving
their position encodings. Do not retrain or provide source text to the answer
pass. Report paired exact match, actual read size, checkpoint hash and evaluation
source hashes. This post-hoc diagnostic asks whether filtering irrelevant records
helps; it is not an unbiased test result or a definitive separation of writer and
reader errors. Runbook section 13 gives the GPU command. Null/shuffle and
full-context controls remain in the preceding ordinary evaluation; this mode
only reruns original memory and oracle memory.

## Protocol amendment: supervised sentence selection

`retrieve.py` learns a selector from train support labels while keeping the
existing Qwen, writer and readers frozen. Train on all QA1 train histories for
20 epochs, seed 42, AdamW learning rate 1e-4. Select the epoch by full-validation
retrieval top-1 accuracy. The selector scores question-record interactions and
explicit record age, then sends one sentence's original pairs to the reader.
Primary measurements are retrieval top-1 and generated answer exact match on
validation, followed by exploratory test evaluation. Previous test/oracle
results motivated this design. This is a supervised dense selector; graph
indexing and joint writer/reader training are subsequent experiments. Compare
full-memory, selected-memory and oracle-memory results on matching splits.
