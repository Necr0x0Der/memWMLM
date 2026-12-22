# Stage A: addressed fact memory

Implementation of the design agreed in the discussion of
[#31](https://github.com/Necr0x0Der/memWMLM/issues/31):

```text
message + gold write addresses → writer → fact memory
question + all current memory → reader inside Qwen → answer
```

This replaces the previous recurrent experiment. The shared `32 × 128` bank,
GRU, whole-state JSON reconstruction, independent FIFO, and episodic archive
have been removed from the active implementation. Historical results under
`runs/semantic-memory-search/` are preserved; their metrics do not describe
Stage A. Old datasets and checkpoints are rejected by format version. Generate
new data in a separate directory, such as `runs/semantic-memory-search/stage-a/data`.

## Stored representation

Each address is a pair of integer IDs `(entity_id, relation_id)`. A registry
assigns stable IDs when a subject/relation first appears within a world.
Numeric IDs route writes only; they are not a learned vocabulary of names.

Each record contains:

- its address and an address representation of dimension `hidden_size`;
- **one value vector of dimension `hidden_size`**, produced by the writer.

Interface vectors are stored in float32. Value bytes, address-representation
bytes, and logical ID bytes are reported separately; these are not the total
process memory footprint. Width is not reduced to 128/256. One vector per value
still imposes a capacity limit: exact retention of arbitrary strings is not guaranteed.

**Gold values are not copied into memory.** From the annotated `operations`
field, the writer receives only the subject and relation. A learned module
extracts the value from the complete message text. There is no symbolic answer
executor in the model and no source text in the answering prompt.

## Writing and updating

The shared frozen Qwen3-1.7B encodes a message into a sequence of states.
An address is encoded separately as `Entity: ... Property: ... Address:`; the
last state of this sequence becomes its address representation. Names are
therefore represented through text rather than opaque training-only embeddings,
allowing test names to be unseen during training.

The writer builds a query from the address representation and cross-attends to
states of the **entire** message. An MLP produces one value vector. A message
can write several addresses, such as properties of two different people.

A new address adds a row. An existing address **replaces only that row's value**;
other values and address representations remain unchanged. The old value is
not used to calculate the new one. This supports explicit `SET` operations,
not relative changes such as "increase by 100", sets, or questions about past
values. Repeated assertions write to the same row instead of adding rows.
Memory resets between independent worlds, but persists across a world's messages.

## Reading

Trainable gated cross-attention modules run after Qwen blocks 0–3. Their queries
come from question and generated-answer token states. By default, keys depend only on the address (`--reader-key address`). The
original arm is available as `--reader-key address_content`, where keys also
depend on the value vector. Read payloads contain both address and content in
both arms, so the reader can return entity identities as well as property values.
Address-only keys do not provide direct content-based selection for inverse
questions; those questions remain in the comparison to measure that tradeoff.

The normal reader sees all live records. It receives no gold answer address, supporting
fact list, generator operations, or original messages. Multiple records can be
read; exact enumeration and reasoning must be learned rather than assumed as
properties of attention. Reading is linear in the record count for each
query/head/layer. There is no fast index in this implementation.

## Training and data

The writer and reader modules are trained. Qwen's backbone and output head are
frozen; this version has no LoRA. The objective is mean cross-entropy over answer
tokens and EOS. Gradients flow from answers through the reader into written
values and the writer. Once replaced, a stale vector cannot affect subsequent
answers; questions asked before replacement train the earlier record.

The generator retains message streams, auditable state, and operation labels.
It now has 10 single-valued relations: `works_for`, `lives_in`, `headquarters`,
`director`, `supervisor`, `job_title`, `favorite_food`, `primary_language`,
`access_code`, and `founded_year`. Values are represented as strings, including
codes and years. General arithmetic is not tested.

Questions cover direct lookup for each relation, inverse lookup by value across
all entities, empty inverse results, group filtering, intersections, counts,
employer comparisons, coworker pairs, and company/director chains. Questions
about previous values have been removed: Stage A has no episodic memory.
Names are disjoint across train/validation/test. Test has four profiles: unseen
names, held-out update orders for the four original relations, long histories,
and held-out message/group-question wording. Direct and inverse question
wording does not yet have a separate held-out set.

The curriculum uses fractions of the step budget:

1. First 20%: direct questions about the initial state.
2. Next 20%: direct questions before/after an update in one training example.
3. Last 60%: direct, inverse, and group questions at different state checkpoints.

Transitions are scheduled, not triggered by achieved quality. Start a long run
only after a diagnostic run. In phases 2–3, eligible examples include a paired
alternative: the same question and address, but a different value in the final
message. The validation distribution stays fixed throughout training.

## Evaluation protocol and limitations

The initial seed is 42. Checkpoints are selected by validation answer CE;
free-generation predictions on fixed validation worlds are saved starting at
step 0. Do not select settings on test. `--questions-per-state 0` uses every
question. With question sampling, the final phase takes at least one direct,
one inverse, and one group question, plus changed/untouched fact probes.

Required evaluation conditions:

- `memory`: written values;
- `null`: zero values **with addresses preserved**;
- `shuffled`: values permuted within each relation, with addresses preserved;
- `no_source`: memory modules disabled;
- `full_context`: the original stream in frozen Qwen's context, without memory modules;
- a paired counterfactual write with a different employer value.

Shuffling preserves the record count and each relation's value multiset. For a
relation with one record or identical values, the intervention may change
nothing. The text baseline has no trained interfaces and is not a comparison
with matched trainable parameter counts.

Report exact match by question type, list precision/recall, changed and untouched
answers, counterfactual answers, and memory size. Invalid JSON and truncated
generations fail; do not change scoring rules after inspecting results.

Useful memory should outperform null/shuffled controls on a fixed validation
sample, follow changed values, and retain answers about other facts. A low CE
or one correct answer does not demonstrate this. Before claiming a research
result, record a separate issue with evaluation size, numerical thresholds,
confidence intervals, and budget. This implementation and its CPU checks are
not a Qwen training result.

See [RUNBOOK.md](RUNBOOK.md). The historical run and its source archive remain in
`runs/semantic-memory-search/worlds/recurrent-seed42/recurrent-seed42/`.

## Implementation status, 2026-12-21

Nine local CPU tests passed, including an optimizer step and a save/load cycle
with tiny random Qwen. Generation is mocked in the integration test to check
pipeline wiring; an actual tiny-model `generate` call is tested separately.
A diagnostic dataset of 64/16/16 worlds was prepared locally under
`runs/semantic-memory-search/stage-a/diagnostic-data`. Preflight with the actual
local tokenizer passed: maximum prompt+target lengths were 187 train tokens and
190 validation tokens, without truncation. The report is at
`runs/semantic-memory-search/stage-a/preflight/preflight.json`.
Test data was generated and checked for consistency; no model was evaluated on it.
Qwen3-1.7B training/evaluation has not run, and there are no quality results.
The next step is the GPU smoke test in RUNBOOK with a fresh output directory.
Data and preflight directories already exist in the original working copy;
they need not be recreated there. These ignored artifacts are not included in Git.

## Address-only key comparison

The new training default is `--reader-key address`. Only key construction changes;
the writer, payload, data, curriculum, model, and scoring stay the same. The unused
content-key projection is frozen and excluded from optimization and saved trainable
weights. It is still initialized in both arms to preserve the initialization order
of shared parameters. Thus active parameter counts differ and are reported.

Use the existing diagnostic dataset, seed 42, 1,000 steps, and the same validation
settings for the first comparison. Train from scratch in a new output directory.
Increasing the step budget simultaneously would confound this comparison and also
move the curriculum boundaries, which depend on total steps. More steps should
follow evidence of useful direct reads and update retention on validation, not CE alone.

The checkpoint configuration records `reader_key`. Original Stage-A checkpoints
without that field are evaluated as `address_content`; their behavior is preserved.
For fixed query states, changing content cannot change address-only keys. Content
can still affect later query states through earlier memory reads.

## Oracle-read diagnostics

`evaluate --question-set direct` restricts evaluation to direct current-fact
questions and update/untouched probes. Additional conditions `oracle`, `oracle_null`,
and `oracle_shuffled` select one record using the annotated subject/relation.
This deliberately bypasses normal learned addressing; target values are never
inserted. Value shuffling happens within the full relation bank before selection.
Normal full-bank conditions remain available in the same run for paired comparison.
`--split train` enables free-generation diagnostics on familiar worlds.

`train --read-scope oracle` is a separate, fresh-start direct-QA experiment. It
writes the same streams and trains the writer/value reader through answer loss,
but supplies the correct record for each answer. It samples state checkpoints
throughout training instead of progressing to inverse/group questions. Oracle
validation conditions are explicitly labeled. Failed oracle evaluation of an
ordinary checkpoint is not sufficient to diagnose information loss, because
single-record reads change the distribution seen by the trained reader.

With one record, attention's selection weight is 1, so query/key scoring is not
tested. Success would establish a usable value channel under gold selection,
not autonomous retrieval. See RUNBOOK section 7 for existing-checkpoint validation,
train diagnostics, and the optional 300-step separate oracle-training experiment.

Software validation for the oracle diagnostic: 13 CPU tests passed, including
address-only selection, gradient isolation of the selected record, whole-bank
shuffling before selection, unchanged single-record output under key changes,
and the tiny-model oracle train/evaluate pipeline. No GPU diagnostic or training
run was started by this code change.

## Optional nonlinear payload and addressing supervision

The default additive reader is preserved for old experiments. The optional
`--reader-value concat_mlp` builds read payloads from concatenated normalized
address/value vectors through a nonlinear MLP. `--address-loss-weight` adds
supervision of the actual reader attention distribution on direct current-fact
questions, at the last prompt position only. It never selects the answer record
for inference. See RUNBOOK section 9 for the combined 1,000-step experiment,
coefficient, metrics, controls, and limitations. These changes have not yet
established improved Qwen answer quality.
