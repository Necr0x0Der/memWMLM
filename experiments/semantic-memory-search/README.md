# Recurrent vector memory: writer, update, fact decoder and reader

This replaces the text-to-JSON/SQLite extraction experiment and the earlier
retrieval pilot. Those implementations have been removed from this directory;
previous commits and local `runs/` artifacts remain available. Extraction LoRA
checkpoints are not compatible with this model.

The experiment follows the runtime-memory goal in `docs/directions.md`: content
is written into tensors; the answer loss trains the writing/reading interface.
There is no SQL fact store, text retrieval, supplied entity address, or gold fact
input to the writer.

## Computation

```
episode text + previous latent bank -> writer/update -> new latent bank
                                                       |-> fact decoder -> state labels
                                                       |-> Qwen reader + question -> answer
```

`memory_model.py` freezes Qwen3-1.7B. Each source message is encoded separately
without questions. A trainable projection and attention read its hidden states.
For the recurrent variant, learned slot queries plus old state attend to source
and old memory; a GRU updates the slots. No entity is assigned a slot in advance.
This is dense learned addressing, not a proven entity-binding algorithm.

The default bank is 32 x 128 float32 values (16,384 bytes). Reader projections
produce attention keys/values from it. Separate gated cross-attention modules in
Qwen layers 0-3 provide (a) question-conditioned answering and (b) question-free
fact decoding. Both use the frozen Qwen output head. The fact decoder outputs
current `[subject, relation, value, establishing_episode]` rows; these outputs are
supervision/diagnostics and are never fed to the answering reader.

The loss is mean answer-token CE over sampled questions plus weighted mean
fact-output-token CE. During training the entire selected message prefix is
unrolled without detaching memory. Gradients propagate through reader/decoder,
latent state, recurrent updates and earlier writes. Source Qwen and base weights
are frozen; no gradient to them is claimed. New content is written by a forward
pass, not optimized into model weights at inference. The memory starts empty for
each world, but remains persistent across the messages of that world.

The `independent` control writes one vector per episode without consulting old
content and appends it to a FIFO of the same size. This matches persistent vector
bytes and read capacity, not trainable parameter counts. It is not the previous
16-vector passage model, and a single record size cannot settle all architecture
choices.

## Data and scope

`worlds.py` generates 128 train / 24 validation / 24 test worlds by default.
Each world has 4-6 people (up to 8 at test), three companies and three cities.
Messages can mention multiple people and relations. The fixed relations are
employer, home city, company headquarters and company director. Sequences include
initial facts, paraphrased confirmations, a changed employer and a changed
director. Known repeated facts keep their establishing source label.

Checks occur after initialization, repetition, the first update and the final
update. Questions cover groups of varying sizes, multiple companies, condition
intersections, employer-headquarters chains, lists of directors, counts,
all-group comparisons and a previous employer. Explicit probes measure the
changed employer and an untouched home city. Initial/repeated states share
questions. An additional counterfactual stream has the same prefix/question but
a different employer correction. Entity names are disjoint between splits;
question and event templates are shared. There is **no held-out composition
claim** and no claim that these names approximate unrestricted novel entities.

Each generated example includes operations, current-state labels, source IDs,
and QA targets for supervision/auditing. The writer input whitelist contains
only the episode ID and text. Questions are only read after the relevant prefix
has been committed; future messages are never visible to earlier checks.

This dataset has explicit single-valued updates, a small vocabulary, and only two
surface templates per relation. It does not cover uncertain claims, negation,
identity ambiguity, arbitrary properties, or natural-language universality.
Short worlds test a mechanism; the default semantic bank is larger than many of
the source streams, so passing this experiment is **not evidence of compression**.
Long streams, stronger lexical/compositional splits and smaller memory budgets
are later tests, not achievements of this implementation.

## Episodic archive and controls

Evaluation writes source text and token IDs into `episodes.jsonl`, and latent
states into `memory.pt`. This is a raw episodic archive, not a learned compressed
episodic store. Memory-only answering never reads it. Latent snapshots are linked
to the world and message-prefix length; there is no hard per-slot source link.
Source attribution is tested through decoded fact labels, not guaranteed by a
pointer table. Include this archive and metadata when reporting total storage.

Evaluation compares memory, zero memory, another world's memory, frozen full
context and frozen no-source. It reports per-question-type exact match,
changed/untouched probes, counterfactual follow accuracy and optional fact
precision/recall/F1 including provenance. Invalid or truncated generations fail.
Controls use identical questions/targets; full context is a diagnostic reference,
not a matched training-parameter comparison. Empty/shuffled controls alone do
not prove content fidelity: counterfactual following also matters.

## Running and current evidence

Use [RUNBOOK.md](RUNBOOK.md). GPU training is performed by the user. Local checks
use tiny random Qwen models for gradient flow and controlled evaluation outputs;
they do not establish learned memory quality. No new GPU training has been run.
A former JSON extraction score or checkpoint cannot be reported as a result of
this vector-memory experiment.
