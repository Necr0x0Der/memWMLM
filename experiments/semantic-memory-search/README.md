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

`worlds.py` generates 10,000 train / 500 validation / 500 test worlds by default.
Each world has four state checkpoints and 42 QA targets, plus one counterfactual
branch/QA. Training has 420,000 QA targets (some deliberately repeated across
initial/repeated states), not 420,000 unique questions. Counterfactual branches
currently serve as evaluation controls rather than training examples.

Ordinary worlds have 4-12 people, 3-6 companies and 3-6 cities. Messages can mention
multiple entities and relations. The four relations remain employer, home city,
company headquarters and company director. Streams include initialization,
paraphrased repeats, additions of new entities and 6-16 single-valued changes in
varied orders. Each relation has four ordinary source phrasings. Group questions
have two ordinary templates. Questions cover group intersections, employer/city
and director/city chains, lists, counts, all-group comparisons, coworker pairs,
and previous values of each relation. The Boolean groups are sampled to avoid a
near-constant false answer; manifest answer-frequency statistics remain visible.

All names are disjoint between splits. Test has 125 worlds per profile:

- `standard`: ordinary patterns with unseen names;
- `new_order`: two exact four-update relation orders absent from train/validation;
- `long_history`: 80-96 messages, up to 16 people/eight companies, 25-40 changes;
- `new_wording`: a reserved source-clause phrasing and group-question template.

These isolate specific distribution changes, not all forms of compositional
generalization. Query specifications, operations, current-state labels and source
IDs are supervision/audit metadata, never writer inputs. All QA answers and
supports are checked by replaying the episode stream; tests also parse the
rendered texts independently. Exact duplicate streams are rejected per split.

The main run is four shuffled epochs (40,000 steps for 10,000 worlds). Every
world is visited once per epoch, with state-checkpoint rotation covering all four
states over four epochs. Each visit samples QA targets, reads probes and decodes
the entire fact state. Validation CE uses 32 fixed worlds every 500 steps. The
two-step smoke remains only a software check. No convergence or runtime guarantee
is implied by this starting budget.

The ontology and updates remain synthetic and explicit. Ambiguous identities,
uncertain claims, negation, arbitrary properties and natural text are not covered.
The default bank is often larger than source text; this does not establish
compression. The longer streams test retention/interference beyond the initial
smoke, not universal world modeling.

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

Local data preparation produced 316,719 train messages and 420,000 train QA
targets, plus 21,000 QA targets each in validation/test. All 11,000 worlds passed
state/answer replay and independent parsing of rendered source clauses. Full
tokenizer preflight passed without truncation: maximum prompt+target lengths
were 528 train, 515 validation and 704 test tokens; the longest QA target was
179 tokens. These are preparation checks, not learned-memory results.
