# Generated stories and slot targets for issue #20

Dataset generator for [Direction C: content supervision](https://github.com/Necr0x0Der/memWMLM/issues/20).
It produces ordinary English stories for Qwen plus structured state/event targets for a training-only decoder. The `entities`, `steps`, and debug fields are labels and metadata; training feeds only `text` to Qwen. Causal state-swap evaluation appends a generated question.

For the causal state-swap evaluation, matched training and NLL check, follow [RUNBOOK.md](RUNBOOK.md). Existing data can be reused if its generator and split hashes match the manifest.

## Generate

From the repository root:

```bash
python experiments/issue-20-content-supervision/generate_dataset.py
```

The default creates 5,000 adapter-training families. Every family has two counterfactual contexts, so this gives 10,000 adapter-training stories. It also creates a legacy `probe_train` split, validation, held-out-name, held-out-composition, combined, and long combined splits.

For a small inspection dataset:

```bash
python experiments/issue-20-content-supervision/generate_dataset.py \
  --output-dir /tmp/content-stories-demo \
  --adapter-train-families 10 \
  --probe-train-families 5 \
  --validation-families 5 \
  --test-names-families 5 \
  --test-compositions-families 5 \
  --test-combined-families 5 \
  --test-combined-long-families 5
```

`--surface-variants N` creates independently renamed members inside each family. `--paraphrases N` renders each member in N ways. All renamings, paraphrases, and counterfactual members remain in the same split. Existing nonempty output directories are never overwritten.

## Splits

| Split | Names | Event compositions | Purpose |
|---|---|---|---|
| `adapter_train` | train | train | LoRA-only and auxiliary adapter training |
| `probe_train` | train | train | legacy split, unused in the state-swap protocol |
| `validation` | development | development-reserved | tuning and pre-test checks |
| `test_names` | final held-out | train | name generalization |
| `test_compositions` | train | final reserved | composition generalization |
| `test_combined` | final held-out | final reserved | primary test |
| `test_combined_long` | final held-out | final reserved | longer-story test |

Development and final vocabularies are disjoint from training. Final reserved compositions do not occur in adapter training. `manifest.json` publishes the pools, composition lists, hashes, sizes, seed, Python version, and generator hash.

## Families

The simulator first creates an abstract causal scenario using IDs such as `person_0` and `room_1`. Surface names are assigned only during rendering. Each family contains two valid contexts with different locations but the same final sentence. This prevents a decoder from solving context-dependent event fields using only the last sentence.

Normal stories are bounded by 5–15 sentences; the long combined split uses 20–30. Scenarios contain valid movement, pickup, placement, transfer, repeated movement, distractors, and implicit object movement. An object carried by a moving person changes rooms without being mentioned.

## Record schema

Each JSONL row contains:

- `family_id`, `story_id`, split and variant identifiers;
- `composition` and `slice_tags`;
- ordinary unannotated `text`;
- `entities`: evaluation-only reference table ordered by first mention, with all mention spans;
- `steps`: one entry per sentence, including its character offsets and supervision at that prefix.

Every step contains:

- `entity_slots`: an unordered set of introduced person/object state targets;
- `unknown_entity_refs`: state entities not yet introduced and therefore excluded from value supervision;
- `event_slot`: normalized event fields with `explicit` or `context` source;
- `state_after_debug` and `event_debug`: simulator representations for validation and error analysis.

An entity slot predicts `identity_ref`, entity kind, room, holder, and container. Field statuses are:

- `value`: a known reference;
- `known_none`: the absence of a holder/container is known;
- `not_applicable`: the field does not apply to this entity/event;
- unknown entities are listed separately and receive no value loss.

State fields additionally carry provenance such as `explicit_current`, `contextual_event`, `implicit_update`, or `carried_forward`. This supports separate lexical and implicit-update metrics.

## Decoder contract

At each sentence boundary, gather the hidden vector after the preregistered 90%-depth block (block 32 of 36, if the model has 36 blocks) and predict a fixed maximum number of slots. The same block is the primary causal-swap location, so the training and evaluation read the same representation. Treat slots as an unordered set and match predictions to targets independently at every boundary, for example with Hungarian matching. `identity_ref` is an output target; neither the reference table nor a gold slot binding is decoder input.

Suggested loss grouping:

```text
loss = next_token_loss
     + lambda_state * state_slot_loss
     + lambda_explicit_event * explicit_event_loss
     + lambda_context_event * contextual_event_loss
```

Map sentence character offsets to token boundaries with the exact training tokenizer and save that tokenizer/version in the training manifest.

`evaluate_decoder_state.py` loads the saved Aux decoder and measures final-state
reconstruction on plain stories without questions. It reports object-room and
exact-state accuracy on held-out splits; see [RUNBOOK.md](RUNBOOK.md).

## Causal state-swap evaluation

The evaluator pairs counterfactual stories with the same last sentence and different final object rooms. The updated default uses Qwen's chat template to ask which room contains the object, lists the two rooms in a fixed order, and scores the one-token answers `A` and `B`. This avoids the different token lengths of room names in the earlier raw-prompt scores. It captures the last story token's hidden vector after blocks at approximately 25%, 50%, 75% and 90% depth, then replaces the corresponding vector in the other story. Both swap directions and a self-state control are recorded. The earlier raw-prompt test has already been inspected; see [RUNBOOK.md](RUNBOOK.md) for the amendment and interpretation limits.

Earlier bAbI experiments already established that a trained writer and reader can carry source information through memory cells after the source is removed. This experiment instead tests whether content supervision improves the causal usefulness of one hidden vector. Transfer into the existing memory interface remains a separate comparison.

Run the frozen base model first. Apply exactly the same procedure to LoRA-only and Aux checkpoints; the training decoder is not used to answer. The 90%-depth layer is primary; other depths are secondary. The primary metric is the increase in preference for the donor story's room after the swap, averaged within family. Report clean answer accuracy and self-patch effects separately. A positive result is evidence that the model causally uses this representation; a null result from one-token swaps does not rule out distributed world state. See [RUNBOOK.md](RUNBOOK.md).

## Checks

```bash
python -m unittest discover \
  -s experiments/issue-20-content-supervision \
  -p 'test_*.py' -v
```

Tests cover simulator transitions, action coverage, counterfactual pairing, slot masks, implicit updates, held-out vocabularies, reserved-composition exclusion, family isolation, reproducibility, offsets, references, and overwrite refusal.
