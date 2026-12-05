# Generated stories and slot targets for issue #20

Dataset generator for [Direction C: content supervision](https://github.com/Necr0x0Der/memWMLM/issues/20).
It produces ordinary English stories for Qwen plus structured state/event targets for a training-only decoder. The `entities`, `steps`, and debug fields are labels and metadata; **only `text` is model input**.

For training, fresh independent probes, controls and NLL evaluation, follow [RUNBOOK.md](RUNBOOK.md). Regenerate data made with earlier versions of this script; training checks the generator hash.

## Generate

From the repository root:

```bash
python experiments/issue-20-content-supervision/generate_dataset.py
```

The default creates 5,000 adapter-training families. Every family has two counterfactual contexts, so this gives 10,000 adapter-training stories. It also creates independent probe-training, validation, held-out-name, held-out-composition, combined, and long combined splits.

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
| `probe_train` | train | train | fresh independent probes only |
| `validation` | development | development-reserved | tuning and pre-test checks |
| `test_names` | final held-out | train | name generalization |
| `test_compositions` | train | final reserved | composition generalization |
| `test_combined` | final held-out | final reserved | primary test |
| `test_combined_long` | final held-out | final reserved | longer-story test |

Development and final vocabularies are disjoint from training. Final reserved compositions do not occur in adapter or probe training. `manifest.json` publishes the pools, composition lists, hashes, sizes, seed, Python version, and generator hash.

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

At each sentence boundary, gather Qwen's final-layer hidden vector and predict a fixed maximum number of slots. Treat slots as an unordered set and match predictions to targets independently at every boundary, for example with Hungarian matching. `identity_ref` is an output target; neither the reference table nor a gold slot binding is decoder input.

Suggested loss grouping:

```text
loss = next_token_loss
     + lambda_state * state_slot_loss
     + lambda_explicit_event * explicit_event_loss
     + lambda_context_event * contextual_event_loss
```

Map sentence character offsets to token boundaries with the exact training tokenizer and save that tokenizer/version in the training manifest.

## Independent probe evaluation

Training can use every sentence boundary, but the primary probe reads **one vector per complete story**: the final-layer vector at the last sentence boundary. Each frozen model gets fresh linear probes trained only on `probe_train` families. The fixed questions identify the first or second mentioned object; the probe sees only the vector, never the story, entity table, question text, or the training decoder. Validation selects regularization; `test_combined` is held out for the final paired comparison.

The primary slice asks for an object's final room when its **last change of room** was implicit (its holder moved). This includes stories with later sentences that leave the object's room unchanged. See [RUNBOOK.md](RUNBOOK.md) for the full protocol.

## Checks

```bash
python -m unittest discover \
  -s experiments/issue-20-content-supervision \
  -p 'test_*.py' -v
```

Tests cover simulator transitions, action coverage, counterfactual pairing, slot masks, implicit updates, held-out vocabularies, reserved-composition exclusion, family isolation, reproducibility, offsets, references, and overwrite refusal.
