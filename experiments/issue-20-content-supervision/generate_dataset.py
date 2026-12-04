#!/usr/bin/env python3
"""Generate family-split stories and structured supervision for issue #20."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

VERSION = "content-supervision-v2"

# Simulator IDs never appear in the model input. Surface names are assigned later.
PEOPLE = ("person_0", "person_1")
OBJECTS = ("object_0", "object_1")
ROOMS = ("room_0", "room_1", "room_2")
CONTAINERS = {f"container_{i}": room for i, room in enumerate(ROOMS)}
ROOM_CONTAINER = {room: container for container, room in CONTAINERS.items()}

VOCABULARIES = {
    "train": {
        "people": ("Mary", "John", "Alice", "Robert", "Emma", "Daniel", "Olivia", "Thomas"),
        "objects": ("key", "book", "coin", "map", "ring", "letter", "ticket", "camera"),
        "rooms": ("kitchen", "bedroom", "hallway", "office", "library", "garden", "studio", "lounge"),
        "containers": ("cabinet", "chest", "locker", "drawer", "basket", "cupboard", "trunk", "crate"),
    },
    "dev": {
        "people": ("Nora", "Victor", "Clara", "Simon"),
        "objects": ("badge", "notebook", "scarf", "watch"),
        "rooms": ("pantry", "workshop", "attic", "cellar"),
        "containers": ("hamper", "safe", "case", "bin"),
    },
    "test": {
        "people": ("Iris", "Felix", "Greta", "Marco"),
        "objects": ("medal", "folder", "glove", "compass"),
        "rooms": ("observatory", "gallery", "nursery", "archive"),
        "containers": ("coffer", "caddy", "satchel", "vault"),
    },
}

TRAIN_COMPOSITIONS = (
    "carry_to_recipient", "recipient_joins_giver", "round_trip_transfer", "contextual_pickup"
)
DEV_COMPOSITIONS = ("actor_detour_transfer",)
TEST_COMPOSITIONS = ("parallel_meet_transfer",)

SPLIT_SPECS = {
    "adapter_train": {"vocabulary": "train", "compositions": TRAIN_COMPOSITIONS, "long": False},
    "probe_train": {"vocabulary": "train", "compositions": TRAIN_COMPOSITIONS, "long": False},
    "validation": {"vocabulary": "dev", "compositions": DEV_COMPOSITIONS, "long": False},
    "test_names": {"vocabulary": "test", "compositions": TRAIN_COMPOSITIONS, "long": False},
    "test_compositions": {"vocabulary": "train", "compositions": TEST_COMPOSITIONS, "long": False},
    "test_combined": {"vocabulary": "test", "compositions": TEST_COMPOSITIONS, "long": False},
    "test_combined_long": {"vocabulary": "test", "compositions": TEST_COMPOSITIONS, "long": True},
}

# explicit contains the semantic event fields literally recoverable from that sentence.
TEMPLATES = {
    "person_location": (
        ("{actor} is in the {to}.", {"actor", "to"}),
        ("{actor} is currently in the {to}.", {"actor", "to"}),
    ),
    "object_location": (
        ("The {object} is in the {container} in the {room}.", {"object", "container", "room"}),
        ("Inside the {container} in the {room} is the {object}.", {"object", "container", "room"}),
    ),
    "move": (
        ("{actor} goes from the {from_room} to the {to}.", {"actor", "from_room", "to"}),
        ("{actor} goes to the {to}.", {"actor", "to"}),
        ("{actor} enters the {to}.", {"actor", "to"}),
    ),
    "pickup": (
        ("{actor} takes the {object} out of the {container} in the {room}.",
         {"actor", "object", "container", "room"}),
        ("{actor} picks up the {object}.", {"actor", "object"}),
    ),
    "put": (
        ("{actor} puts the {object} in the {container} in the {room}.",
         {"actor", "object", "container", "room"}),
        ("{actor} places the {object} inside the {container}.",
         {"actor", "object", "container"}),
    ),
    "give": (
        ("{actor} gives the {object} to {recipient}.", {"actor", "object", "recipient"}),
        ("{actor} hands the {object} to {recipient}.", {"actor", "object", "recipient"}),
    ),
}

EVENT_FIELDS = (
    "actor", "object", "recipient", "source_room", "destination_room",
    "location", "source_container", "destination_container",
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def blank_state():
    return {"people": {}, "objects": {}}


def apply_event(state, event):
    """Apply one abstract event and reject physically impossible transitions."""
    kind = event["type"]
    actor = event.get("actor")
    obj = event.get("object")
    if kind == "person_location":
        if actor not in PEOPLE or actor in state["people"] or event["to"] not in ROOMS:
            raise ValueError(f"Invalid person introduction: {event}")
        state["people"][actor] = {"room": event["to"]}
    elif kind == "object_location":
        if obj not in OBJECTS or obj in state["objects"]:
            raise ValueError(f"Invalid object introduction: {event}")
        if CONTAINERS.get(event["container"]) != event["room"]:
            raise ValueError(f"Container is not in the declared room: {event}")
        state["objects"][obj] = {
            "room": event["room"], "holder": None, "container": event["container"]
        }
    elif kind == "move":
        if state["people"].get(actor, {}).get("room") != event["from_room"]:
            raise ValueError(f"Actor is not in the source room: {event}")
        if event["to"] not in ROOMS or event["to"] == event["from_room"]:
            raise ValueError(f"Invalid destination: {event}")
        state["people"][actor]["room"] = event["to"]
        for item in state["objects"].values():
            if item["holder"] == actor:
                item["room"] = event["to"]
    else:
        if actor not in state["people"] or obj not in state["objects"]:
            raise ValueError(f"Unknown event participant: {event}")
        item = state["objects"][obj]
        room = state["people"][actor]["room"]
        if item["room"] != room or event["room"] != room:
            raise ValueError(f"Actor and object are not co-located: {event}")
        if kind == "pickup":
            if item["holder"] is not None or item["container"] != event["container"]:
                raise ValueError(f"Object is not available in that container: {event}")
            item.update(holder=actor, container=None)
        elif kind == "put":
            if item["holder"] != actor or CONTAINERS.get(event["container"]) != room:
                raise ValueError(f"Actor cannot place that object: {event}")
            item.update(holder=None, container=event["container"])
        elif kind == "give":
            recipient = event["recipient"]
            if recipient == actor or state["people"].get(recipient, {}).get("room") != room:
                raise ValueError(f"Recipient is not co-located: {event}")
            if item["holder"] != actor:
                raise ValueError(f"Actor does not hold the object: {event}")
            item["holder"] = recipient
        else:
            raise ValueError(f"Unknown event type: {kind}")
    validate_state(state)


def validate_state(state):
    for person in state["people"].values():
        if person["room"] not in ROOMS:
            raise ValueError(f"Unknown room in person state: {person}")
    for item in state["objects"].values():
        if item["holder"] is not None:
            if item["container"] is not None:
                raise ValueError(f"Held object also has a container: {item}")
            if item["room"] != state["people"][item["holder"]]["room"]:
                raise ValueError(f"Held object is not with its holder: {item}")
        elif CONTAINERS.get(item["container"]) != item["room"]:
            raise ValueError(f"Unheld object is not in a valid container: {item}")


def move(actor, source, destination):
    return {"type": "move", "actor": actor, "from_room": source, "to": destination}


def pickup(actor, obj, room):
    return {
        "type": "pickup", "actor": actor, "object": obj,
        "room": room, "container": ROOM_CONTAINER[room],
    }


def put(actor, obj, room):
    return {
        "type": "put", "actor": actor, "object": obj,
        "room": room, "container": ROOM_CONTAINER[room],
    }


def give(actor, recipient, obj, room):
    return {
        "type": "give", "actor": actor, "recipient": recipient,
        "object": obj, "room": room,
    }


def composition_plan(composition, actor, recipient, obj, target, source, detour):
    """Return initial locations and a causal core ending in the same transfer sentence."""
    if composition == "carry_to_recipient":
        initial = (source, target, source)
        core = [pickup(actor, obj, source), move(actor, source, target),
                give(actor, recipient, obj, target)]
    elif composition == "recipient_joins_giver":
        initial = (target, source, target)
        core = [pickup(actor, obj, target), move(recipient, source, target),
                give(actor, recipient, obj, target)]
    elif composition == "round_trip_transfer":
        initial = (target, target, target)
        core = [pickup(actor, obj, target), move(actor, target, detour),
                move(actor, detour, target), give(actor, recipient, obj, target)]
    elif composition == "contextual_pickup":
        initial = (target, source, target)
        core = [pickup(actor, obj, target)]
    elif composition == "recipient_detour_transfer":
        initial = (target, source, target)
        core = [pickup(actor, obj, target), move(recipient, source, detour),
                move(recipient, detour, target), give(actor, recipient, obj, target)]
    elif composition == "actor_detour_transfer":
        initial = (source, target, source)
        core = [pickup(actor, obj, source), move(actor, source, detour),
                move(actor, detour, target), give(actor, recipient, obj, target)]
    elif composition == "parallel_meet_transfer":
        initial = (source, detour, source)
        core = [pickup(actor, obj, source), move(actor, source, target),
                move(recipient, detour, target), give(actor, recipient, obj, target)]
    else:
        raise ValueError(f"Unknown composition: {composition}")
    return initial, core


def cycle_distractors(state, count, rng):
    """Create exactly count valid actions and restore the initial state."""
    if count == 1:
        raise ValueError("A one-event state-preserving distractor is impossible")
    result = []
    if count % 2:
        actor = rng.choice(PEOPLE)
        start = state["people"][actor]["room"]
        other = [room for room in ROOMS if room != start]
        triangle = [move(actor, start, other[0]), move(actor, other[0], other[1]),
                    move(actor, other[1], start)]
        for event in triangle:
            apply_event(state, event)
        result.extend(triangle)
        count -= 3
    while count:
        available = [
            (actor, obj, item["room"])
            for actor in PEOPLE
            for obj, item in state["objects"].items()
            if item["holder"] is None and state["people"][actor]["room"] == item["room"]
        ]
        if available and rng.randrange(2):
            actor, obj, room = rng.choice(available)
            pair = [pickup(actor, obj, room), put(actor, obj, room)]
        else:
            actor = rng.choice(PEOPLE)
            start = state["people"][actor]["room"]
            destination = rng.choice([room for room in ROOMS if room != start])
            pair = [move(actor, start, destination), move(actor, destination, start)]
        for event in pair:
            apply_event(state, event)
        result.extend(pair)
        count -= 2
    return result


def choose_story_length(rng, base, lower, upper):
    feasible = [length for length in range(max(base, lower), upper + 1) if length - base != 1]
    if not feasible:
        raise ValueError(f"No feasible length in [{lower}, {upper}] for base length {base}")
    return rng.choice(feasible)


def generate_member_events(rng, composition, target_room, desired_length, roles):
    actor, recipient, obj, distractor_obj = roles
    source, detour = [room for room in ROOMS if room != target_room]
    if rng.randrange(2):
        source, detour = detour, source
    (actor_room, recipient_room, object_room), core = composition_plan(
        composition, actor, recipient, obj, target_room, source, detour
    )
    # This guarantees at least one available pickup/put distractor cycle.
    other_room = actor_room
    introductions = [
        {"type": "person_location", "actor": actor, "to": actor_room},
        {"type": "person_location", "actor": recipient, "to": recipient_room},
        {"type": "object_location", "object": obj, "room": object_room,
         "container": ROOM_CONTAINER[object_room]},
        {"type": "object_location", "object": distractor_obj, "room": other_room,
         "container": ROOM_CONTAINER[other_room]},
    ]
    rng.shuffle(introductions)
    state = blank_state()
    for event in introductions:
        apply_event(state, event)
    extra = desired_length - len(introductions) - len(core)
    distractions = cycle_distractors(state, extra, rng)
    for event in core:
        apply_event(state, event)
    return introductions + distractions + core


def assign_surfaces(rng, vocabulary_name):
    vocab = VOCABULARIES[vocabulary_name]
    chosen = {
        "people": rng.sample(vocab["people"], len(PEOPLE)),
        "objects": rng.sample(vocab["objects"], len(OBJECTS)),
        "rooms": rng.sample(vocab["rooms"], len(ROOMS)),
        "containers": rng.sample(vocab["containers"], len(CONTAINERS)),
    }
    result = {}
    result.update(zip(PEOPLE, chosen["people"]))
    result.update(zip(OBJECTS, chosen["objects"]))
    result.update(zip(ROOMS, chosen["rooms"]))
    result.update(zip(CONTAINERS, chosen["containers"]))
    return result


def event_format_values(event, surfaces):
    values = {key: surfaces[value] for key, value in event.items() if value in surfaces}
    if "from_room" in event:
        values["from_room"] = surfaces[event["from_room"]]
    if "container" in event:
        values["container"] = surfaces[event["container"]]
    return values


def mentions_in_text(text, surfaces):
    mentions = defaultdict(list)
    for entity_id, surface in surfaces.items():
        pattern = re.compile(rf"(?<!\w){re.escape(surface)}(?!\w)", re.IGNORECASE)
        for match in pattern.finditer(text):
            mentions[entity_id].append({"char_start": match.start(), "char_end": match.end()})
    return mentions


def value_target(value_id, refs, provenance=None, source=None):
    target = {"status": "value", "value_ref": refs[value_id]}
    if provenance is not None:
        target["provenance"] = provenance
    if source is not None:
        target["source"] = source
    return target


def none_target(provenance):
    return {"status": "known_none", "provenance": provenance}


def na_target():
    return {"status": "not_applicable"}


def state_provenance(entity, field, state, event, explicit):
    kind = event["type"]
    if entity in PEOPLE:
        if entity == event.get("actor") and kind in {"person_location", "move"} and field == "room":
            return "explicit_current"
        return "carried_forward"
    if kind == "move" and field == "room" and state["objects"][entity]["holder"] == event["actor"]:
        return "implicit_update"
    if entity != event.get("object"):
        return "carried_forward"
    if kind == "object_location":
        return "explicit_current"
    if kind == "pickup":
        if field in {"holder", "container"}:
            return "explicit_current"
        return "explicit_current" if "room" in explicit else "contextual_event"
    if kind == "put":
        if field in {"holder", "container"}:
            return "explicit_current"
        return "explicit_current" if "room" in explicit else "contextual_event"
    if kind == "give":
        return "explicit_current" if field == "holder" else "contextual_event"
    return "carried_forward"


def make_state_slots(state, introduced, refs, event, explicit):
    slots = []
    for entity in PEOPLE + OBJECTS:
        if entity not in introduced:
            continue
        if entity in PEOPLE:
            if entity not in state["people"]:
                continue
            fields = {
                "room": value_target(
                    state["people"][entity]["room"], refs,
                    state_provenance(entity, "room", state, event, explicit),
                ),
                "holder": na_target(),
                "container": na_target(),
            }
            kind = "person"
        else:
            if entity not in state["objects"]:
                continue
            item = state["objects"][entity]
            fields = {
                "room": value_target(
                    item["room"], refs,
                    state_provenance(entity, "room", state, event, explicit),
                ),
                "holder": (
                    value_target(item["holder"], refs,
                                 state_provenance(entity, "holder", state, event, explicit))
                    if item["holder"] is not None
                    else none_target(state_provenance(entity, "holder", state, event, explicit))
                ),
                "container": (
                    value_target(item["container"], refs,
                                 state_provenance(entity, "container", state, event, explicit))
                    if item["container"] is not None
                    else none_target(state_provenance(entity, "container", state, event, explicit))
                ),
            }
            kind = "object"
        slots.append({"identity_ref": refs[entity], "kind": kind, "fields": fields})
    return sorted(slots, key=lambda slot: slot["identity_ref"])


def normalized_event_fields(event):
    kind = event["type"]
    if kind == "person_location":
        return {"actor": (event["actor"], "actor"),
                "destination_room": (event["to"], "to")}
    if kind == "object_location":
        return {"object": (event["object"], "object"), "location": (event["room"], "room"),
                "destination_container": (event["container"], "container")}
    if kind == "move":
        return {"actor": (event["actor"], "actor"),
                "source_room": (event["from_room"], "from_room"),
                "destination_room": (event["to"], "to")}
    if kind == "pickup":
        return {"actor": (event["actor"], "actor"), "object": (event["object"], "object"),
                "location": (event["room"], "room"),
                "source_container": (event["container"], "container")}
    if kind == "put":
        return {"actor": (event["actor"], "actor"), "object": (event["object"], "object"),
                "location": (event["room"], "room"),
                "destination_container": (event["container"], "container")}
    if kind == "give":
        return {"actor": (event["actor"], "actor"), "object": (event["object"], "object"),
                "recipient": (event["recipient"], "recipient"),
                "location": (event["room"], "room")}
    raise ValueError(kind)


def make_event_slot(event, explicit, refs):
    present = normalized_event_fields(event)
    fields = {}
    for name in EVENT_FIELDS:
        if name not in present:
            fields[name] = na_target()
            continue
        value_id, template_field = present[name]
        source = "explicit" if template_field in explicit else "context"
        fields[name] = value_target(value_id, refs, source=source)
    return {"type": event["type"], "fields": fields}


def render(events, surfaces, rng, split, family_id, member, paraphrase, surface_variant,
           composition, vocabulary_name, final_template_id):
    rendered = []
    for index, event in enumerate(events):
        template_id = final_template_id if index == len(events) - 1 else rng.randrange(len(TEMPLATES[event["type"]]))
        template, explicit = TEMPLATES[event["type"]][template_id]
        sentence = template.format(**event_format_values(event, surfaces))
        rendered.append((sentence, template_id, explicit))
    text = " ".join(sentence for sentence, _, _ in rendered)
    mentions = mentions_in_text(text, surfaces)
    missing = [entity for entity in PEOPLE + OBJECTS if not mentions[entity]]
    if missing:
        raise RuntimeError(f"State entities were not rendered: {missing}")
    ordered_entities = sorted(mentions, key=lambda entity: (mentions[entity][0]["char_start"], entity))
    refs = {entity: index for index, entity in enumerate(ordered_entities)}
    entity_table = []
    for entity in ordered_entities:
        if entity in PEOPLE:
            kind = "person"
        elif entity in OBJECTS:
            kind = "object"
        elif entity in ROOMS:
            kind = "room"
        else:
            kind = "container"
        entity_table.append({
            "ref": refs[entity], "kind": kind, "surface": surfaces[entity],
            "mentions": mentions[entity],
        })

    state = blank_state()
    steps = []
    offset = 0
    for event, (sentence, template_id, explicit) in zip(events, rendered):
        start = offset
        end = start + len(sentence)
        apply_event(state, event)
        introduced = {
            entity for entity, spans in mentions.items() if spans[0]["char_end"] <= end
        }
        steps.append({
            "sentence": sentence,
            "char_start": start,
            "char_end": end,
            "template_id": f"{event['type']}:{template_id}",
            "entity_slots": make_state_slots(state, introduced, refs, event, explicit),
            "unknown_entity_refs": sorted(
                refs[entity] for entity in PEOPLE + OBJECTS if entity not in introduced
            ),
            "event_slot": make_event_slot(event, explicit, refs),
            "state_after_debug": copy.deepcopy(state),
            "event_debug": copy.deepcopy(event),
        })
        offset = end + 1

    story_id = digest([family_id, member, surface_variant, paraphrase, events, surfaces])
    event_types = {event["type"] for event in events}
    tags = {composition, "paired_context"}
    if "give" in event_types:
        tags.add("transfer")
    if "put" in event_types:
        tags.add("placement")
    if any(
        field.get("provenance") == "implicit_update"
        for step in steps for slot in step["entity_slots"] for field in slot["fields"].values()
    ):
        tags.add("implicit_update")
    if vocabulary_name == "test":
        tags.add("heldout_names")
    if composition in TEST_COMPOSITIONS:
        tags.add("heldout_composition")
    return {
        "schema_version": VERSION,
        "family_id": family_id,
        "story_id": story_id,
        "id": f"{story_id}-s{surface_variant}-p{paraphrase}",
        "split": split,
        "family_member": member,
        "surface_variant": surface_variant,
        "paraphrase": paraphrase,
        "composition": composition,
        "slice_tags": sorted(tags),
        "text": text,
        "entities": entity_table,
        "steps": steps,
    }


def validate_record(record):
    text = record["text"]
    for step in record["steps"]:
        if text[step["char_start"]:step["char_end"]] != step["sentence"]:
            raise ValueError("Sentence offsets do not match text")
        validate_state(step["state_after_debug"])
        refs = {entity["ref"] for entity in record["entities"]}
        for slot in step["entity_slots"]:
            if slot["identity_ref"] not in refs:
                raise ValueError("Unknown identity ref")
            for target in slot["fields"].values():
                if target.get("status") == "value" and target["value_ref"] not in refs:
                    raise ValueError("Unknown state value ref")
        for target in step["event_slot"]["fields"].values():
            if target.get("status") == "value" and target["value_ref"] not in refs:
                raise ValueError("Unknown event value ref")


def family_records(seed, split, family_index, lower, upper, surface_variants, paraphrases):
    spec = SPLIT_SPECS[split]
    family_id = digest([VERSION, seed, split, family_index])[:24]
    family_rng = random.Random(int(digest([seed, split, family_index, "family"]), 16))
    composition = family_rng.choice(spec["compositions"])
    roles = list(PEOPLE) + list(OBJECTS)
    if family_rng.randrange(2):
        roles[0], roles[1] = roles[1], roles[0]
    if family_rng.randrange(2):
        roles[2], roles[3] = roles[3], roles[2]
    target_rooms = family_rng.sample(ROOMS, 2)
    available = [room for room in ROOMS if room != target_rooms[0]]
    base = 4 + len(composition_plan(
        composition, roles[0], roles[1], roles[2], target_rooms[0], available[0], available[1]
    )[1])
    desired_length = choose_story_length(family_rng, base, lower, upper)
    events_by_member = {}
    for member_index, target_room in enumerate(target_rooms):
        member_rng = random.Random(int(digest([seed, split, family_index, member_index, "events"]), 16))
        events_by_member[f"context_{member_index}"] = generate_member_events(
            member_rng, composition, target_room, desired_length, roles
        )

    records = []
    for surface_variant in range(surface_variants):
        surface_rng = random.Random(int(digest(
            [seed, split, family_index, surface_variant, "surfaces"]
        ), 16))
        surfaces = assign_surfaces(surface_rng, spec["vocabulary"])
        for paraphrase in range(paraphrases):
            final_kind = next(iter(events_by_member.values()))[-1]["type"]
            if final_kind == "pickup":
                # The context-only wording stays identical across different source rooms.
                final_template_id = 1
            else:
                final_template_id = int(digest(
                    [seed, split, family_index, surface_variant, paraphrase, "final"]
                ), 16) % len(TEMPLATES[final_kind])
            for member, events in events_by_member.items():
                render_rng = random.Random(int(digest(
                    [seed, split, family_index, member, surface_variant, paraphrase, "render"]
                ), 16))
                records.append(render(
                    events, surfaces, render_rng, split, family_id, member, paraphrase,
                    surface_variant, composition, spec["vocabulary"], final_template_id,
                ))
    return records


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--seed", type=int, default=0)
    defaults = {
        "adapter_train": 5000,
        "probe_train": 1000,
        "validation": 500,
        "test_names": 500,
        "test_compositions": 500,
        "test_combined": 1000,
        "test_combined_long": 500,
    }
    for split, default in defaults.items():
        parser.add_argument(
            f"--{split.replace('_', '-')}-families", dest=f"{split}_families",
            type=int, default=default,
        )
    parser.add_argument("--min-sentences", type=int, default=5)
    parser.add_argument("--max-sentences", type=int, default=15)
    parser.add_argument("--long-min-sentences", type=int, default=20)
    parser.add_argument("--long-max-sentences", type=int, default=30)
    parser.add_argument("--surface-variants", type=int, default=1)
    parser.add_argument("--paraphrases", type=int, default=1)
    args = parser.parse_args(argv)
    counts = {split: getattr(args, f"{split}_families") for split in SPLIT_SPECS}
    if any(count < 0 for count in counts.values()):
        parser.error("Family counts must be nonnegative")
    if args.surface_variants < 1 or args.paraphrases < 1:
        parser.error("Surface variants and paraphrases must be positive")
    for lower, upper in ((args.min_sentences, args.max_sentences),
                         (args.long_min_sentences, args.long_max_sentences)):
        if lower < 5 or lower > upper:
            parser.error("Sentence bounds must satisfy 5 <= min <= max")
    return args, counts


def main(argv=None):
    args, counts = parse_args(argv)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit("Output directory is not empty; choose a fresh directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports = {}
    all_families = set()
    abstract_stories_seen = set()
    for split, family_count in counts.items():
        spec = SPLIT_SPECS[split]
        lower, upper = ((args.long_min_sentences, args.long_max_sentences)
                        if spec["long"] else (args.min_sentences, args.max_sentences))
        path = args.output_dir / f"{split}.jsonl"
        stats = Counter()
        family_ids = set()
        attempts = 0
        with path.open("w", encoding="utf-8") as handle:
            while len(family_ids) < family_count:
                family_index = attempts
                attempts += 1
                if attempts > max(10000, family_count * 100):
                    raise RuntimeError("Not enough distinct abstract stories; increase length bounds")
                records = family_records(
                    args.seed, split, family_index, lower, upper,
                    args.surface_variants, args.paraphrases,
                )
                family_id = records[0]["family_id"]
                if family_id in all_families:
                    raise RuntimeError("Family leaked across splits")
                abstract_ids = {
                    digest([step["event_debug"] for step in record["steps"]])
                    for record in records
                }
                if abstract_ids & abstract_stories_seen:
                    continue
                family_ids.add(family_id)
                all_families.add(family_id)
                abstract_stories_seen.update(abstract_ids)
                paired_finals = defaultdict(set)
                for record in records:
                    validate_record(record)
                    paired_finals[(record["surface_variant"], record["paraphrase"])].add(
                        record["steps"][-1]["sentence"]
                    )
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    stats[record["composition"]] += 1
                    stats["rows"] += 1
                if any(len(finals) != 1 for finals in paired_finals.values()):
                    raise RuntimeError("Counterfactual pair does not share its final sentence")
        reports[split] = {
            "families": len(family_ids),
            "attempts": attempts,
            "rows": stats.pop("rows", 0),
            "composition_rows": dict(stats),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    config = vars(args).copy()
    config.pop("output_dir")
    manifest = {
        "schema_version": VERSION,
        "config": config,
        "splits": reports,
        "split_specs": SPLIT_SPECS,
        "reserved_compositions": {
            "development": DEV_COMPOSITIONS,
            "final_test": TEST_COMPOSITIONS,
        },
        "vocabularies": VOCABULARIES,
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python_version": platform.python_version(),
        "model_input_fields": ["text"],
        "slot_matching": (
            "Treat entity_slots as an unordered set. Predict identity_ref and match predicted "
            "to target slots independently at every boundary; never feed entities or refs to Qwen."
        ),
        "field_statuses": ["value", "known_none", "not_applicable"],
        "abstract_split_policy": "No exact abstract event sequence occurs in two families, even under renaming.",
        "unknown_policy": (
            "Unintroduced state entities are listed in unknown_entity_refs and receive no value loss."
        ),
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "splits": reports}, indent=2))


if __name__ == "__main__":
    main()
