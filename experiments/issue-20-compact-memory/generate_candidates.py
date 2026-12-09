#!/usr/bin/env python3
"""Generate room histories for screening before compact-memory experiments."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import re
from pathlib import Path

SOURCE_GENERATOR = (Path(__file__).resolve().parents[1]
                    / "issue-20-content-supervision" / "generate_dataset.py")
SCHEMA = "issue-20-compact-memory-candidates-v1"
ROOM_RE = re.compile(r"(?<!\w)(?:attic|cellar|pantry|workshop)(?!\w)", re.IGNORECASE)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_generator():
    spec = importlib.util.spec_from_file_location("issue20_story_source", SOURCE_GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def annotate(record: dict) -> dict:
    entities = {entity["ref"]: entity for entity in record["entities"]}
    transfer = next(step for step in reversed(record["steps"])
                    if step["event_slot"]["type"] == "give")
    fields = transfer["event_slot"]["fields"]
    target_ref = fields["object"]["value_ref"]
    giver_ref = fields["actor"]["value_ref"]
    recipient_ref = fields["recipient"]["value_ref"]
    final_slots = {slot["identity_ref"]: slot for slot in record["steps"][-1]["entity_slots"]}
    query_refs = [target_ref]
    query_refs += [entity["ref"] for entity in record["entities"]
                   if entity["kind"] == "object" and entity["ref"] != target_ref]
    query_refs += [recipient_ref, giver_ref]
    if len(query_refs) != 4 or len(set(query_refs)) != 4:
        raise ValueError("Expected target, distractor, recipient, and giver")
    questions = []
    for ref in query_refs:
        entity = entities[ref]
        room_ref = final_slots[ref]["fields"]["room"]["value_ref"]
        questions.append({
            "entity": entity["surface"], "kind": entity["kind"],
            "role": ("transferred_object" if ref == target_ref else
                     "recipient" if ref == recipient_ref else
                     "giver" if ref == giver_ref else "other_object"),
            "question": (f"Which room is {entity['surface']} in now?" if entity["kind"] == "person"
                         else f"Which room is the {entity['surface']} in now?"),
            "answer": entities[room_ref]["surface"],
        })
    mentions = ROOM_RE.findall(record["text"])
    if not mentions:
        raise ValueError("No room name in story")
    record["questions"] = questions
    record["last_named_room"] = mentions[-1].lower()
    record["schema_version"] = SCHEMA
    if questions[0]["answer"].casefold() == record["last_named_room"].casefold():
        raise ValueError("Last named room reveals the transferred object's room")
    return record


def generate(pairs: int, seed: int) -> tuple[list[dict], int]:
    source = source_generator()
    original_events = source.generate_member_events
    records = []
    seen_abstract = set()
    attempts = 0
    while len(records) < 2 * pairs:
        family_index = attempts
        attempts += 1
        if attempts > max(10000, pairs * 100):
            raise RuntimeError("Not enough distinct candidate families")
        preliminary = source.family_records(seed, "validation", family_index,
                                            9, 15, 1, 1)
        abstract = tuple(sorted(source.digest([
            step["event_debug"] for step in record["steps"]
        ]) for record in preliminary))
        if abstract in seen_abstract:
            continue
        targets = {record["steps"][-1]["event_debug"]["room"]
                   for record in preliminary}
        if len(targets) != 2:
            raise ValueError("Pair lacks counterfactual target rooms")
        third_room = next(room for room in source.ROOMS if room not in targets)
        rng = random.Random(int(source.digest([SCHEMA, seed, family_index, "postlude"]), 16))
        # The giver no longer holds the transferred object. End with the
        # third room in both histories, but vary preceding route and length.
        destinations = [third_room]
        for _ in range(rng.randint(0, 2)):
            destinations.append(rng.choice([room for room in source.ROOMS
                                            if room != destinations[-1]]))
        destinations.append(rng.choice([room for room in source.ROOMS
                                        if room in targets and room != destinations[-1]]))
        destinations.append(third_room)

        def events_with_postlude(event_rng, composition, target_room,
                                desired_length, roles):
            events = original_events(event_rng, composition, target_room,
                                     desired_length, roles)
            current = target_room
            for destination in destinations:
                events.append(source.move(roles[0], current, destination))
                current = destination
            return events

        source.generate_member_events = events_with_postlude
        try:
            family = source.family_records(seed, "validation", family_index,
                                           9, 15, 1, 1)
        finally:
            source.generate_member_events = original_events
        if len(family) != 2 or family[0]["steps"][-1]["sentence"] != family[1]["steps"][-1]["sentence"]:
            raise ValueError("Pair does not share its last sentence")
        for record in family:
            source.validate_record(record)
            annotate(record)
        if family[0]["questions"][0]["answer"] == family[1]["questions"][0]["answer"]:
            raise ValueError("Counterfactual pair has one answer")
        if family[0]["last_named_room"] != family[1]["last_named_room"]:
            raise ValueError("Pair ends in different rooms")
        records.extend(family)
        seen_abstract.add(abstract)
    return records, attempts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("datasets/issue-20-compact-memory-candidates"))
    parser.add_argument("--pairs", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=271828)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Output directory is not empty")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records, attempts = generate(args.pairs, args.seed)
    data_path = args.output_dir / "data.jsonl"
    with data_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    manifest = {
        "schema_version": SCHEMA, "seed": args.seed, "pairs": args.pairs,
        "attempts": attempts, "rows": len(records),
        "data_sha256": sha256(data_path),
        "generator_sha256": sha256(Path(__file__)),
        "source_generator_sha256": sha256(SOURCE_GENERATOR),
        "split": "validation", "composition": "actor_detour_transfer",
        "room_labels": "natural names from the original validation vocabulary",
        "questions_per_story": 4,
        "screening_status": "not screened with Qwen",
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {args.pairs} candidate pairs to {data_path}")


if __name__ == "__main__":
    main()
