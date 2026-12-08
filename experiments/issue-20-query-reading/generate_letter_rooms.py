#!/usr/bin/env python3
"""Generate paired issue-20 stories whose three rooms are Room A/B/C."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import re
from pathlib import Path

ISSUE20_GENERATOR = (Path(__file__).resolve().parents[1]
                     / "issue-20-content-supervision" / "generate_dataset.py")
ROOM_LABELS = ("Room A", "Room B", "Room C")
SCHEMA = "issue-20-query-reading-v2"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_source_generator():
    spec = importlib.util.spec_from_file_location("issue20_story_generator", ISSUE20_GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.VOCABULARIES["dev"] = {
        **module.VOCABULARIES["dev"], "rooms": ROOM_LABELS,
    }
    # The source templates say "the {room}" for ordinary room names. With
    # labels, the natural form is "Room A", without an article.
    module.TEMPLATES = {
        kind: tuple((re.sub(r"\bthe (?=\{(?:to|room|from_room)\})", "", template),
                     explicit) for template, explicit in variants)
        for kind, variants in module.TEMPLATES.items()
    }
    return module


def generate(pairs: int, seed: int) -> list[dict]:
    generator = load_source_generator()
    records = []
    original_events = generator.generate_member_events
    for family_index in range(pairs):
        # Inspect the simulator's paired target rooms before rendering. Then
        # add the same unrelated movement sequence to both members. The giver
        # no longer holds the queried object after the transfer, so these
        # movements change the last-mentioned rooms without changing its room.
        preliminary = generator.family_records(seed, "validation", family_index,
                                               9, 15, 1, 1)
        target_rooms = [record["steps"][-1]["event_debug"]["room"]
                        for record in preliminary]
        other_room = next(room for room in generator.ROOMS
                          if room not in target_rooms)
        postlude_rng = random.Random(int(generator.digest(
            [SCHEMA, seed, family_index, "postlude"]), 16))
        destinations = [other_room]
        for _ in range(postlude_rng.choice((1, 2, 3))):
            destinations.append(postlude_rng.choice([
                room for room in generator.ROOMS if room != destinations[-1]
            ]))

        def events_with_postlude(rng, composition, target_room, desired_length, roles):
            events = original_events(rng, composition, target_room,
                                     desired_length, roles)
            current_room = target_room
            for destination in destinations:
                events.append(generator.move(roles[0], current_room, destination))
                current_room = destination
            return events

        generator.generate_member_events = events_with_postlude
        try:
            family = generator.family_records(seed, "validation", family_index,
                                              9, 15, 1, 1)
        finally:
            generator.generate_member_events = original_events
        if len(family) != 2 or family[0]["steps"][-1]["sentence"] != family[1]["steps"][-1]["sentence"]:
            raise ValueError(f"Invalid counterfactual family {family_index}")
        for record in family:
            generator.validate_record(record)
            rooms = [entity["surface"] for entity in record["entities"]
                     if entity["kind"] == "room"]
            if not set(rooms) <= set(ROOM_LABELS):
                raise ValueError("An unexpected room name was generated")
            record["schema_version"] = SCHEMA
        records.extend(family)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("datasets/issue-20-query-reading"))
    parser.add_argument("--pairs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Output directory is not empty")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = generate(args.pairs, args.seed)
    data_path = args.output_dir / "data.jsonl"
    with data_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    manifest = {
        "schema_version": SCHEMA,
        "seed": args.seed, "pairs": args.pairs, "rows": len(records),
        "room_labels": ROOM_LABELS,
        "source_generator_sha256": sha256(ISSUE20_GENERATOR),
        "generator_sha256": sha256(Path(__file__)),
        "data_sha256": sha256(data_path),
        "split": "validation", "composition": "actor_detour_transfer",
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.pairs} pairs to {data_path}")


if __name__ == "__main__":
    main()
