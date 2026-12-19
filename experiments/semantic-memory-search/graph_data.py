"""Software/transfer diagnostics with variable groups and unseen relation names.

This is synthetic data, not a substitute for real-text evaluation. Runtime search
never imports this module or uses its domain definitions.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random

from data import apply_gold


DOMAINS = {
    "train": ("crew", "members", "specialty", "equipment", "storage_site"),
    "validation": ("ensemble", "performers", "instrument", "score", "archive"),
    "test": ("collection", "contributors", "research_area", "specimen", "repository"),
}
SIZES = {"train": (2, 3, 5), "validation": (4, 6), "test": (8, 12)}


def make_graph_world(split, family, twin, seed=42, group_size=None):
    rng = random.Random(seed + family)
    n = group_size or SIZES[split][family % len(SIZES[split])]
    if n < 2:
        raise ValueError("group size must be >=2")
    tag = f"{split}-{family}"
    domain, membership, property_name, link, destination = DOMAINS[split]
    group = f"{domain}-{tag}"
    people = [f"Person{i}-{tag}" for i in range(n)]
    other = f"Newcomer-{tag}"
    value_a, value_b = f"TypeA-{tag}", f"TypeB-{tag}"
    target_property = [value_a if i % 2 == 0 else value_b for i in range(n)]
    rng.shuffle(target_property)
    episodes, queries, state = [], [], {}

    def add(text, facts):
        writes = [{"entity": e, "relation": r, "span": v, "op": "set", "observation": text, "aliases": []}
                  for e, r, v in facts]
        episode = {"id": len(episodes) + 1, "text": text, "writes": writes}
        episodes.append(episode)
        apply_gold(state, writes, episode["id"])

    def ask(text, addresses, target, kind, fmt="text", pair=None, people_count=None):
        records = [state[k] for k in addresses if k in state]
        queries.append({"id": f"{tag}-{twin}-q{len(queries)}", "prefix": len(episodes),
                        "question": text, "addresses": [list(k) for k in addresses],
                        "answer": json.dumps(target) if fmt == "list" else str(target),
                        "answer_format": fmt, "kind": kind, "group": pair,
                        "group_size": people_count if people_count is not None else n,
                        "support_sets": [r["supports"] for r in records],
                        "sources": sorted({s for r in records for s in r["sources"]})})

    def group_questions(members, phase):
        roster_key = (group, membership)
        addresses = [roster_key] + [(p, property_name) for p in members]
        matching = [p for p in members if state[(p, property_name)]["value"] == value_a]
        ask(f"Who are all the current {membership} of {group}?", [roster_key], members,
            "group_members", "list", people_count=len(members))
        ask(f"How many {membership} does {group} currently have?", [roster_key], len(members),
            "group_size", people_count=len(members))
        ask(f"Which {membership} of {group} have {property_name} {value_a}?", addresses, matching,
            "group_filter", "list", people_count=len(members))
        ask(f"How many {membership} of {group} have {property_name} {value_a}?", addresses, len(matching),
            "group_count", people_count=len(members))
        distinct = {state[(p, property_name)]["value"] for p in members}
        ask(f"Do all {membership} of {group} have the same {property_name}?", addresses,
            "Yes" if len(distinct) == 1 else "No", "group_compare", people_count=len(members))
        pair = f"{tag}-{twin}-{phase}"
        ask(f"What is {people[0]}'s {property_name}?", [(people[0], property_name)],
            state[(people[0], property_name)]["value"], "changed", pair=pair)
        ask(f"What is {people[1]}'s {property_name}?", [(people[1], property_name)],
            state[(people[1], property_name)]["value"], "untouched", pair=pair)

    roster = ", ".join(people)
    add(f"The complete current {membership} list of {group} is: {roster}.", [(group, membership, roster)])
    for i, person in enumerate(people):
        obj, place = f"Object{i}-{tag}", f"Place{i}-{tag}"
        add(f"{person}'s {property_name} is {target_property[i]}; their {link} is {obj}.",
            [(person, property_name, target_property[i]), (person, link, obj)])
        add(f"The {destination} of {obj} is {place}.", [(obj, destination, place)])
    group_questions(people, "before")
    for person in (people[0], people[-1]):
        obj = state[(person, link)]["value"]
        ask(f"What is the {destination} of {person}'s {link}?", [(person, link), (obj, destination)],
            state[(obj, destination)]["value"], "link_following")
    # A single fact changes between twins; other people and links must remain intact.
    changed = value_b if twin else value_a
    add(f"{people[0]}'s {property_name} is now {changed}.", [(people[0], property_name, changed)])
    group_questions(people, "updated")
    add(f"{other}'s {property_name} is {value_a}.", [(other, property_name, value_a)])
    revised = people[1:] + [other]
    roster = ", ".join(revised)
    add(f"The complete {membership} list of {group} has been replaced. It is now: {roster}.",
        [(group, membership, roster)])
    group_questions(revised, "delayed")
    # A new group with only a partial list: no full membership fact is supplied.
    partial_group = f"partial-{group}"
    known = ", ".join(people[:2])
    add(f"Some known {membership} of {partial_group} are {known}. The complete list is unknown.",
        [(partial_group, f"known_{membership}", known)])
    ask(f"How many {membership} does {partial_group} have in total?", [(partial_group, membership)],
        "Unknown", "incomplete_group")
    ask(f"What is the {property_name} of Unreported-{tag}?", [(f"Unreported-{tag}", property_name)],
        "Unknown", "unknown")
    return {"schema": "semantic-graph-v1", "has_annotations": True, "id": f"{tag}-{twin}",
            "family": tag, "split": split, "episodes": episodes, "queries": queries}


def prepare_graph(output, train=30, validation=10, test=10, seed=42):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"schema": "semantic-graph-v1", "seed": seed, "domains": DOMAINS, "group_sizes": SIZES, "files": {}}
    for split, count in (("train", train), ("validation", validation), ("test", test)):
        rows = [make_graph_world(split, i, twin, seed) for i in range(count) for twin in (0, 1)]
        raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
        (output / f"{split}.jsonl").write_bytes(raw)
        manifest["files"][split] = {"sha256": hashlib.sha256(raw).hexdigest(), "worlds": len(rows),
                                    "families": count, "questions": sum(len(w["queries"]) for w in rows)}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    for name, default in (("train", 30), ("validation", 10), ("test", 10), ("seed", 42)):
        p.add_argument("--" + name, type=int, default=default)
    prepare_graph(**vars(p.parse_args()))
