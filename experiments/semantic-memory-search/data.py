"""Deterministic streams. Gold fields are supervision/scoring, never parser input."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

RELATIONS = ("employer", "city", "role")


def key(entity, relation):
    return (entity, relation)


def apply_gold(state, operations, episode):
    for op in operations:
        address = key(op["entity"], op["relation"])
        if op["op"] == "confirm":
            if address in state:
                # Another valid evidence path; scoring must not demand the first mention.
                state[address] = {**state[address], "supports": state[address]["supports"] + [[episode]]}
            continue
        if op["op"] == "copy":
            source = state.get(tuple(op["from"]))
            if source is not None:
                state[address] = {**source, "sources": sorted(set(source["sources"] + [episode])),
                                  "supports": [sorted(set(path + [episode])) for path in source["supports"]]}
        else:
            state[address] = {"value": op["span"], "observation": op["observation"],
                              "span": op["span"], "sources": [episode], "supports": [[episode]],
                              "writer_entity": op["entity"], "writer_relation": op["relation"]}


def gold_at(world, prefix):
    state = {}
    for episode in world["episodes"][:prefix]:
        apply_gold(state, episode["writes"], episode["id"])
    return state


def make_world(split, family, twin, seed, distractors=12):
    rng = random.Random(seed + family * 101)
    tag = f"{split}{family}"
    a, b, c = [f"{n}-{tag}" for n in ("Ivan", "Anna", "Boris")]
    companies = [f"{n}-{tag}" for n in ("Alfa", "Beta", "Gamma")]
    rng.shuffle(companies)
    first, other, third = companies
    city, role = f"Vela-{tag}", f"auditor-{tag}"
    episodes, queries, state = [], [], {}

    def add(text, facts=()):
        ops = []
        for f in facts:
            entity, relation, op, value = f
            row = {"entity": entity, "relation": relation, "op": op,
                   "aliases": [], "observation": text}
            if op == "copy":
                row["from"] = list(value)
            else:
                row["span"] = value
            ops.append(row)
        episode = {"id": len(episodes) + 1, "text": text, "writes": ops}
        episodes.append(episode)
        apply_gold(state, ops, episode["id"])

    def ask(text, addresses, kind, group=None, target=None):
        entries = [state.get(tuple(x)) for x in addresses]
        if target is None:
            target = "Unknown" if any(x is None for x in entries) else (
                ("Yes" if entries[0]["value"] == entries[1]["value"] else "No")
                if kind == "same" else entries[0]["value"])
        queries.append({"id": f"{split}-{family}-{twin}-q{len(queries)}", "prefix": len(episodes),
                        "question": text, "addresses": [list(x) for x in addresses],
                        "answer": target, "kind": kind, "group": group,
                        "support_sets": [x["supports"] for x in entries if x],
                        "sources": sorted({s for x in entries if x for s in x["sources"]})})

    def questions(stage):
        group = f"{split}-{family}-{twin}-{stage}"
        ask(f"Which company employs {a} now?", [(a, "employer")], "untouched", group)
        ask(f"Who is {b}'s current employer?", [(b, "employer")], "changed", group)
        ask(f"Do {a} and {b} currently work for the same company?",
            [(a, "employer"), (b, "employer")], "same")
        ask(f"What city does {c} live in?", [(c, "city")], "unknown")
        ask(f"What city does {a} live in?", [(a, "city")], "city")

    add(f"{a} works at {first} and lives in {city}.",
        [(a, "employer", "set", first), (a, "city", "set", city)])
    add(f"{b} is employed by {other} as an {role}.",
        [(b, "employer", "set", other), (b, "role", "set", role)])
    add(f"{c} works at {third}.", [(c, "employer", "set", third)])
    questions("before")
    add(f"{b} is thinking about joining {first}, but has not changed jobs.")
    questions("plan")
    add(f"{b} still works at {other}.", [(b, "employer", "confirm", other)])
    # Counterfactual worlds differ at one update; siblings remain in one split.
    if twin:
        add(f"{b} left the old job and now works at {third}.", [(b, "employer", "set", third)])
    else:
        add(f"{b} has now joined {a}'s employer.", [(b, "employer", "copy", (a, "employer"))])
    questions("updated")
    add(f"{b} is also known as Annie-{tag}. She now has the role of coordinator-{tag}.",
        [(b, "role", "set", f"coordinator-{tag}")])
    episodes[-1]["writes"][0]["aliases"] = [f"Annie-{tag}"]
    ask(f"What is Annie-{tag}'s job role?", [(b, "role")], "alias")
    add(f"She lives in Mira-{tag}.", [(b, "city", "set", f"Mira-{tag}")])
    ask(f"Which city is {b}'s home?", [(b, "city")], "pronoun")
    for i in range(distractors):
        if i % 3 == 0:
            add(f"{a} confirms working at {first}.", [(a, "employer", "confirm", first)])
        elif i % 3 == 1:
            person, employer = f"Visitor{i}-{tag}", f"Firm{i}-{tag}"
            add(f"{person} works at {employer}.", [(person, "employer", "set", employer)])
        else:
            add(f"The team held meeting number {i} and discussed the weather.")
    questions("delayed")
    return {"schema": "semantic-search-v1", "split": split,
            "family": f"{split}-{family}", "id": f"{split}-{family}-{twin}",
            "episodes": episodes, "queries": queries}


def read_worlds(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def prepare(output, train=100, validation=20, test=40, seed=42, distractors=12):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"schema": "semantic-search-v1", "seed": seed, "distractors": distractors, "files": {}}
    for split, count in (("train", train), ("validation", validation), ("test", test)):
        rows = [make_world(split, i, twin, seed, distractors) for i in range(count) for twin in (0, 1)]
        raw = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows).encode()
        (output / f"{split}.jsonl").write_bytes(raw)
        manifest["files"][split] = {"sha256": hashlib.sha256(raw).hexdigest(), "worlds": len(rows),
                                    "families": count, "questions": sum(len(x["queries"]) for x in rows)}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    for name, default in (("train", 100), ("validation", 20), ("test", 40), ("seed", 42), ("distractors", 12)):
        p.add_argument("--" + name, type=int, default=default)
    prepare(**vars(p.parse_args()))
