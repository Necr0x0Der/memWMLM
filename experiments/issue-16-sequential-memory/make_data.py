#!/usr/bin/env python3
"""Issue #16 stage 2: the two committed data files, split_v1.json and train_targets_v1.json.

    .venv/bin/python experiments/issue-16-sequential-memory/make_data.py split     # -> split_v1.json
    .venv/bin/python experiments/issue-16-sequential-memory/make_data.py targets   # -> train_targets_v1.json

Part 1, ``split``. Freeze a custom train/validation/test split of the 500 LongMemEval oracle questions.

Connected questions stay in one partition. Two questions are connected when
(a) their ids share a stem: ``_abs`` stripped and the last hex character dropped
    (``gpt4_e061b84f`` / ``gpt4_e061b84g``, ``0862e8bf`` / ``0862e8bf_abs``), or
(b) any of their sessions has identical text.
Groups are assigned per stratum (question type; a group that contains an
abstention question forms the stratum "abstention-group") in a seeded shuffled order, filling test to 20%,
then validation to 20%, the rest to train. Output: ``split_v1.json`` next to
this file (question ids only; no gold answers) with counts and hashes.

Part 2, ``targets``. Data check D fix: answer targets in the model's own output format.

The first LoRA control (README "Stage 2", data check D) was trained on the gold strings (median two
words, with a leading space after the assistant prefix) and lost 20 points against the untrained
model; its validation accuracy never reached the untrained model's at any checkpoint. The targets
here are full answers of the kind the model produces itself, with content verified by the judge:

  1. the untrained Qwen3-1.7B's own stage-0 full-context answer, when judged correct;
  2. otherwise the Qwen3-4B's stage-0 answer, when judged correct;
  3. otherwise the question is dropped from the answer loss (it stays in the split).

An answer that hit the 256-token generation limit ("finished": false, mostly preference questions)
is kept as a target without the end-of-sequence label, so the model learns its content but is not
taught to stop mid-sentence. Only train-partition questions are used, so nothing from validation or
test enters the targets.
Writes ``train_targets_v1.json`` next to this script.

Merged on 2026-12-14 from ``make_split.py`` and ``make_targets.py`` with their code unchanged (each former
``main()`` is one function; their two ``OUT`` constants are named ``SPLIT_OUT`` and ``TARGETS_OUT``). Both
subcommands were checked to rewrite the committed files byte for byte.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

from run_generation import sha256
from common import ROOT, SPLIT, load_jsonl

ORACLE = ROOT / "runs/issue-16/longmemeval_oracle.json"
SPLIT_OUT = Path(__file__).with_name("split_v1.json")
SEED = 20261207
FRACTIONS = {"test": 0.2, "validation": 0.2}  # remainder → train
RUNS = ROOT / "runs/issue-16"
TARGETS_OUT = Path(__file__).with_name("train_targets_v1.json")


def stem(qid: str) -> str:
    return qid.replace("_abs", "")[:-1]


def make_split() -> None:
    """Write split_v1.json (module docstring, part 1)."""
    raw = ORACLE.read_bytes()
    data = json.loads(raw)
    by_id = {d["question_id"]: d for d in data}
    parent = {q: q for q in by_id}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        parent[find(a)] = find(b)

    seen_stem: dict[str, str] = {}
    seen_text: dict[str, str] = {}
    for d in data:
        q = d["question_id"]
        s = stem(q)
        if s in seen_stem:
            union(q, seen_stem[s])
        seen_stem.setdefault(s, q)
        for session in d["haystack_sessions"]:
            h = hashlib.sha1(json.dumps(session, sort_keys=True).encode()).hexdigest()
            if h in seen_text:
                union(q, seen_text[h])
            seen_text.setdefault(h, q)

    groups: dict[str, list[str]] = collections.defaultdict(list)
    for q in by_id:
        groups[find(q)].append(q)
    for g in groups.values():
        g.sort()

    def stratum(group: list[str]) -> str:
        if any(q.endswith("_abs") for q in group):
            return "abstention-group"  # a base question with its abstention variant
        return by_id[group[0]]["question_type"]

    by_stratum: dict[str, list[list[str]]] = collections.defaultdict(list)
    for key in sorted(groups):
        by_stratum[stratum(groups[key])].append(groups[key])

    rng = random.Random(SEED)
    split: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
    for name in sorted(by_stratum):
        gs = by_stratum[name]
        rng.shuffle(gs)
        total = sum(len(g) for g in gs)
        targets = {p: round(f * total) for p, f in FRACTIONS.items()}
        counts = {p: 0 for p in FRACTIONS}
        for g in gs:
            placed = False
            for p in ("test", "validation"):
                if counts[p] + len(g) <= targets[p]:
                    split[p].extend(g)
                    counts[p] += len(g)
                    placed = True
                    break
            if not placed:
                split["train"].extend(g)
    for p in split:
        split[p].sort()

    def counts_of(ids: list[str]) -> dict:
        c = collections.Counter(by_id[q]["question_type"] for q in ids)
        c["abstention (_abs, included above)"] = sum(q.endswith("_abs") for q in ids)
        c["sessions"] = sum(len(by_id[q]["haystack_sessions"]) for q in ids)
        return dict(sorted(c.items()))

    out = {
        "issue": 16,
        "stage": 2,
        "source": {"file": str(ORACLE.relative_to(ROOT)), "sha256": hashlib.sha256(raw).hexdigest(), "questions": len(data)},
        "seed": SEED,
        "fractions": {**FRACTIONS, "train": round(1 - sum(FRACTIONS.values()), 2)},
        "grouping": "id stem (strip _abs, drop last character) ∪ identical session text",
        "groups": len(groups),
        "group_sizes": dict(sorted(collections.Counter(len(g) for g in groups.values()).items())),
        "counts": {p: {"questions": len(ids), **counts_of(ids)} for p, ids in split.items()},
        "partitions": split,
    }
    SPLIT_OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "partitions"}, indent=1))
    print("sha256", hashlib.sha256(SPLIT_OUT.read_bytes()).hexdigest(), SPLIT_OUT.relative_to(ROOT))


def make_targets() -> None:
    """Write train_targets_v1.json (module docstring, part 2)."""
    train_ids = json.loads(SPLIT.read_text())["partitions"]["train"]
    sources = {}
    for model in ("Qwen3-1.7B", "Qwen3-4B"):
        gen = {r["question_id"]: r for r in load_jsonl(RUNS / f"gen-{model}-plain.jsonl")}
        lab = {j["question_id"]: bool(j["label"]) for j in load_jsonl(RUNS / f"judgments-{model}-plain.jsonl")}
        sources[model] = (gen, lab)
    targets, counts = {}, {"Qwen3-1.7B": 0, "Qwen3-4B": 0, "dropped": 0, "unfinished_kept": 0}
    for qid in sorted(train_ids):
        chosen = None
        for model, (gen, lab) in sources.items():
            r = gen[qid]
            if lab.get(qid) and r["hypothesis"].strip():
                chosen = (model, r["hypothesis"].strip(), bool(r["finished"]))
                break
        if chosen is None:
            counts["dropped"] += 1
            continue
        counts[chosen[0]] += 1
        counts["unfinished_kept"] += not chosen[2]
        targets[qid] = {"source": chosen[0], "target": chosen[1], "finished": chosen[2]}
    out = {"split": SPLIT.name, "split_sha256": sha256(SPLIT), "partition": "train",
           "inputs": {f"gen-{m}-plain.jsonl": sha256(RUNS / f"gen-{m}-plain.jsonl") for m in sources},
           "rule": "1.7B own answer if judged correct, else 4B answer if judged correct, else dropped; "
                   "unfinished answers kept without the EOS label",
           "counts": counts, "targets": targets}
    TARGETS_OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(counts, "->", TARGETS_OUT.name, sha256(TARGETS_OUT))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("split", "targets"))
    {"split": make_split, "targets": make_targets}[p.parse_args().what]()


if __name__ == "__main__":
    main()
