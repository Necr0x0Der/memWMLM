"""Issue #16 stage 2: freeze a custom train/validation/test split of the 500 LongMemEval oracle questions.

Connected questions stay in one partition. Two questions are connected when
(a) their ids share a stem: ``_abs`` stripped and the last hex character dropped
    (``gpt4_e061b84f`` / ``gpt4_e061b84g``, ``0862e8bf`` / ``0862e8bf_abs``), or
(b) any of their sessions has identical text.
Groups are assigned per stratum (question type; a group that contains an
abstention question forms the stratum "abstention-group") in a seeded shuffled order, filling test to 20%,
then validation to 20%, the rest to train. Output: ``split_v1.json`` next to
this file (question ids only; no gold answers) with counts and hashes.

Usage: .venv/bin/python experiments/issue-16-sequential-memory/make_split.py
"""

from __future__ import annotations

import collections
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ORACLE = ROOT / "runs/issue-16/longmemeval_oracle.json"
OUT = Path(__file__).with_name("split_v1.json")
SEED = 20261207
FRACTIONS = {"test": 0.2, "validation": 0.2}  # remainder → train


def stem(qid: str) -> str:
    return qid.replace("_abs", "")[:-1]


def main() -> None:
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
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "partitions"}, indent=1))
    print("sha256", hashlib.sha256(OUT.read_bytes()).hexdigest(), OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
