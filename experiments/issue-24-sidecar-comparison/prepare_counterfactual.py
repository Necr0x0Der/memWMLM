#!/usr/bin/env python3
"""Issue #24, plan step 1: counterfactual passages, same-type and nonsense swaps.

Every row keeps its original passage and gets two swapped versions:
  same_type: the answer is replaced by the answer of another question of the same coarse type
             ("London was built in 1583");
  nonsense:  the answer is replaced by the answer of another question from a distant type group
             ("London was built on a crocodile").

Answer type: one of 15 categories assigned by Qwen3-4B from the question and the answer (type_answers.py,
``labels``); ``type_agree`` says whether the label from the answer surface alone agrees. Donors are drawn only
among answers whose two labels agree, from the same split only (train donors for train, eval donors for eval),
so no eval answer surface is seen in training. Nonsense donors come from a different category group.
Insertion and validity follow banks-v2 (issue #6 prepare_banks.py): every occurrence of every original alias is
replaced; the swap is valid only if no original alias is left, the donor does not already occur in the
original passage or question, and the donor shares no alias with the original answer.

Inputs: TriviaQA train/val rows of issue #22 (prepare_trivia_train.py) and the banks-v2 eval rows.
Outputs (--output): train.jsonl, val.jsonl, eval.jsonl, manifest.json. Row format:
  question_id, question, passage, answer_surface, aliases, answer_type, type_agree,
  counterfactual: {same_type|nonsense: {passage, answer_surface, aliases, answer_type, donor_question_id, valid}}

Usage (repo root):
  python experiments/issue-24-sidecar-comparison/prepare_counterfactual.py --output runs/counterfactual/data
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "issue-6-delta-rule-memory"))
from prepare_banks import alias_pattern  # noqa: E402

# Categories of type_answers.py: A person, B place, C organisation/group, D date, E number, F animal/plant,
# G substance/food, H object/building, I creative work, J event, K profession/title, L sport/game,
# M disease/body part, N language/nationality, O other concept.
# Nonsense donors come from a different group: categories inside one group can stand in for each other.
GROUP_OF_TYPE = {"A": "person", "B": "place", "C": "org", "D": "quantity", "E": "quantity", "F": "living",
                 "G": "thing", "H": "thing", "I": "work", "J": "work", "K": "role", "L": "activity",
                 "M": "body", "N": "language", "O": "concept"}
MAX_TRIES = 50


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x]


def answer_span(row: dict) -> tuple[int, int]:
    if "answer_span" in row:
        return tuple(row["answer_span"])
    s = row["passage"].find(row["answer_surface"])
    if s < 0:
        raise ValueError(row["question_id"])
    return s, s + len(row["answer_surface"])


def swap(item: dict, donor: dict) -> dict:
    s, e = item["span"]
    surface = donor["answer_surface"]
    passage = item["passage"][:s] + surface + item["passage"][e:]
    own = [p for p in (alias_pattern(a) for a in sorted(item["aliases"], key=len, reverse=True)) if p]
    for pattern in own:
        passage = pattern.sub(lambda _m: surface, passage)
    donor_patterns = [p for p in (alias_pattern(a) for a in donor["aliases"] + [surface]) if p]
    valid = (
        not any(p.search(passage) for p in own)
        and not any(p.search(item["passage"]) or p.search(item["question"]) for p in donor_patterns)
        and not set(item["aliases"]) & set(donor["aliases"])
    )
    return {"passage": passage, "answer_surface": surface, "aliases": donor["aliases"],
            "answer_type": donor["answer_type"], "donor_question_id": donor["question_id"], "valid": valid}


def pick(item: dict, pool: list[dict], rng: random.Random) -> dict | None:
    """First valid swap from a random donor of the pool (MAX_TRIES draws); the last attempt if none is valid."""
    if not any(d["question_id"] != item["question_id"] for d in pool[:2]):
        return None  # pool empty or only the item itself
    out = None
    for _ in range(MAX_TRIES):
        donor = rng.choice(pool)
        if donor["question_id"] == item["question_id"]:
            continue
        out = swap(item, donor)
        if out["valid"]:
            return out
    return out


def build(rows: list[dict], types: dict, seed: int) -> tuple[list[dict], dict]:
    items = []
    for row in rows:
        span = answer_span(row)
        qid = row["question_id"]
        items.append({"question_id": qid, "question": row["question"], "passage": row["passage"],
                      "answer_surface": row["passage"][span[0]:span[1]], "aliases": row["aliases"], "span": span,
                      "answer_type": types["labels"][qid],
                      "type_agree": types["labels"][qid] == types["labels_answer_only"][qid]})
    by_type, by_group = {}, {}
    for it in items:
        if it["type_agree"]:
            by_type.setdefault(it["answer_type"], []).append(it)
            by_group.setdefault(GROUP_OF_TYPE[it["answer_type"]], []).append(it)
    far = {g: [d for g2, ds in by_group.items() if g2 != g for d in ds] for g in by_group}
    rng = random.Random(seed)
    out, stats = [], Counter()
    for it in items:
        cf = {"same_type": pick(it, by_type.get(it["answer_type"], []), rng),
              "nonsense": pick(it, far[GROUP_OF_TYPE[it["answer_type"]]], rng)}
        for kind, v in cf.items():
            stats[f"{kind}_valid"] += bool(v and v["valid"])
        row = {k: v for k, v in it.items() if k != "span"}
        row["counterfactual"] = cf
        out.append(row)
    stats["rows"] = len(out)
    stats["type_agree"] = sum(it["type_agree"] for it in items)
    stats.update({f"type_{k}": n for k, n in sorted(Counter(it["answer_type"] for it in items).items())})
    return out, dict(stats)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trivia-dir", type=Path, default=Path("runs/record-fidelity-trivia/data"))
    p.add_argument("--banks-dir", type=Path, default=Path("runs/delta-rule/banks-v2"))
    p.add_argument("--types", type=Path, default=Path("runs/counterfactual/answer_types.json"))
    p.add_argument("--seed", type=int, default=20261208)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    types = json.loads(args.types.read_text(encoding="utf-8"))
    splits = {"train": read_jsonl(args.trivia_dir / "train.jsonl"),
              "val": read_jsonl(args.trivia_dir / "val.jsonl"),
              "eval": read_jsonl(args.banks_dir / "eval.jsonl")}
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"issue": 24, "seed": args.seed,
                "types": {"path": str(args.types), "model": types["model"], "revision": types["revision"],
                          "categories": types["categories"],
                          "sha256": hashlib.sha256(args.types.read_bytes()).hexdigest()},
                "sources": {"train/val": str(args.trivia_dir), "eval": str(args.banks_dir / "eval.jsonl")},
                "group_of_type": GROUP_OF_TYPE, "splits": {}}
    for i, (name, rows) in enumerate(splits.items()):
        out, stats = build(rows, types, args.seed + i)
        path = args.output / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
        manifest["splits"][name] = {**stats, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        print(name, json.dumps(stats), flush=True)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
