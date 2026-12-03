#!/usr/bin/env python3
"""EM per cell split by whether the gold passage answers its question on its own.

Uses ``../issue-6-delta-rule-memory/data/passage_support.jsonl`` (labels yes / partial / no from PR #15) and the
results written by ``run_qa.py``. A hit by oracle routing counts even when the gold passage only contains an
answer string; this table shows how much that matters. Prints markdown.

``python3 answerable.py runs/concept-sharded/eval``
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

SUPPORT = Path(__file__).resolve().parent.parent / "issue-6-delta-rule-memory" / "data" / "passage_support.jsonl"
CELLS = ["G", "P.O", "C.OK", "C.K", "P.K", "P.T"]
SIZES = ["M16", "M64", "M256", "M1024", "Mglobal"]


def read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").split("\n") if l] if path.exists() else []


def main() -> None:
    results = Path(sys.argv[1])
    support = {r["question_id"]: r["label"] for r in read(SUPPORT)}
    closed = {r["question_id"]: r for r in read(results / "closed_book.jsonl")}
    for size in SIZES:
        recs = {c: {r["question_id"]: r for r in read(results / "memory" / f"{c}-{size}.jsonl")} for c in CELLS}
        if not recs["P.O"]:
            continue
        print(f"\n### {size}\n\n| gold passage answers the question | n | closed-book | " + " | ".join(CELLS) + " |\n|---|---:|---:|" + "---:|" * len(CELLS))
        pool = [i for i, r in recs["P.O"].items() if size != "Mglobal" or r.get("group") == "dev_in"]
        for label in ("yes", "partial", "no", None):
            ids = [i for i in pool if label is None or support.get(i) == label]
            name = label or "all"
            row = " | ".join(f"{100 * statistics.mean(recs[c][i]['exact_match'] for i in ids):.1f}" for c in CELLS)
            print(f"| {name} | {len(ids)} | {100 * statistics.mean(closed[i]['exact_match'] for i in ids):.1f} | {row} |")


if __name__ == "__main__":
    main()
