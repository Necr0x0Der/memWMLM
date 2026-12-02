#!/usr/bin/env python3
"""EM per cell and the key differences for several seeds (reader retrained and layouts re-drawn per seed).

``python3 seeds.py runs/concept-sharded/eval runs/concept-sharded/eval-s1 runs/concept-sharded/eval-s2``
(the first directory is seed 0). Prints one table per size; differences are per seed (EM points, same questions).
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

CELLS = ["G", "C.O", "C.OK", "C.K", "C.T", "R.O", "R.OK", "R.K", "P.O", "P.K", "P.T"]
DIFFS = [("R.OK - G", "R.OK", "G"), ("C.OK - R.OK", "C.OK", "R.OK"), ("P.O - C.OK", "P.O", "C.OK"),
         ("C.K - C.OK", "C.K", "C.OK"), ("C.K - P.T", "C.K", "P.T"), ("C.K - G", "C.K", "G"), ("P.K - C.K", "P.K", "C.K")]


def load(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    return {r["question_id"]: r["exact_match"] for r in (json.loads(l) for l in path.read_text(encoding="utf-8").split("\n") if l)
            if r.get("group") in (None, "dev_in") or "bank" in r.get("instance", "")}


def main() -> None:
    dirs = [Path(a) for a in sys.argv[1:]]
    for size in ("M64", "M1024", "Mglobal"):
        table = {}
        for d in dirs:
            table[d] = {c: load(d / "memory" / f"{c}-{size}.jsonl") for c in CELLS}
        if not any(table[dirs[0]].values()):
            continue
        print(f"\n### {size}\n\n| cell | " + " | ".join(f"seed {i}" for i in range(len(dirs))) + " | mean |\n|---|" + "---:|" * (len(dirs) + 1))
        for c in CELLS:
            ems = [100 * statistics.mean(table[d][c].values()) if table[d][c] else None for d in dirs]
            got = [e for e in ems if e is not None]
            print(f"| {c} | " + " | ".join("-" if e is None else f"{e:.1f}" for e in ems) + f" | {statistics.mean(got):.1f} |" if got else f"| {c} | n/a |")
        print("\n| difference | " + " | ".join(f"seed {i}" for i in range(len(dirs))) + " | mean |\n|---|" + "---:|" * (len(dirs) + 1))
        for name, a, b in DIFFS:
            vals = []
            for d in dirs:
                ra, rb = table[d][a], table[d][b]
                ids = [i for i in ra if i in rb]
                vals.append(100 * statistics.mean(ra[i] - rb[i] for i in ids) if ids else None)
            got = [v for v in vals if v is not None]
            if got:
                print(f"| {name} | " + " | ".join("-" if v is None else f"{v:+.1f}" for v in vals) + f" | {statistics.mean(got):+.1f} |")


if __name__ == "__main__":
    main()
