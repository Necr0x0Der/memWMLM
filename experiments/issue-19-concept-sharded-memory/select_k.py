#!/usr/bin/env python3
"""Choose k on the calibration corpus (C.K exact match) and write the frozen choices file.

Reads ``<dir>/memory/C.K-M1024.jsonl`` of each ``--runs k=dir`` argument (run_qa.py ``--split calibration``),
picks the k with the highest EM (ties: smaller k) and writes ``choices.json`` together with the Stage 0
selection, so that every later evaluation run reads one pre-declared file.
"""

import argparse
import json
import statistics
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage0", type=Path, required=True)
    p.add_argument("--runs", nargs="+", required=True, help="k=results_dir")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    stage0 = json.loads(args.stage0.read_text())
    ems = {}
    for item in args.runs:
        k, d = item.split("=")
        rows = [json.loads(l) for l in (Path(d) / "memory" / "C.K-M1024.jsonl").read_text(encoding="utf-8").split("\n") if l]
        ems[int(k)] = 100 * statistics.mean(r["exact_match"] for r in rows)
    best = max(sorted(ems), key=lambda k: (ems[k], -k))
    choices = {**stage0["chosen"], "k": best, "stage0_rule": stage0["rule"], "calibration_em_by_k": ems,
               "stage0_file": str(args.stage0)}
    args.output.write_text(json.dumps(choices, indent=2) + "\n")
    print(json.dumps(choices, indent=2))


if __name__ == "__main__":
    main()
