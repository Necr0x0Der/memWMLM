#!/usr/bin/env python3
"""Summarize paired query-token swaps by block and position from question end."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def summarize(output_dir: Path, bootstrap_draws: int = 2000,
              subset: str = "all") -> list[dict]:
    if subset not in ("all", "both_clean"):
        raise ValueError(f"Unknown subset: {subset}")
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    paths = sorted((output_dir / "pairs").glob("*.json"))
    if len(paths) != manifest["pairs"]:
        raise ValueError(
            f"Expected {manifest['pairs']} completed pairs, found {len(paths)}. "
            "Run evaluate_query_token_swaps.py without --baseline-only and "
            "wait for it to finish before summarizing."
        )
    # Each family contributes one mean of its two swap directions to a cell.
    cells: dict[tuple, dict[str, list[tuple[float, float, bool, bool]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for path in paths:
        pair = json.loads(path.read_text(encoding="utf-8"))
        if subset == "both_clean" and not all(
            direction["clean_correct"] for direction in pair["directions"].values()
        ):
            continue
        family = pair["family_id"]
        for direction in pair["directions"].values():
            by_point = defaultdict(dict)
            for row in direction["rows"]:
                point = (row["layer"], row["position_type"],
                         row["question_position_from_end"])
                by_point[point][row["source"]] = row
            for point, variants in by_point.items():
                donor, own = variants["donor"], variants["self"]
                clean = direction["clean_correct"]
                flipped = clean and donor["donor_top"]
                # The donor and self conditions are scored in the same patch
                # batch. Their paired difference removes batch-shape numerical
                # shifts that affect both relative to the clean single run.
                cells[point][family].append((
                    own["target_minus_donor"] - donor["target_minus_donor"],
                    abs(own["effect"]), clean, flipped,
                ))
    if not cells:
        raise ValueError(f"No results in the {subset} subset")
    rng = np.random.default_rng(202620)
    rows = []
    for (layer, position_type, from_end), family_map in sorted(
        cells.items(), key=lambda item: (item[0][0], item[0][1],
                                       -1 if item[0][2] is None else item[0][2])
    ):
        family_means = np.array([
            np.mean([direction[0] for direction in directions])
            for directions in family_map.values()
        ], dtype=np.float64)
        family_self = np.array([
            np.mean([direction[1] for direction in directions])
            for directions in family_map.values()
        ], dtype=np.float64)
        if bootstrap_draws:
            draws = rng.integers(0, len(family_means),
                                 size=(bootstrap_draws, len(family_means)))
            interval = np.quantile(family_means[draws].mean(axis=1), [0.025, 0.975])
        else:
            interval = (float("nan"), float("nan"))
        directions = [value for values in family_map.values() for value in values]
        rows.append({
            "layer_zero_based": layer,
            "position_type": position_type,
            "question_position_from_end": from_end,
            "families": len(family_map),
            "mean_donor_shift_vs_self": float(family_means.mean()),
            "bootstrap_ci_low": float(interval[0]),
            "bootstrap_ci_high": float(interval[1]),
            "mean_abs_self_shift": float(family_self.mean()),
            "clean_correct_directions": sum(value[2] for value in directions),
            "new_donor_answer_flips": sum(value[3] for value in directions),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("runs/issue-20-query-reading/open-200"))
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--subset", choices=("all", "both_clean"), default="all")
    args = parser.parse_args()
    if args.bootstrap_draws < 0:
        parser.error("--bootstrap-draws must be nonnegative")
    rows = summarize(args.output_dir, args.bootstrap_draws, args.subset)
    output = args.output_dir / (
        "summary-both-clean.csv" if args.subset == "both_clean" else "summary.csv"
    )
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} layer-position cells to {output}")


if __name__ == "__main__":
    main()
