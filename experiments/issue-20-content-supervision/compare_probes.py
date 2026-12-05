#!/usr/bin/env python3
"""Paired family bootstrap of auxiliary minus LoRA-only implicit state accuracy."""
from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path


def load_predictions(path: Path):
    result = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["field"] != "object_room" or row["provenance"] != "implicit_update":
            continue
        if row["step"] != row.get("last_step"):
            raise ValueError(f"Primary comparison needs final-story predictions: {path}")
        key = (row["family_id"], row["story_id"], row["step"], row["question"])
        if key in result:
            raise ValueError(f"Duplicate prediction: {key}")
        result[key] = row
    return result


def family_differences(baseline: Path, auxiliary: Path, expected_seed: int | None = None):
    base = load_predictions(baseline)
    aux = load_predictions(auxiliary)
    if not base or base.keys() != aux.keys():
        raise ValueError("Paired prediction keys differ or implicit slice is empty")
    if expected_seed is not None:
        if any(row.get("variant") != "lora_only" or row.get("checkpoint_seed") != expected_seed
               or row.get("split") != "test_combined" for row in base.values()):
            raise ValueError(f"Baseline predictions must be test_combined, lora_only seed {expected_seed}")
        if any(row.get("variant") != "aux" or row.get("checkpoint_seed") != expected_seed
               or row.get("split") != "test_combined" for row in aux.values()):
            raise ValueError(f"Aux predictions must be test_combined, aux seed {expected_seed}")
    story = defaultdict(lambda: [[], []])
    for key in base:
        if base[key]["gold"] != aux[key]["gold"]:
            raise ValueError(f"Gold targets differ: {key}")
        story[(key[0], key[1])][0].append(base[key]["correct"])
        story[(key[0], key[1])][1].append(aux[key]["correct"])
    families = defaultdict(list)
    for (family, _), (b, a) in story.items():
        families[family].append(sum(a) / len(a) - sum(b) / len(b))
    return {family: sum(values) / len(values) for family, values in families.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, nargs=3, required=True, help="Seed 0, 1, 2 prediction files")
    parser.add_argument("--aux", type=Path, nargs=3, required=True, help="Seed 0, 1, 2 prediction files")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    by_seed = [family_differences(base, aux, seed)
               for seed, (base, aux) in enumerate(zip(args.baseline, args.aux))]
    if any(set(mapping) != set(by_seed[0]) for mapping in by_seed):
        parser.error("Family sets differ across seeds")
    family_ids = sorted(by_seed[0])
    seed_means = [sum(mapping.values()) / len(mapping) for mapping in by_seed]
    rng = random.Random(202620)
    draws = []
    for _ in range(10000):
        sampled = rng.choices(family_ids, k=len(family_ids))
        draws.append(sum(sum(mapping[family] for family in sampled) / len(sampled)
                         for mapping in by_seed) / len(by_seed))
    draws.sort()
    report = {"metric": "aux_minus_lora_only_implicit_object_room_accuracy",
              "aggregation": "targets_within_story_then_stories_within_family_then_mean_of_three_seeds",
              "families": len(family_ids), "seed_differences": seed_means,
              "mean_difference": statistics.mean(seed_means),
              "seed_spread_std": statistics.stdev(seed_means),
              "paired_family_bootstrap_95": [draws[249], draws[9749]],
              "bootstrap_draws": 10000, "bootstrap_seed": 202620,
              "promising_probe_threshold": (statistics.mean(seed_means) >= 0.03 and draws[249] > 0
                                            and sum(value > 0 for value in seed_means) >= 2),
              "note": "General-text NLL gate must also be checked separately."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
