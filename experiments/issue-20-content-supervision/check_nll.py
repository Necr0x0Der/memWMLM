#!/usr/bin/env python3
"""Check the preregistered general-text NLL gate for three paired seeds."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def load(path: Path, expected_variant: str) -> dict:
    result = json.loads(path.read_text(encoding="utf-8"))
    if result["variant"] != expected_variant:
        raise ValueError(f"Expected {expected_variant} in {path}")
    if result["scored_tokens"] <= 0 or result["documents"] <= 0:
        raise ValueError(f"Empty corpus score in {path}")
    return result


def compare(baseline_paths: list[Path], aux_paths: list[Path]) -> dict:
    baseline = [load(path, "lora_only") for path in baseline_paths]
    auxiliary = [load(path, "aux") for path in aux_paths]
    if len(baseline) != 3 or len(auxiliary) != 3:
        raise ValueError("Exactly three paired seeds are required")
    for seed, (base, aux) in enumerate(zip(baseline, auxiliary)):
        if base.get("checkpoint_seed") != seed or aux.get("checkpoint_seed") != seed:
            raise ValueError(f"NLL files must be ordered by seed 0, 1, 2 (error at {seed})")
    common = ("corpus_sha256", "scored_tokens", "documents", "model", "revision", "max_tokens")
    for row in baseline[1:] + auxiliary:
        if any(row[key] != baseline[0][key] for key in common):
            raise ValueError("NLL runs used different corpora, token counts or models")
    differences = [aux["mean_nll_nats_per_token"] - base["mean_nll_nats_per_token"]
                   for base, aux in zip(baseline, auxiliary)]
    mean = statistics.mean(differences)
    return {"metric": "aux_minus_lora_only_general_text_nll_nats_per_token",
            "paired_seed_differences": differences, "mean_difference": mean,
            "maximum_allowed_increase": 0.05, "gate_passed": mean <= 0.05,
            "corpus_sha256": baseline[0]["corpus_sha256"],
            "scored_tokens": baseline[0]["scored_tokens"],
            "documents": baseline[0]["documents"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", nargs=3, type=Path, required=True)
    parser.add_argument("--aux", nargs=3, type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    result = compare(args.baseline, args.aux)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
