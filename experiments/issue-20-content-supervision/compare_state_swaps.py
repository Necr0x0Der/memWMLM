#!/usr/bin/env python3
"""Compare causal swap effects across base, LoRA-only, and auxiliary models."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random


def load_rows(path: Path) -> dict[tuple, dict]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = (row["family_id"], row["surface_variant"], row["paraphrase"],
               row["direction"], row["layer"])
        if key in rows:
            raise ValueError(f"Duplicate row {key} in {path}")
        rows[key] = row
    if not rows:
        raise ValueError(f"Empty results: {path}")
    return rows


def family_effects(rows: dict[tuple, dict], layer: int) -> dict[str, float]:
    grouped = defaultdict(list)
    for row in rows.values():
        if row["layer"] == layer:
            grouped[row["family_id"]].append(row["effect"])
    return {family: sum(values) / len(values) for family, values in grouped.items()}


def paired_bootstrap(first: dict[str, float], second: dict[str, float],
                     repeats: int = 10000, seed: int = 0) -> dict:
    if set(first) != set(second) or not first:
        raise ValueError("Family sets must match and be nonempty")
    differences = [second[key] - first[key] for key in sorted(first)]
    rng = random.Random(seed)
    samples = sorted(sum(rng.choices(differences, k=len(differences))) / len(differences)
                     for _ in range(repeats))
    return {"mean_difference": sum(differences) / len(differences),
            "ci95": [samples[int(0.025 * repeats)], samples[int(0.975 * repeats)]],
            "families": len(differences)}


def compare(base_path: Path, lora_paths: list[Path], aux_paths: list[Path]) -> dict:
    if len(lora_paths) != len(aux_paths) or not lora_paths:
        raise ValueError("Supply matched LoRA-only and Aux seeds")
    base = load_rows(base_path)
    loras = [load_rows(path) for path in lora_paths]
    auxes = [load_rows(path) for path in aux_paths]
    expected = set(base)
    if any(set(rows) != expected for rows in loras + auxes):
        raise ValueError("All files must contain identical paired keys and layers")
    styles = {row.get("prompt_style", "legacy_raw")
              for file_rows in [base, *loras, *auxes] for row in file_rows.values()}
    if len(styles) != 1:
        raise ValueError("Cannot compare different prompt styles")
    prompt_style = styles.pop()
    layers = sorted({key[-1] for key in expected})
    result = {"base": str(base_path), "lora_only": [str(p) for p in lora_paths],
              "aux": [str(p) for p in aux_paths],
              "prompt_style": prompt_style,
              "primary_layer_zero_based": max(layers), "layers": {}}
    for layer in layers:
        base_families = family_effects(base, layer)
        lora_families = [family_effects(rows, layer) for rows in loras]
        aux_families = [family_effects(rows, layer) for rows in auxes]
        per_seed = []
        for baseline, augmented in zip(lora_families, aux_families):
            per_seed.append(paired_bootstrap(baseline, augmented))
        mean_lora = {family: sum(rows[family] for rows in lora_families) / len(lora_families)
                     for family in base_families}
        mean_aux = {family: sum(rows[family] for rows in aux_families) / len(aux_families)
                    for family in base_families}
        result["layers"][str(layer)] = {
            "base_mean_effect": sum(base_families.values()) / len(base_families),
            "lora_mean_effect": sum(mean_lora.values()) / len(mean_lora),
            "aux_mean_effect": sum(mean_aux.values()) / len(mean_aux),
            "lora_minus_base": paired_bootstrap(base_families, mean_lora),
            "aux_minus_base": paired_bootstrap(base_families, mean_aux),
            "aux_minus_lora": paired_bootstrap(mean_lora, mean_aux),
            "aux_minus_lora_by_seed": per_seed,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--lora-only", type=Path, nargs="+", required=True)
    parser.add_argument("--aux", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    result = compare(args.base, args.lora_only, args.aux)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
