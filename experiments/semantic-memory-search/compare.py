"""Paired world-family bootstrap for the primary joint score versus RAG."""
import argparse
import json
from pathlib import Path
import random


def compare(rows, candidate, draws=10000, seed=42):
    groups = {}
    for r in rows:
        group = r["question"]["group"]
        if r["variant"] not in (candidate, "rag") or not group or not group.endswith(("-updated", "-delayed")):
            continue
        groups.setdefault((r["family"], r["variant"], group), {})[r["question"]["id"]] = r["correct"]
    families = {}
    for (family, variant, group), answers in groups.items():
        if len(answers) != 2:
            raise ValueError(f"incomplete joint group: {group}")
        families.setdefault(family, {}).setdefault(variant, {})[group] = int(all(answers.values()))
    differences = []
    for family, variants in families.items():
        if set(variants) != {candidate, "rag"} or set(variants[candidate]) != set(variants["rag"]):
            raise ValueError(f"unpaired family: {family}")
        keys = variants[candidate].keys()
        differences.append(sum(variants[candidate][k] - variants["rag"][k] for k in keys) / len(keys))
    if not differences or draws < 1:
        raise ValueError("no paired families or invalid draw count")
    rng = random.Random(seed)
    samples = sorted(sum(rng.choices(differences, k=len(differences))) / len(differences) for _ in range(draws))
    return {"candidate": candidate, "reference": "rag", "families": len(differences),
            "joint_difference": sum(differences) / len(differences),
            "ci95": [samples[int(.025 * (draws - 1))], samples[int(.975 * (draws - 1))]],
            "draws": draws, "seed": seed,
            "note": "Within-run family uncertainty; does not replace multiple training seeds."}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("predictions", type=Path)
    p.add_argument("--candidate", default="combined")
    p.add_argument("--draws", type=int, default=10000)
    args = p.parse_args()
    rows = [json.loads(x) for x in args.predictions.read_text().splitlines()]
    print(json.dumps(compare(rows, args.candidate, args.draws), indent=2))
