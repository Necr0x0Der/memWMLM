#!/usr/bin/env python3
"""Issue #16 stage 0: accuracies, paired bootstrap CIs and the pre-declared criterion.

Reads ``runs/issue-16/gen-<model>-<prompt>.jsonl`` and the matching
``judgments-<model>-<prompt>.jsonl`` for Qwen3-1.7B and Qwen3-4B, prints markdown
tables and writes them to ``runs/issue-16/analysis-<prompt>.md``.

Criterion (README, pre-registered 2026-12-04): 4B - 1.7B >= 10 points overall with
CI > 0, and CI > 0 in at least two of multi-session, temporal-reasoning,
knowledge-update. Paired bootstrap over questions: 10,000 resamples, seed 20261111.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "issue-16"
MODELS = ("Qwen3-1.7B", "Qwen3-4B")
TYPES = ("single-session-user", "single-session-assistant", "single-session-preference",
         "multi-session", "temporal-reasoning", "knowledge-update")
MEMORY_TYPES = ("multi-session", "temporal-reasoning", "knowledge-update")
SEED, RESAMPLES = 20261111, 10_000


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_model(tag: str, prompt: str) -> tuple[dict[str, dict], dict[str, bool]]:
    gen = {r["question_id"]: r for r in load_jsonl(RUNS / f"gen-{tag}-{prompt}.jsonl")}
    judged = {j["question_id"]: bool(j["label"]) for j in load_jsonl(RUNS / f"judgments-{tag}-{prompt}.jsonl")}
    if set(gen) != set(judged):
        raise ValueError(f"{tag}/{prompt}: generation ids and judgment ids differ")
    return gen, judged


def bootstrap_diff(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    """Mean of b - a with a paired bootstrap 95% CI, in percentage points."""
    d = (b.astype(float) - a.astype(float)) * 100
    idx = rng.integers(0, len(d), size=(RESAMPLES, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompt", default="plain")
    args = p.parse_args()
    rng = np.random.default_rng(SEED)

    data = {tag: load_model(tag, args.prompt) for tag in MODELS}
    ids = sorted(data[MODELS[0]][0])
    if any(sorted(data[t][0]) != ids for t in MODELS):
        raise ValueError("models were run on different question sets")
    types = {i: data[MODELS[0]][0][i]["question_type"] for i in ids}
    labels = {t: np.array([data[t][1][i] for i in ids]) for t in MODELS}

    def subset(name: str, keep: list[bool]) -> list[str]:
        k = np.array(keep)
        rows = [name, str(int(k.sum()))]
        for t in MODELS:
            rows.append(f"{labels[t][k].mean() * 100:.1f}")
        m, lo, hi = bootstrap_diff(labels[MODELS[0]][k], labels[MODELS[1]][k], rng)
        rows.append(f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]")
        return rows

    lines = [f"# Stage 0 gap check, prompt `{args.prompt}` (judge: Claude, official rubric)", "",
             "| subset | n | " + " | ".join(MODELS) + " | 4B - 1.7B [95% CI] |", "|---|---:|---:|---:|---|"]
    rows = [subset("all", [True] * len(ids))]
    rows += [subset(t, [types[i] == t for i in ids]) for t in TYPES]
    rows.append(subset("abstention (_abs)", [i.endswith("_abs") for i in ids]))
    rows.append(subset("non-abstention", [not i.endswith("_abs") for i in ids]))
    lines += ["| " + " | ".join(r) + " |" for r in rows]

    # criterion
    rng = np.random.default_rng(SEED)
    overall = bootstrap_diff(labels[MODELS[0]], labels[MODELS[1]], rng)
    per_type = {}
    for t in MEMORY_TYPES:
        k = np.array([types[i] == t for i in ids])
        per_type[t] = bootstrap_diff(labels[MODELS[0]][k], labels[MODELS[1]][k], rng)
    n_pos = sum(1 for v in per_type.values() if v[1] > 0)
    met = overall[0] >= 10 and overall[1] > 0 and n_pos >= 2
    lines += ["", "## Pre-declared criterion", "",
              f"- overall 4B - 1.7B = {overall[0]:+.1f} [{overall[1]:+.1f}, {overall[2]:+.1f}] "
              f"(need >= +10 with CI > 0): {'yes' if overall[0] >= 10 and overall[1] > 0 else 'no'}",
              f"- memory categories with CI > 0: {n_pos} of 3 (need >= 2): {'yes' if n_pos >= 2 else 'no'}",
              f"- **criterion {'met' if met else 'not met'}**"]

    # output statistics
    lines += ["", "## Outputs", "", "| model | mean prompt tokens | mean output tokens | hit max_new_tokens |", "|---|---:|---:|---:|"]
    for t in MODELS:
        g = data[t][0]
        lines.append(f"| {t} | {np.mean([g[i]['prompt_tokens'] for i in ids]):.0f} | "
                     f"{np.mean([g[i]['output_tokens'] for i in ids]):.0f} | "
                     f"{sum(not g[i]['finished'] for i in ids)} |")

    text = "\n".join(lines) + "\n"
    out = RUNS / f"analysis-{args.prompt}.md"
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
