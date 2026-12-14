#!/usr/bin/env python3
"""Issue #16 stage 1: accuracies per condition, paired differences and the pre-declared criteria.

Reads ``runs/issue-16/stage1-eval/gen-<condition>.jsonl`` (automatic metric in every record) and, where
present, ``runs/issue-16/stage1-eval/judgments-<condition>.jsonl`` (Claude, official rubric). Stage-0
full-context results come from ``runs/issue-16/judgments-Qwen3-1.7B-plain.jsonl`` and the automatic
metric recomputed on ``gen-Qwen3-1.7B-plain.jsonl``.

Paired comparisons use the automatic metric on both sides (every condition has it); judged accuracies
are reported next to it, with judge/automatic agreement on the judged conditions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from stage1_common import ROOT, auto_correct, load_jsonl

RUNS = ROOT / "runs/issue-16"
TYPES = ("single-session-user", "single-session-assistant", "single-session-preference",
         "multi-session", "temporal-reasoning", "knowledge-update")
SEED, RESAMPLES = 20261111, 10_000


def bootstrap_diff(a: np.ndarray, b: np.ndarray, rng) -> tuple[float, float, float]:
    d = (b.astype(float) - a.astype(float)) * 100
    means = d[rng.integers(0, len(d), size=(RESAMPLES, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def fmt(t: tuple[float, float, float]) -> str:
    return f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-dir", type=Path, default=RUNS / "stage1-eval")
    args = p.parse_args()
    rng = np.random.default_rng(SEED)

    conds: dict[str, dict[str, dict]] = {}
    for path in sorted(args.eval_dir.glob("gen-*.jsonl")):
        name = path.stem[4:]
        conds[name] = {r["question_id"]: r for r in load_jsonl(path)}
    judged: dict[str, dict[str, bool]] = {}
    for path in sorted(args.eval_dir.glob("judgments-*.jsonl")):
        judged[path.stem[len("judgments-"):]] = {j["question_id"]: bool(j["label"]) for j in load_jsonl(path)}
    # stage-0 full-context 1.7B as a condition
    fc = {r["question_id"]: r for r in load_jsonl(RUNS / "gen-Qwen3-1.7B-plain.jsonl")}
    for r in fc.values():
        r["auto_correct"] = auto_correct(r["hypothesis"], str(r["answer"]),
                                         "abstention" if r["question_id"].endswith("_abs") else r["question_type"])
    conds["full-context-1.7B"] = fc
    judged["full-context-1.7B"] = {j["question_id"]: bool(j["label"]) for j in load_jsonl(RUNS / "judgments-Qwen3-1.7B-plain.jsonl")}

    ids = sorted(conds["sequential"]) if "sequential" in conds else sorted(fc)
    types = {i: fc[i]["question_type"] for i in ids}
    lines = ["# Stage 1 results (automatic metric on all 500; judged where available)", "",
             "| condition | n | auto all | judged all | " + " | ".join(t.split("-")[0][:6] + "-" + t.split("-")[-1][:6] for t in TYPES) + " (auto) | abstention (auto) |",
             "|---|---:|---:|---:|" + "---:|" * (len(TYPES) + 1)]
    auto = {}
    for name, recs in conds.items():
        common = [i for i in ids if i in recs]
        a = np.array([recs[i]["auto_correct"] for i in common])
        auto[name] = {i: recs[i]["auto_correct"] for i in common}
        j = judged.get(name)
        jstr = f"{100 * np.mean([j[i] for i in common if i in j]):.1f}" if j and any(i in j for i in common) else "—"
        per = []
        for t in TYPES:
            k = [x for x, i in enumerate(common) if types[i] == t]
            per.append(f"{100 * a[k].mean():.1f}" if k else "—")
        k = [x for x, i in enumerate(common) if i.endswith("_abs")]
        per.append(f"{100 * a[k].mean():.1f}" if k else "—")
        lines.append(f"| {name} | {len(common)} | {100 * a.mean():.1f} | {jstr} | " + " | ".join(per) + " |")

    def diff(a_name: str, b_name: str, subset=None) -> tuple[float, float, float] | None:
        if a_name not in auto or b_name not in auto:
            return None
        common = [i for i in ids if i in auto[a_name] and i in auto[b_name] and (subset is None or subset(i))]
        if not common:
            return None
        return bootstrap_diff(np.array([auto[a_name][i] for i in common]), np.array([auto[b_name][i] for i in common]), rng)

    lines += ["", "## Paired differences (automatic metric, 95% CI)", ""]
    pairs = [("null", "sequential"), ("shuffled", "sequential"), ("null", "one-shot"), ("null", "last-session"),
             ("last-session", "sequential"), ("null", "full-context-1.7B"), ("sequential", "full-context-1.7B"),
             ("sequential", "lora-context"), ("null", "lora-context")]
    for a_name, b_name in pairs:
        d = diff(a_name, b_name)
        if d:
            lines.append(f"- {b_name} − {a_name}: {fmt(d)}")
    for t in ("multi-session", "temporal-reasoning", "knowledge-update"):
        d = diff("null", "sequential", lambda i, t=t: types[i] == t)
        if d:
            lines.append(f"- sequential − null, {t}: {fmt(d)}")

    lines += ["", "## Judge vs automatic metric (judged conditions)", ""]
    for name, j in judged.items():
        if name in auto:
            common = [i for i in auto[name] if i in j]
            agree = np.mean([auto[name][i] == j[i] for i in common]) if common else float("nan")
            lines.append(f"- {name}: n = {len(common)}, agreement {100 * agree:.1f}%, judged {100 * np.mean([j[i] for i in common]):.1f} vs auto {100 * np.mean([auto[name][i] for i in common]):.1f}")

    lines += ["", "## Pre-declared criteria (README, stage 1)", ""]
    d1 = diff("null", "sequential"); d1b = diff("shuffled", "sequential")
    cf = None
    summary_path = args.eval_dir / "summary.json"
    if summary_path.exists():
        cf = json.loads(summary_path.read_text()).get("conditions", {}).get("counterfactual")
    c1 = d1 is not None and d1[0] >= 10 and d1[1] > 0 and d1b is not None and d1b[1] > 0 and cf is not None and cf.get("follow_rate", 0) > 0.5
    lines.append(f"1. memory works: sequential − null {fmt(d1) if d1 else '—'}; sequential − shuffled {fmt(d1b) if d1b else '—'}; "
                 f"counterfactual follow rate {cf['follow_rate'] if cf else '—'} (n {cf['n'] if cf else '—'}): {'met' if c1 else 'not met'}")
    d2 = diff("null", "one-shot")
    c2 = d1 is not None and d2 is not None and d1[0] >= 0.8 * d2[0]
    lines.append(f"2. sequential retains: (sequential − null) = {d1[0] if d1 else float('nan'):.1f} vs 0.8 × (one-shot − null) = "
                 f"{0.8 * d2[0] if d2 else float('nan'):.1f}: {'met' if c2 else 'not met'}")
    d3 = diff("null", "full-context-1.7B")
    rho = d1[0] / d3[0] if d1 and d3 and d3[0] else float("nan")
    c3 = rho >= 0.5
    lines.append(f"3. retention of in-context ability: ρ = {d1[0] if d1 else float('nan'):.1f} / {d3[0] if d3 else float('nan'):.1f} = {rho:.2f} (need ≥ 0.5): {'met' if c3 else 'not met'}")
    text = "\n".join(lines) + "\n"
    (args.eval_dir / "analysis.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
