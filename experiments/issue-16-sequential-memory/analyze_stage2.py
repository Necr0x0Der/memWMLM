#!/usr/bin/env python3
"""Issue #16 stage 2: accuracies on the test partition, paired differences, the gate and the criteria.

Reads ``runs/issue-16/stage2-eval/gen-<condition>.jsonl`` and ``judgments-<condition>.jsonl`` (all
conditions are judged on all test questions in stage 2, so paired differences use the judged labels;
the automatic metric is reported alongside). The stage-0 full-context 1.7B and 4B outputs are
restricted to the test ids as references. Gate results are read from ``runs/issue-16/stage2-copy*/best.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from stage1_common import ROOT, load_jsonl
from stage2_common import SPLIT, auto_correct

RUNS = ROOT / "runs/issue-16"
TYPES = ("single-session-user", "single-session-assistant", "single-session-preference",
         "multi-session", "temporal-reasoning", "knowledge-update")
SEED, RESAMPLES = 20261111, 10_000


def bootstrap_diff(a: np.ndarray, b: np.ndarray, rng) -> tuple[float, float, float]:
    d = (b.astype(float) - a.astype(float)) * 100
    means = d[rng.integers(0, len(d), size=(RESAMPLES, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def fmt(t: tuple[float, float, float] | None) -> str:
    return "—" if t is None else f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-dir", type=Path, default=RUNS / "stage2-eval")
    args = p.parse_args()
    rng = np.random.default_rng(SEED)
    test_ids = sorted(json.loads(SPLIT.read_text())["partitions"]["test"])
    qtype = {}

    conds: dict[str, dict[str, dict]] = {}
    for path in sorted(args.eval_dir.glob("gen-*.jsonl")):
        conds[path.stem[4:]] = {r["question_id"]: r for r in load_jsonl(path)}
    judged: dict[str, dict[str, bool]] = {}
    for path in sorted(args.eval_dir.glob("judgments-*.jsonl")):
        judged[path.stem[len("judgments-"):]] = {j["question_id"]: bool(j["label"]) for j in load_jsonl(path)}
    for model, tag in (("Qwen3-1.7B", "full-context-1.7B"), ("Qwen3-4B", "full-context-4B")):
        gen = {r["question_id"]: r for r in load_jsonl(RUNS / f"gen-{model}-plain.jsonl") if r["question_id"] in set(test_ids)}
        for r in gen.values():
            r["auto_correct"] = auto_correct(r["hypothesis"], str(r["answer"]),
                                             "abstention" if r["question_id"].endswith("_abs") else r["question_type"])
            qtype[r["question_id"]] = r["question_type"]
        conds[tag] = gen
        judged[tag] = {j["question_id"]: bool(j["label"]) for j in load_jsonl(RUNS / f"judgments-{model}-plain.jsonl")
                       if j["question_id"] in gen}

    lines = ["# Stage 2 results on the test partition (100 questions; judged, automatic alongside)", "",
             "| condition | n | judged | auto | " + " | ".join(t.split("-")[0][:6] + "-" + t.split("-")[-1][:6] for t in TYPES) + " (judged) | abstention (judged) |",
             "|---|---:|---:|---:|" + "---:|" * (len(TYPES) + 1)]
    lab: dict[str, dict[str, bool]] = {}
    auto: dict[str, dict[str, bool]] = {}
    for name, recs in conds.items():
        common = [i for i in test_ids if i in recs]
        auto[name] = {i: bool(recs[i]["auto_correct"]) for i in common}
        j = judged.get(name, {})
        lab[name] = {i: j[i] for i in common if i in j}
        jstr = f"{100 * np.mean(list(lab[name].values())):.1f}" if lab[name] else "—"
        per = []
        for t in TYPES:
            k = [i for i in lab[name] if qtype[i] == t and not i.endswith("_abs")]
            per.append(f"{100 * np.mean([lab[name][i] for i in k]):.1f}" if k else "—")
        k = [i for i in lab[name] if i.endswith("_abs")]
        per.append(f"{100 * np.mean([lab[name][i] for i in k]):.1f}" if k else "—")
        lines.append(f"| {name} | {len(common)} | {jstr} | {100 * np.mean(list(auto[name].values())):.1f} | " + " | ".join(per) + " |")

    def diff(a_name: str, b_name: str, source=lab, subset=None):
        if a_name not in source or b_name not in source:
            return None
        common = [i for i in test_ids if i in source[a_name] and i in source[b_name] and (subset is None or subset(i))]
        if not common:
            return None
        return bootstrap_diff(np.array([source[a_name][i] for i in common]), np.array([source[b_name][i] for i in common]), rng)

    lines += ["", "## Paired differences (judged, 95% CI; automatic in brackets)", ""]
    pairs = [("null", "sequential"), ("shuffled", "sequential"), ("null", "one-shot"), ("null", "last-session"),
             ("last-session", "sequential"), ("null", "full-context-1.7B"), ("sequential", "full-context-1.7B"),
             ("lora-context", "sequential"), ("null", "lora-context"), ("full-context-1.7B", "lora-context"),
             ("full-context-1.7B", "lora-context-gold"), ("full-context-1.7B", "full-context-4B")]
    for a_name, b_name in pairs:
        d, da = diff(a_name, b_name), diff(a_name, b_name, auto)
        if d or da:
            lines.append(f"- {b_name} − {a_name}: {fmt(d)} (auto {fmt(da)})")
    for t in ("multi-session", "temporal-reasoning", "knowledge-update"):
        d = diff("null", "sequential", subset=lambda i, t=t: qtype[i] == t and not i.endswith("_abs"))
        if d:
            lines.append(f"- sequential − null, {t}: {fmt(d)}")

    lines += ["", "## Judge vs automatic metric", ""]
    for name in conds:
        common = [i for i in lab.get(name, {}) if i in auto[name]]
        if common:
            agree = np.mean([auto[name][i] == lab[name][i] for i in common])
            lines.append(f"- {name}: n = {len(common)}, agreement {100 * agree:.1f}%")

    lines += ["", "## Gate G (copy objective, validation sessions)", ""]
    for d in sorted(RUNS.glob("stage2-copy*")):
        best = d / "best.json"
        if best.exists():
            b = json.loads(best.read_text())
            v = b["val"]
            lines.append(f"- {d.name}: epoch {b['epoch']}, user-turn accuracy own {100 * v['own']['user_accuracy']:.1f} / null "
                         f"{100 * v['null']['user_accuracy']:.1f} / shuffled {100 * v['shuffled']['user_accuracy']:.1f}; gain own "
                         f"{100 * v['gain_own']:+.1f}, shuffled {100 * v['gain_shuffled']:+.1f}; user loss own {v['own']['user_loss']:.3f} / "
                         f"null {v['null']['user_loss']:.3f}: gate {'passed' if v['gate'] else 'failed'}")

    lines += ["", "## Data check D and pre-declared criteria (README, stage 2; judged on test)", ""]
    for tag, label in (("lora-context-gold", "first LoRA control (gold-string targets)"), ("lora-context", "LoRA control")):
        dd = diff("full-context-1.7B", tag)
        if dd:
            lines.append(f"D. {label} − untrained 1.7B: {fmt(dd)}: {'defective format (below −10, CI < 0)' if dd[0] < -10 and dd[2] < 0 else 'no defect flagged'}")
    d1, d1b = diff("null", "sequential"), diff("shuffled", "sequential")
    cf = None
    summary_path = args.eval_dir / "summary.json"
    if summary_path.exists():
        cf = json.loads(summary_path.read_text()).get("conditions", {}).get("counterfactual")
    c1 = d1 is not None and d1[0] >= 10 and d1[1] > 0 and d1b is not None and d1b[1] > 0 and cf is not None and cf.get("follow_rate", 0) > 0.5
    lines.append(f"1. memory works: sequential − null {fmt(d1)}; sequential − shuffled {fmt(d1b)}; counterfactual follow rate "
                 f"{cf['follow_rate'] if cf else '—'} (n {cf['n'] if cf else '—'}): {'met' if c1 else 'not met' if d1 else '—'}")
    d2 = diff("null", "one-shot")
    c2 = d1 is not None and d2 is not None and d1[0] >= 0.8 * d2[0]
    lines.append(f"2. sequential retains: (sequential − null) = {d1[0] if d1 else float('nan'):.1f} vs 0.8 × (one-shot − null) = "
                 f"{0.8 * d2[0] if d2 else float('nan'):.1f}: {'met' if c2 else 'not met' if d1 and d2 else '—'}")
    d3 = diff("null", "full-context-1.7B")
    rho = d1[0] / d3[0] if d1 and d3 and d3[0] else float("nan")
    lines.append(f"3. retention of in-context ability: ρ = {d1[0] if d1 else float('nan'):.1f} / {d3[0] if d3 else float('nan'):.1f} = {rho:.2f} (need ≥ 0.5): {'met' if rho >= 0.5 else 'not met' if d1 else '—'}")
    dl = diff("lora-context", "sequential")
    lines.append(f"Issue question, sequential − LoRA control: {fmt(dl)} (no threshold)")
    text = "\n".join(lines) + "\n"
    (args.eval_dir / "analysis.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
