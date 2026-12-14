#!/usr/bin/env python3
"""Issue #16 stage 6: four runs from the same initialization. Test accuracies, paired differences and the
pre-declared criteria A, B, C (README, "Stage 6").

Reads the judged test outputs of the four runs (``runs/issue-16/stage6-*-eval/judgments-*.jsonl``; condition
"sequential" is the README's "own"), the stage-2 LoRA control and the stage-0 untrained 1.7B as references, and
the per-epoch training records of each run's ``log.jsonl``. Writes ``runs/issue-16/stage6-analysis.md``.
Bootstrap as in ``analyze_stage2.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analyze_stage2 import RESAMPLES, SEED, TYPES, bootstrap_diff, fmt
from stage1_common import ROOT, load_jsonl
from stage2_common import SPLIT

RUNS = ROOT / "runs/issue-16"
MEM_RUNS = {2: "stage6-mem-ctx", 3: "stage6-mem-lora-ctx", 4: "stage6-mem-noctx"}
RUN_DIRS = {1: "stage6-lora-ctx", **MEM_RUNS}
CONDS = ("sequential", "null", "shuffled")
COND_NAME = {"sequential": "own", "null": "null", "shuffled": "shuffled"}


def judged(path: Path) -> dict[str, bool]:
    return {j["question_id"]: bool(j["label"]) for j in load_jsonl(path)}


def main() -> None:
    rng = np.random.default_rng(SEED)
    test_ids = sorted(json.loads(SPLIT.read_text())["partitions"]["test"])
    qtype = {r["question_id"]: r["question_type"] for r in load_jsonl(RUNS / "stage6-lora-ctx-eval/gen-lora-context.jsonl")}

    lab: dict[str, dict[str, bool]] = {"run 1": judged(RUNS / "stage6-lora-ctx-eval/judgments-lora-context.jsonl")}
    files = {"run 1": RUNS / "stage6-lora-ctx-eval/judgments-lora-context.jsonl"}
    for k, d in MEM_RUNS.items():
        for c in CONDS:
            name = f"run {k} {COND_NAME[c]}"
            files[name] = RUNS / f"{d}-eval/judgments-{c}.jsonl"
            lab[name] = judged(files[name])
    lab["untrained 1.7B"] = judged(RUNS / "judgments-Qwen3-1.7B-plain.jsonl")
    lab["stage-2 LoRA control"] = judged(RUNS / "stage2-eval/judgments-lora-context.jsonl")
    for name, l in lab.items():
        missing = [i for i in test_ids if i not in l]
        assert not missing, (name, missing[:5])
    reuse = {n: sum(j.get("source", "").startswith("reused") for j in load_jsonl(p)) for n, p in files.items()}

    def acc(name: str) -> float:
        return 100 * float(np.mean([lab[name][i] for i in test_ids]))

    lines = ["# Stage 6 on the test partition (100 questions; judged with the stage-0 rules; final checkpoints)", "",
             "| run / condition | judged | " + " | ".join(TYPES) + " | abstention |", "|---|---:|" + "---:|" * (len(TYPES) + 1)]
    for name, l in lab.items():
        per = []
        for t in TYPES:
            k = [i for i in test_ids if qtype[i] == t and not i.endswith("_abs")]
            per.append(f"{100 * np.mean([l[i] for i in k]):.1f} ({len(k)})")
        k = [i for i in test_ids if i.endswith("_abs")]
        per.append(f"{100 * np.mean([l[i] for i in k]):.1f} ({len(k)})")
        lines.append(f"| {name} | {acc(name):.1f} | " + " | ".join(per) + " |")
    lines += ["", f"Labels reused from identical earlier answers: {reuse}", ""]

    def diff(a: str, b: str):  # b − a
        return bootstrap_diff(np.array([lab[a][i] for i in test_ids]), np.array([lab[b][i] for i in test_ids]), rng)

    lines += [f"## Paired differences (judged, 95% CI, {RESAMPLES} resamples, seed {SEED})", ""]
    verdict = {}
    lines += ["### A. The memory carries the session (own − null ≥ +5 with CI > 0 and own − shuffled ≥ +5 with CI > 0)", ""]
    for k in MEM_RUNS:
        on, os_, ns = diff(f"run {k} null", f"run {k} own"), diff(f"run {k} shuffled", f"run {k} own"), diff(f"run {k} shuffled", f"run {k} null")
        met = on[0] >= 5 and on[1] > 0 and os_[0] >= 5 and os_[1] > 0
        flat = all(abs(x[0]) <= 3 or x[1] <= 0 <= x[2] for x in (on, os_, ns))
        same = sum(lab[f"run {k} own"][i] == lab[f"run {k} null"][i] == lab[f"run {k} shuffled"][i] for i in test_ids)
        verdict[f"A run {k}"] = met
        lines += [f"- run {k}: own − null {fmt(on)}; own − shuffled {fmt(os_)}; null − shuffled {fmt(ns)}; "
                  f"same label in all three: {same}/100 → **{'met' if met else 'not met'}**"
                  + ("; own ≈ null ≈ shuffled" if flat else "")]
    b = diff("run 1", "run 3 own")
    verdict["B"] = b[0] >= 5 and b[1] > 0
    c = diff("untrained 1.7B", "run 2 own")
    verdict["C"] = c[0] >= 5 and c[1] > 0
    lines += ["", "### B. The memory adds to LoRA (run 3 own − run 1 ≥ +5 with CI > 0)", "",
              f"- run 3 own − run 1: {fmt(b)} → **{'met' if verdict['B'] else 'not met'}**", "",
              "### C. Memory alone, history in context, beats the frozen model (run 2 own − untrained ≥ +5 with CI > 0)", "",
              f"- run 2 own − untrained: {fmt(c)} → **{'met' if verdict['C'] else 'not met'}**", "",
              "### Reported without threshold", ""]
    for a, bb in [("untrained 1.7B", "run 1"), ("stage-2 LoRA control", "run 1"), ("run 2 own", "run 3 own"),
                  ("untrained 1.7B", "run 3 own"), ("run 1", "run 2 own"), ("untrained 1.7B", "run 4 own")]:
        lines.append(f"- {bb} − {a}: {fmt(diff(a, bb))}")

    lines += ["", "## Training curves (per epoch, mean over all 215 train / 100 validation questions)", "",
              "Validation loss is on the gold strings (stage-1 rendering), training loss on the model-format targets, "
              "so the two are not on the same scale; see `mean_answer_loss` in `train_stage2.py`.", ""]
    for k, d in RUN_DIRS.items():
        log = load_jsonl(RUNS / d / "log.jsonl")
        ep = [r for r in log if "train_mean_answer_loss" in r]
        val = {}
        for r in log:
            if "val" in r:
                val[r["epoch"]] = r["val"]["accuracy"]
        lines += [f"### run {k} (`{d}`)", "", "| epoch | train loss | val loss | record cosine | val auto acc (monitor only) |",
                  "|---:|---:|---:|---:|---:|"]
        for r in ep:
            cos = r.get("record_cos_across_sessions")
            v = val.get(r["epoch"])
            lines.append(f"| {r['epoch'] + 1} | {r['train_mean_answer_loss']:.4f} | {r['val_mean_answer_loss']:.4f} | "
                         f"{'—' if cos is None else f'{cos:.4f}'} | {'' if v is None else f'{v:.2f}'} |")
        lines.append("")
    text = "\n".join(lines) + "\n"
    (RUNS / "stage6-analysis.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
