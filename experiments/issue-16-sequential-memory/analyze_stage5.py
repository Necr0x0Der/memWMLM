#!/usr/bin/env python3
"""Issue #16 stage 5: the cell memory with the history also in context. Test accuracies, paired
differences and the pre-declared criteria (README, "Stage 5").

Reads ``runs/issue-16/stage5-eval/{gen,judgments}-{sequential,null,shuffled}.jsonl`` (condition
"sequential" is the README's "own"), the LoRA control from ``runs/issue-16/stage2-eval``, the stage-0
full-context 1.7B as the untrained reference, and the training log of ``runs/issue-16/stage5-qa-context``.
Bootstrap as in ``analyze_stage2.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analyze_stage2 import RESAMPLES, SEED, TYPES, bootstrap_diff, fmt
from stage1_common import ROOT, load_jsonl
from stage2_common import SPLIT

RUNS = ROOT / "runs/issue-16"
NAMES = {"sequential": "own", "null": "null", "shuffled": "shuffled", "lora": "LoRA control", "untrained": "untrained 1.7B"}


def judged(path: Path) -> dict[str, bool]:
    return {j["question_id"]: bool(j["label"]) for j in load_jsonl(path)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-dir", type=Path, default=RUNS / "stage5-eval")
    p.add_argument("--run-dir", type=Path, default=RUNS / "stage5-qa-context")
    args = p.parse_args()
    rng = np.random.default_rng(SEED)
    test_ids = sorted(json.loads(SPLIT.read_text())["partitions"]["test"])
    qtype = {r["question_id"]: r["question_type"] for r in load_jsonl(args.eval_dir / "gen-sequential.jsonl")}
    lab = {c: judged(args.eval_dir / f"judgments-{c}.jsonl") for c in ("sequential", "null", "shuffled")}
    lab["lora"] = judged(RUNS / "stage2-eval/judgments-lora-context.jsonl")
    lab["untrained"] = judged(RUNS / "judgments-Qwen3-1.7B-plain.jsonl")
    for name, l in lab.items():
        missing = [i for i in test_ids if i not in l]
        assert not missing, (name, missing[:5])
    reuse = {c: sum(j.get("source", "").startswith("reused") for j in load_jsonl(args.eval_dir / f"judgments-{c}.jsonl"))
             for c in ("sequential", "null", "shuffled")}

    lines = ["# Stage 5 on the test partition (100 questions, history in context; judged)", "",
             "| condition | judged | " + " | ".join(TYPES) + " | abstention |", "|---|---:|" + "---:|" * (len(TYPES) + 1)]
    for name, l in lab.items():
        per = []
        for t in TYPES:
            k = [i for i in test_ids if qtype[i] == t and not i.endswith("_abs")]
            per.append(f"{100 * np.mean([l[i] for i in k]):.1f} ({len(k)})")
        k = [i for i in test_ids if i.endswith("_abs")]
        per.append(f"{100 * np.mean([l[i] for i in k]):.1f} ({len(k)})")
        lines.append(f"| {NAMES[name]} | {100 * np.mean([l[i] for i in test_ids]):.1f} | " + " | ".join(per) + " |")
    lines += ["", f"Labels reused from identical earlier answers: {reuse}", ""]

    def diff(a: str, b: str):  # b − a
        return bootstrap_diff(np.array([lab[a][i] for i in test_ids]), np.array([lab[b][i] for i in test_ids]), rng)

    d = {}
    lines += [f"## Paired differences (judged, 95% CI, {RESAMPLES} resamples, seed {SEED})", ""]
    for a, b in [("null", "sequential"), ("shuffled", "sequential"), ("shuffled", "null"), ("lora", "sequential"),
                 ("untrained", "sequential"), ("untrained", "null"), ("untrained", "lora")]:
        d[(a, b)] = diff(a, b)
        lines.append(f"- {NAMES[b]} − {NAMES[a]}: {fmt(d[(a, b)])}")
    same = sum(lab["sequential"][i] == lab["null"][i] == lab["shuffled"][i] for i in test_ids)
    lines.append(f"- questions with the same label in own, null and shuffled: {same}/100")

    on, os_, ns = d[("null", "sequential")], d[("shuffled", "sequential")], d[("shuffled", "null")]
    helps = on[0] >= 5 and on[1] > 0 and os_[0] >= 5 and os_[1] > 0
    flat = all(abs(x[0]) <= 3 or x[1] <= 0 <= x[2] for x in (on, os_, ns))
    lines += ["", "## Pre-declared criteria", "",
              f"- memory path helps retrieval (own − null ≥ +5, CI > 0, and own − shuffled ≥ +5, CI > 0): {'met' if helps else 'not met'}",
              f"- own ≈ null ≈ shuffled (each pairwise difference within ±3 or CI includes 0): {'yes' if flat else 'no'}"
              + (" → any change against untrained is attributed to the extra parameters, not to memory" if flat else "")]

    log = load_jsonl(args.run_dir / "log.jsonl")
    lines += ["", "## Training curve (per epoch; validation accuracy = automatic metric, used for checkpoint selection)", "",
              "| epoch | train mean answer loss | val mean answer loss | record cosine | val auto acc |", "|---:|---:|---:|---:|---:|"]
    val_by_epoch: dict[int, float] = {}
    for r in log:
        if "val" in r:
            val_by_epoch[r["epoch"]] = r["val"]["accuracy"]
    seen = {}
    for r in log:
        if "train_mean_answer_loss" in r:
            seen[r["epoch"]] = r  # the resume re-logs nothing before epoch 14; keep the last record per epoch
    for e, r in sorted(seen.items()):
        v = val_by_epoch.get(e)
        lines.append(f"| {e} | {r['train_mean_answer_loss']:.4f} | {r['val_mean_answer_loss']:.4f} | "
                     f"{r['record_cos_across_sessions']:.4f} | {'' if v is None else f'{v:.2f}'} |")
    best = json.loads((args.run_dir / "best.json").read_text())
    lines.append(f"\nSelected checkpoint: step {best['step']} (epoch {best['epoch']}), val auto {best['score']:.2f}.")
    text = "\n".join(lines) + "\n"
    (args.eval_dir / "analysis.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
