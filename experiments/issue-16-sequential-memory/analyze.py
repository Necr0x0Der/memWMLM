#!/usr/bin/env python3
"""Issue #16: every analysis table of stages 0-6 (CPU only). One subcommand per stage:

    analyze.py stage0 [--prompt plain]         -> runs/issue-16/analysis-<prompt>.md
    analyze.py stage1 [--eval-dir DIR]         -> runs/issue-16/stage1-eval/analysis.md
    analyze.py stage2 [--eval-dir DIR]         -> runs/issue-16/stage2-eval/analysis.md (also stage2-eval-100ep)
    analyze.py stage5 [--eval-dir D --run-dir D] -> runs/issue-16/stage5-eval/analysis.md
    analyze.py stage6                          -> runs/issue-16/stage6-analysis.md

Paired bootstrap over questions: 10,000 resamples, seed 20261111; each subcommand starts its own generator.
Merged on 2026-12-14 from ``analyze.py`` (stage 0), ``analyze_stage1.py``, ``analyze_stage2.py``,
``analyze_stage5.py`` and ``analyze_stage6.py``: each former ``main()`` is one function below with its code
unchanged, except that the stage-1 metric is called by its new name ``auto_correct_stage1``; the shared
helpers were identical and are kept once. Every subcommand was checked to write exactly the file its former
script wrote, on the committed records.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import ROOT, SPLIT, auto_correct, auto_correct_stage1, load_jsonl

RUNS = ROOT / "runs" / "issue-16"
MODELS = ("Qwen3-1.7B", "Qwen3-4B")
TYPES = ("single-session-user", "single-session-assistant", "single-session-preference",
         "multi-session", "temporal-reasoning", "knowledge-update")
MEMORY_TYPES = ("multi-session", "temporal-reasoning", "knowledge-update")
SEED, RESAMPLES = 20261111, 10_000
NAMES = {"sequential": "own", "null": "null", "shuffled": "shuffled", "lora": "LoRA control", "untrained": "untrained 1.7B"}
MEM_RUNS = {2: "stage6-mem-ctx", 3: "stage6-mem-lora-ctx", 4: "stage6-mem-noctx"}
RUN_DIRS = {1: "stage6-lora-ctx", **MEM_RUNS}
CONDS = ("sequential", "null", "shuffled")
COND_NAME = {"sequential": "own", "null": "null", "shuffled": "shuffled"}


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


def fmt(t: tuple[float, float, float] | None) -> str:
    return "—" if t is None else f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"


def judged(path: Path) -> dict[str, bool]:
    return {j["question_id"]: bool(j["label"]) for j in load_jsonl(path)}


def stage0(args: argparse.Namespace) -> None:
    """Issue #16 stage 0: accuracies, paired bootstrap CIs and the pre-declared criterion.

    Reads ``runs/issue-16/gen-<model>-<prompt>.jsonl`` and the matching
    ``judgments-<model>-<prompt>.jsonl`` for Qwen3-1.7B and Qwen3-4B, prints markdown
    tables and writes them to ``runs/issue-16/analysis-<prompt>.md``.

    Criterion (README, pre-registered 2026-12-04): 4B - 1.7B >= 10 points overall with
    CI > 0, and CI > 0 in at least two of multi-session, temporal-reasoning,
    knowledge-update. Paired bootstrap over questions: 10,000 resamples, seed 20261111.
    """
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


def stage1(args: argparse.Namespace) -> None:
    """Issue #16 stage 1: accuracies per condition, paired differences and the pre-declared criteria.

    Reads ``runs/issue-16/stage1-eval/gen-<condition>.jsonl`` (automatic metric in every record) and, where
    present, ``runs/issue-16/stage1-eval/judgments-<condition>.jsonl`` (Claude, official rubric). Stage-0
    full-context results come from ``runs/issue-16/judgments-Qwen3-1.7B-plain.jsonl`` and the automatic
    metric recomputed on ``gen-Qwen3-1.7B-plain.jsonl``.

    Paired comparisons use the automatic metric on both sides (every condition has it); judged accuracies
    are reported next to it, with judge/automatic agreement on the judged conditions.
    """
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
        r["auto_correct"] = auto_correct_stage1(r["hypothesis"], str(r["answer"]),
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


def stage2(args: argparse.Namespace) -> None:
    """Issue #16 stage 2: accuracies on the test partition, paired differences, the gate and the criteria.

    Reads ``runs/issue-16/stage2-eval/gen-<condition>.jsonl`` and ``judgments-<condition>.jsonl`` (all
    conditions are judged on all test questions in stage 2, so paired differences use the judged labels;
    the automatic metric is reported alongside). The stage-0 full-context 1.7B and 4B outputs are
    restricted to the test ids as references. Gate results are read from ``runs/issue-16/stage2-copy*/best.json``.
    """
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


def stage5(args: argparse.Namespace) -> None:
    """Issue #16 stage 5: the cell memory with the history also in context. Test accuracies, paired
    differences and the pre-declared criteria (README, "Stage 5").

    Reads ``runs/issue-16/stage5-eval/{gen,judgments}-{sequential,null,shuffled}.jsonl`` (condition
    "sequential" is the README's "own"), the LoRA control from ``runs/issue-16/stage2-eval``, the stage-0
    full-context 1.7B as the untrained reference, and the training log of ``runs/issue-16/stage5-qa-context``.
    Bootstrap as in ``stage2``.
    """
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


def stage6(args: argparse.Namespace) -> None:
    """Issue #16 stage 6: four runs from the same initialization. Test accuracies, paired differences and the
    pre-declared criteria A, B, C (README, "Stage 6").

    Reads the judged test outputs of the four runs (``runs/issue-16/stage6-*-eval/judgments-*.jsonl``; condition
    "sequential" is the README's "own"), the stage-2 LoRA control and the stage-0 untrained 1.7B as references, and
    the per-epoch training records of each run's ``log.jsonl``. Writes ``runs/issue-16/stage6-analysis.md``.
    Bootstrap as in ``stage2``.
    """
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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="stage", required=True)
    s = sub.add_parser("stage0", help="gap check, 1.7B vs 4B, all 500 questions")
    s.add_argument("--prompt", default="plain")
    s = sub.add_parser("stage1", help="per-session records trained on generated dialogues")
    s.add_argument("--eval-dir", type=Path, default=RUNS / "stage1-eval")
    s = sub.add_parser("stage2", help="custom split: gate G, LoRA control, step B")
    s.add_argument("--eval-dir", type=Path, default=RUNS / "stage2-eval")
    s = sub.add_parser("stage5", help="cell memory with the history in context")
    s.add_argument("--eval-dir", type=Path, default=RUNS / "stage5-eval")
    s.add_argument("--run-dir", type=Path, default=RUNS / "stage5-qa-context")
    sub.add_parser("stage6", help="four runs from one initialization")
    args = p.parse_args()
    {"stage0": stage0, "stage1": stage1, "stage2": stage2, "stage5": stage5, "stage6": stage6}[args.stage](args)


if __name__ == "__main__":
    main()
