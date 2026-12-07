#!/usr/bin/env python3
"""Issue #22 analysis: EM per condition and m, paired bootstrap CIs, fidelity ratio F(m), budget, decision rule.

Inputs: one eval output directory per record size (``--run m=DIR``, from eval.py). Baselines (closed-book and
passage in context, frozen Qwen):
  * ``--baselines DIR`` with ``closed_book-N1.jsonl`` / ``oracle_passage-N1.jsonl`` from issue #6 ``run_banks.py``
    (the TriviaQA references fixed in the issue); the in-harness ``closed_book`` / ``text_passage`` of eval.py are
    then printed as a cross-check;
  * without ``--baselines``: the in-harness ``closed_book.jsonl`` / ``text_passage.jsonl`` of the first run
    directory (SQuAD in-domain F, amendment 2026-12-05).
Bootstrap as in issue #6 ``analyze.bootstrap_diff`` (10,000 resamples, seed 20261111).

Decision rule (issue #22, amended 2026-12-05 before any run): carries content at m if record > shuffled and
> null (CI > 0, all questions); proceed to the storage test if, at some m <= 16 with content, F >= 0.6 on all
questions **and** on the answerable subset; "loses most of the answer" if F < 0.5 on all questions at every m <= 16.

Usage (repo root):
  python experiments/issue-22-record-fidelity/analyze.py --baselines runs/record-fidelity/baselines \\
      --run 1=runs/record-fidelity/m1/eval --run 4=runs/record-fidelity/m4/eval --run 16=runs/record-fidelity/m16/eval
  python experiments/issue-22-record-fidelity/analyze.py --title "SQuAD in-domain" --no-decision \\
      --run 1=runs/record-fidelity/m1/eval-squad --run 4=runs/record-fidelity/m4/eval-squad ...
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

SUPPORT = Path("experiments/issue-6-delta-rule-memory/data/passage_support.jsonl")
F_PROCEED, F_LOSES, NEAR_BEST = 0.6, 0.5, 3.0  # fixed in the issue before any run


def load(path: Path) -> dict[str, dict]:
    return {r["question_id"]: r for r in (json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x)}


def bootstrap_diff(a: list[float], b: list[float], resamples: int, seed: int) -> tuple[float, float]:
    """Same procedure as issue #6 ``analyze.bootstrap_diff`` (percent points)."""

    rng = random.Random(seed)
    n = len(a)
    diffs = []
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(a[i] - b[i] for i in idx) / n)
    diffs.sort()
    return 100 * diffs[int(0.025 * resamples)], 100 * diffs[int(0.975 * resamples) - 1]


def em(rows: dict[str, dict], ids: list[str], key: str = "exact_match") -> float:
    return 100 * sum(rows[i][key] for i in ids) / len(ids)


def mean_tokens(rows: dict[str, dict], ids: list[str]) -> str:
    values = [rows[i]["context_tokens"] for i in ids if "context_tokens" in rows[i]]
    return f"{sum(values) / len(values):.0f}" if values else "–"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, help="m=DIR, repeatable")
    p.add_argument("--baselines", type=Path, default=None, help="run_banks.py output dir (TriviaQA primary)")
    p.add_argument("--title", default="TriviaQA banks-v2")
    p.add_argument("--no-decision", action="store_true", help="tables only (e.g. SQuAD in-domain)")
    p.add_argument("--pair", nargs=2, type=Path, metavar=("DIR_A", "DIR_B"), default=None,
                   help="also report record EM of A - B with a paired CI (e.g. primary vs a control run)")
    p.add_argument("--resamples", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=20261111)
    p.add_argument("--output", type=Path, default=None, help="also write the markdown here")
    args = p.parse_args()

    runs = {}
    for spec in args.run:
        m, d = spec.split("=", 1)
        d = Path(d)
        runs[int(m)] = {c.stem: load(c) for c in d.glob("*.jsonl") if c.stem != "reconstructions"}
        runs[int(m)]["_meta"] = json.loads((d / "record.meta.json").read_text())
    first = runs[min(runs)]
    harness = ("closed_book" in first and "text_passage" in first)
    if args.baselines is not None:
        closed = load(args.baselines / "closed_book-N1.jsonl")
        context = load(args.baselines / "oracle_passage-N1.jsonl")
        source = f"issue #6 run_banks.py ({args.baselines})"
    elif harness:
        closed, context = first["closed_book"], first["text_passage"]
        source = "in-harness closed_book / text_passage (eval.py)"
    else:
        raise SystemExit("no baselines: give --baselines or run eval.py with closed_book,text_passage")

    ids_all = sorted(set(closed) & set(context) & set.intersection(*(set(r["record"]) for r in runs.values())))
    subsets = {"all": ids_all}
    support = load(SUPPORT) if SUPPORT.exists() else {}
    answerable = [i for i in ids_all if support.get(i, {}).get("label") == "yes"]
    if answerable:
        subsets["answerable"] = answerable
    ci = lambda a, b, ids: bootstrap_diff([a[i]["exact_match"] for i in ids], [b[i]["exact_match"] for i in ids],  # noqa: E731
                                          args.resamples, args.seed)
    fmt_ci = lambda a, b, ids: (lambda lo, hi, d: f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]")(  # noqa: E731
        *ci(a, b, ids), em(a, ids) - em(b, ids))

    meta = first["_meta"]
    lines = [f"# Issue #22: record fidelity, {args.title} (oracle selection)", "",
             f"Baselines: {source}. Passage: {meta.get('passage_tokens_mean', '?')} tokens / "
             f"{meta.get('passage_bytes_mean', '?')} bytes on average; writer passes per passage: "
             f"{meta.get('writer_passes_per_passage', 1)}.", ""]
    verdict: dict[int, dict] = {}
    for name, ids in subsets.items():
        c, x = em(closed, ids), em(context, ids)
        lines += [f"## {name} ({len(ids)} questions)", "", f"closed-book {c:.1f}, passage in context {x:.1f}"]
        if args.baselines is not None and harness:
            lines.append(f"(in-harness cross-check: closed_book {em(first['closed_book'], ids):.1f}, "
                         f"text_passage {em(first['text_passage'], ids):.1f})")
        lines += ["", "| m | bytes / record | reader context tokens (record / text) | record | null | shuffled "
                  "| no record | record − shuffled | record − null | record − closed | F(m) | cf: EM / follow |",
                  "|---:|---:|---|---:|---:|---:|---:|---|---|---|---:|---|"]
        for m in sorted(runs):
            r = runs[m]
            rec = r["record"]
            cell = lambda cond: f"{em(r[cond], ids):.1f}" if cond in r else "–"  # noqa: E731
            diff = lambda cond: fmt_ci(rec, r[cond], ids) if cond in r else "–"  # noqa: E731
            f_m = (em(rec, ids) - c) / (x - c) if x > c else float("nan")
            cf = "–"
            if "counterfactual_record" in r:
                cfr = r["counterfactual_record"]
                valid = [i for i in ids if cfr[i].get("cf_valid", True)]
                cf = f"{em(cfr, ids):.1f} / {em(cfr, valid, 'cf_follow_exact_match'):.1f}"
            text_tokens = mean_tokens(r["text_passage"], ids) if "text_passage" in r else "–"
            lines.append(f"| {m} | {r['_meta']['record_bytes_bf16']:,} | {mean_tokens(rec, ids)} / {text_tokens} "
                         f"| {em(rec, ids):.1f} | {cell('null_record')} | {cell('shuffled_record')} "
                         f"| {cell('no_record')} | {diff('shuffled_record')} | {diff('null_record')} "
                         f"| {fmt_ci(rec, closed, ids)} | {f_m:.2f} | {cf} |")
            v = verdict.setdefault(m, {})
            v[f"F_{name}"] = f_m
            if name == "all":
                v["em"] = em(rec, ids)
                v["carries_content"] = all(cond in r and ci(rec, r[cond], ids)[0] > 0
                                           for cond in ("shuffled_record", "null_record"))
        lines.append("")

    if not args.no_decision:
        best = max(v["em"] for v in verdict.values())
        smallest = min(m for m, v in verdict.items() if v["em"] >= best - NEAR_BEST)
        f_ans = lambda v: v.get("F_answerable", float("nan"))  # noqa: E731
        proceed = [m for m, v in sorted(verdict.items()) if m <= 16 and v["carries_content"]
                   and v["F_all"] >= F_PROCEED and f_ans(v) >= F_PROCEED]
        loses = all(v["F_all"] < F_LOSES for m, v in verdict.items() if m <= 16)
        lines += ["## Decision rule (issue #22, amended 2026-12-05)", "",
                  *[f"- m = {m}: carries content (record > shuffled and > null, CI > 0): **{v['carries_content']}**; "
                    f"F all = {v['F_all']:.2f}, F answerable = {f_ans(v):.2f}" for m, v in sorted(verdict.items())],
                  f"- proceed to the storage test (F ≥ {F_PROCEED} on all **and** answerable at some m ≤ 16, with "
                  f"content): **{'yes, m = ' + ', '.join(map(str, proceed)) if proceed else 'no'}**",
                  f"- loses most of the answer (F < {F_LOSES} on all at every m ≤ 16): **{loses}**",
                  f"- smallest m within {NEAR_BEST:g} EM of the best: **{smallest}**", ""]
        if "answerable" not in subsets or any(math.isnan(f_ans(v)) for v in verdict.values()):
            lines.append("_Answerable subset missing: the proceed rule cannot be applied._\n")
    if args.pair:
        a, b = (load(d / "record.jsonl") for d in args.pair)
        lines.append(f"## record EM, {args.pair[0]} − {args.pair[1]}\n")
        for name, ids in subsets.items():
            ids = [i for i in ids if i in a and i in b]
            lines.append(f"- {name}: {fmt_ci(a, b, ids)}")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
