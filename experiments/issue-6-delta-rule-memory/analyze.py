#!/usr/bin/env python3
"""Issue #6 result analysis: library (load, bootstrap_diff; imported by ci/) and analysis subcommands.

Usage (from the repo root): python experiments/issue-6-delta-rule-memory/analyze.py <subcommand> [args]

  summary            former analyze.py
  global-summary     former analyze_global.py
  global-bootstrap   former bootstrap_global.py
  select-expand      former select_v1_expand.py
  select-gate        former select_capacity_gate.py
  score-sweep        former score_sweep.py
  first-token        former check_first_token.py

Merged 2026-12-02 from one script per subcommand; each script's code is unchanged inside its ``tool_*`` function,
and ``<subcommand> --help`` shows its original description.
"""

from __future__ import annotations

import sys

DOCS = {
    'summary': """Summarise issue #6 result files: EM, paired bootstrap CIs, contamination split.

Every ``*.jsonl`` under the given directories is one (condition, N) run keyed by
question id. For each run this reports exact match, the paired difference to a
reference run (default ``closed_book-N1``) with a bootstrap 95% CI, EM split by
whether the reference was correct (contamination / parametric-knowledge split),
and for counterfactual runs the follow (swapped answer) and resist (original
answer) rates over valid counterfactuals.
""",
    'global-summary': """Contamination split for the global-memory runs (V1 and V2).

"Known" = questions the frozen model answers correctly closed-book (its
pretraining already holds the fact); "unknown" = the rest. A memory that
retrieves facts should help on *unknown* dev_in questions; a generic effect
moves known and unknown alike, and harm shows as losses on known ones.
Prints EM on known / unknown questions per group and run (seed-averaged) and
gained / lost counts vs closed-book.
""",
    'global-bootstrap': """Paired bootstrap 95% CIs (10,000 resamples, seed 20261107) for global-memory comparisons on dev_in.""",
    'select-expand': """Apply the pre-registered gate selection to the expanded-key V1 runs.

Per run directory: gate = argmax train_seen memory EM (ties -> smaller gate);
report that gate's EM on every group and counterfactual follow, next to the
closed-book references.
""",
    'select-gate': """Pick a memory gate on the calibration split: max memory - shuffled EM, ties -> smaller.

Usage: analyze.py select-gate CALIB_DIR CONFIG [N] [CONDITION] [--skip-collapsed]
  N          bank size of the calibration runs (default 16, the capacity test)
  CONDITION  memory condition (default "memory"; its control is "shuffled_" + CONDITION)
  --skip-collapsed  ignore gates where both EMs are below 1% (output collapsed; 0 - 0
                    would otherwise beat negative differences). Added 2026-11-19 for
                    the QA-pair check; earlier selections ran without it.
Prints the gate; details on stderr.
""",
    'score-sweep': """""",
    'first-token': """Does the dropped first token (2026-11-18 review) hide a memory effect?

dev_in passages whose text starts with an answer alias lost (part of) the
answer from the write. Recompute memory − counterfactual on the remaining
dev_in questions for every global run directory with both prediction files.
""",
}

def tool_summary(run: bool = False) -> dict:
    """Former ``analyze.py`` (code unchanged; run=True runs its main)."""
    __doc__ = DOCS['summary']  # noqa: F841 (the script's own docstring, used by its argparse)
    import argparse
    import json
    import random
    from pathlib import Path

    
    def load(path: Path) -> dict[str, dict]:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]
        return {r["question_id"]: r for r in rows}

    
    def bootstrap_diff(a: list[float], b: list[float], resamples: int, seed: int) -> tuple[float, float]:
        rng = random.Random(seed)
        n = len(a)
        diffs = []
        for _ in range(resamples):
            idx = [rng.randrange(n) for _ in range(n)]
            diffs.append(sum(a[i] - b[i] for i in idx) / n)
        diffs.sort()
        return 100 * diffs[int(0.025 * resamples)], 100 * diffs[int(0.975 * resamples) - 1]

    
    def main() -> None:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("dirs", nargs="+", type=Path)
        p.add_argument("--reference", type=Path, default=Path("runs/delta-rule/eval-baselines/closed_book-N1.jsonl"))
        p.add_argument("--resamples", type=int, default=10_000)
        p.add_argument("--seed", type=int, default=20261111)
        p.add_argument("--output", type=Path, default=None)
        args = p.parse_args()

        reference = load(args.reference)
        table = []
        for directory in args.dirs:
            for path in sorted(directory.glob("*.jsonl")):
                run = load(path)
                ids = [i for i in run if i in reference]
                if len(ids) != len(run):
                    raise SystemExit(f"{path}: {len(run) - len(ids)} ids missing from reference")
                em = [run[i]["exact_match"] for i in ids]
                ref = [reference[i]["exact_match"] for i in ids]
                known = [i for i in ids if reference[i]["exact_match"]]
                unknown = [i for i in ids if not reference[i]["exact_match"]]
                low, high = bootstrap_diff(em, ref, args.resamples, args.seed)
                entry = {
                    "run": f"{directory.name}/{path.stem}",
                    "n": len(ids),
                    "em": 100 * sum(em) / len(ids),
                    "diff_vs_ref": 100 * (sum(em) - sum(ref)) / len(ids),
                    "ci95": [low, high],
                    "em_ref_correct": 100 * sum(run[i]["exact_match"] for i in known) / max(len(known), 1),
                    "em_ref_wrong": 100 * sum(run[i]["exact_match"] for i in unknown) / max(len(unknown), 1),
                }
                cf = [run[i] for i in ids if run[i].get("cf_valid")]
                if cf:
                    entry["cf_follow"] = 100 * sum(r["cf_follow_exact_match"] for r in cf) / len(cf)
                    entry["cf_resist"] = 100 * sum(r["exact_match"] for r in cf) / len(cf)
                table.append(entry)

        header = f"{'run':58} {'n':>5} {'EM':>6} {'Δref':>6} {'95% CI':>15} {'EM|ref✓':>8} {'EM|ref✗':>8} {'follow':>7}"
        print(header)
        for e in table:
            ci = f"[{e['ci95'][0]:+.1f},{e['ci95'][1]:+.1f}]"
            follow = f"{e['cf_follow']:.1f}" if "cf_follow" in e else ""
            print(f"{e['run']:58} {e['n']:5d} {e['em']:6.1f} {e['diff_vs_ref']:+6.1f} {ci:>15} "
                  f"{e['em_ref_correct']:8.1f} {e['em_ref_wrong']:8.1f} {follow:>7}")
        if args.output:
            args.output.write_text(json.dumps(table, indent=2) + "\n")
    if run:
        main()
    return locals()


def tool_global_summary(run: bool = False) -> dict:
    """Former ``analyze_global.py`` (code unchanged; run=True runs its main)."""
    __doc__ = DOCS['global-summary']  # noqa: F841 (the script's own docstring, used by its argparse)
    import argparse
    import json
    import re
    from collections import defaultdict
    from pathlib import Path

    
    def load(path: Path) -> dict[str, float]:
        return {r["question_id"]: r["exact_match"] for r in map(json.loads, path.read_text().splitlines())}

    
    def main() -> None:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("--global-runs", type=Path, default=Path("runs/delta-rule/global-v1/runs"))
        p.add_argument("--v2", type=Path, nargs="*", default=sorted(Path("runs/delta-rule/v2").glob("*/eval")))
        p.add_argument("--reference", default="frozen-delta-g0.3", help="run dir holding closed_book/rag files")
        args = p.parse_args()
        ref = args.global_runs / args.reference
        groups = ("dev_in", "dev_out", "train_heldout")
        closed = {g: load(ref / f"closed_book-{g}.jsonl") for g in groups}
        runs: dict[str, list[Path]] = defaultdict(list)
        for d in sorted(args.global_runs.iterdir()):
            runs[re.sub(r"-s\d+$", "", d.name)].append(d)
        for d in args.v2:
            runs["v2-" + re.sub(r"-s\d+$", "", d.parent.name)].append(d)
        rows = [("closed_book", ref, "closed_book"), ("rag_bm25@1", ref, "rag_bm25@1")]
        print(f"known questions (closed-book correct): " +
              ", ".join(f"{g} {int(sum(closed[g].values()))}/{len(closed[g])}" for g in groups))
        print("| run | " + " | ".join(f"{g} known / unknown | gained / lost" for g in groups) + " |")
        print("|---|" + "---|---|" * len(groups))
        entries = [(name, [path], prefix) for name, path, prefix in rows]
        entries += [(name, dirs, "memory") for name, dirs in runs.items() if name != "lora-null"]
        entries += [(name + " S=0", dirs, "null") for name, dirs in runs.items() if name.startswith("lora")]
        entries += [("v2-" + name[3:] + " cf", dirs, "counterfactual") for name, dirs in runs.items() if name.startswith("v2-")]
        for name, dirs, prefix in entries:
            cells = []
            for g in groups:
                files = [d / f"{prefix}-{g}.jsonl" for d in dirs if (d / f"{prefix}-{g}.jsonl").exists()]
                if not files:
                    cells += ["", ""]
                    continue
                kn, un, gain, lost = [], [], [], []
                for f in files:
                    em = load(f)
                    known = [q for q in em if closed[g].get(q) == 1]
                    unknown = [q for q in em if closed[g].get(q) == 0]
                    kn.append(100 * sum(em[q] for q in known) / len(known))
                    un.append(100 * sum(em[q] for q in unknown) / len(unknown))
                    gain.append(sum(em[q] for q in unknown))
                    lost.append(sum(1 - em[q] for q in known))
                avg = lambda xs: sum(xs) / len(xs)  # noqa: E731
                cells += [f"{avg(kn):.1f} / {avg(un):.1f}", f"{avg(gain):.0f} / {avg(lost):.0f}"]
            if any(cells):
                print(f"| {name} (n={len(dirs)}) | " + " | ".join(cells) + " |")
    if run:
        main()
    return locals()


def tool_global_bootstrap(run: bool = False) -> dict:
    """Former ``bootstrap_global.py`` (code unchanged; run=True runs its main)."""
    __doc__ = DOCS['global-bootstrap']  # noqa: F841 (the script's own docstring, used by its argparse)
    import json
    import os
    import random
    import sys
    from pathlib import Path

    # run dir with closed_book / rag_bm25@1 files (BOOTSTRAP_REF overrides, e.g. the 4B references)
    REF = Path(os.environ.get("BOOTSTRAP_REF", "runs/delta-rule/global-v1/runs/frozen-delta-g0.3"))

    
    def load(path: Path) -> dict[str, float]:
        return {r["question_id"]: r["exact_match"] for r in map(json.loads, path.read_text().splitlines())}

    
    def ci(a: dict, b: dict, n: int = 10_000, seed: int = 20261107) -> tuple[float, float, float]:
        ids = sorted(a)
        diff = [a[i] - b[i] for i in ids]
        rng = random.Random(seed)
        stats = sorted(sum(diff[rng.randrange(len(ids))] for _ in ids) / len(ids) for _ in range(n))
        return 100 * sum(diff) / len(ids), 100 * stats[int(0.025 * n)], 100 * stats[int(0.975 * n)]

    
    def main() -> None:
        closed = load(REF / "closed_book-dev_in.jsonl")
        pairs = [("rag_bm25@1", REF / "rag_bm25@1-dev_in.jsonl", None)]
        for run in sys.argv[1:]:
            d = Path(run)
            label = d.parent.name if d.name == "eval" else d.name
            pairs.append((label, d / "memory-dev_in.jsonl", d / "counterfactual-dev_in.jsonl"))
            if (d / "null-dev_in.jsonl").exists():
                pairs.append((label + " S=0", d / "null-dev_in.jsonl", None))
        print("| run (dev_in) | vs closed-book | vs counterfactual S |")
        print("|---|---|---|")
        for name, path, cf in pairs:
            m = load(path)
            a = "{:+.1f} [{:+.1f}, {:+.1f}]".format(*ci(m, closed))
            b = "{:+.1f} [{:+.1f}, {:+.1f}]".format(*ci(m, load(cf))) if cf and cf.exists() else "—"
            print(f"| {name} | {a} | {b} |")
    if run:
        main()
    return locals()


def tool_select_expand(run: bool = False) -> dict:
    """Former ``select_v1_expand.py`` (code unchanged; run=True runs its main)."""
    __doc__ = DOCS['select-expand']  # noqa: F841 (the script's own docstring, used by its argparse)
    import json
    import re
    import sys
    from pathlib import Path

    # argv[1] = "4b" selects the Qwen3-4B runs (README amendment 2026-11-17)
    # optional argv[2] = another run root, e.g. runs/delta-rule/expand-fixed/4b (README amendment 2026-11-18)
    FOUR_B = len(sys.argv) > 1 and sys.argv[1] == "4b"
    ROOT = Path(sys.argv[2] if len(sys.argv) > 2
                else "runs/delta-rule/qwen3-4b/global/expand" if FOUR_B else "runs/delta-rule/global-v1/expand")
    CLOSED = ({"train_seen": 39.65, "train_heldout": 40.62, "dev_in": 35.16, "dev_out": 32.42} if FOUR_B
              else {"train_seen": 21.9, "train_heldout": 25.6, "dev_in": 18.2, "dev_out": 16.0})

    
    def main() -> None:
        print("| run | gate | train_seen | train_heldout | dev_in | dev_out | cf dev_in (follow) |")
        print("|---|---|---|---|---|---|---|")
        print("| closed-book | — | " + " | ".join(f"{CLOSED[g]}" for g in CLOSED) + " | — |")
        for d in sorted(ROOT.iterdir(), key=lambda p: (p.name.split("-D")[0], int(p.name.split("-D")[1]))):
            if not (d / "meta.json").exists():
                continue
            s = {x["run"]: x for x in json.loads((d / "meta.json").read_text())["summaries"]}
            gates = sorted({float(m.group(1)) for k in s if (m := re.search(r"-g([\d.]+)$", k))})
            best = max(gates, key=lambda g: (s[f"memory-train_seen-g{g}"]["em"], -g))
            em = lambda r: s[f"{r}-g{best}"]["em"]  # noqa: E731
            cf = s[f"counterfactual-dev_in-g{best}"]
            print(f"| {d.name} | {best:g} | {em('memory-train_seen'):.1f} | {em('memory-train_heldout'):.1f} | "
                  f"{em('memory-dev_in'):.1f} | {em('memory-dev_out'):.1f} | "
                  f"{cf['em']:.1f} ({cf.get("cf_follow", float("nan")):.1f}) |")
    if run:
        main()
    return locals()


def tool_select_gate(run: bool = False) -> dict:
    """Former ``select_capacity_gate.py`` (code unchanged; run=True runs its main)."""
    __doc__ = DOCS['select-gate']  # noqa: F841 (the script's own docstring, used by its argparse)
    import json
    import sys
    from pathlib import Path

    
    def em(path: Path) -> float:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        return 100 * sum(r["exact_match"] for r in rows) / len(rows)

    
    def main() -> None:
        skip = "--skip-collapsed" in sys.argv
        argv = [a for a in sys.argv[1:] if a != "--skip-collapsed"]
        root, config = Path(argv[0]), argv[1]
        n = argv[2] if len(argv) > 2 else "16"
        condition = argv[3] if len(argv) > 3 else "memory"
        scores = []
        for g in ("0.05", "0.1", "0.2", "0.5", "1"):
            m = em(root / f"{condition}-{config}-g{g}-N{n}.jsonl")
            s = em(root / f"shuffled_{condition}-{config}-g{g}-N{n}.jsonl")
            collapsed = skip and m < 1 and s < 1
            print(f"{config} gate {g}: {condition} {m:.2f} shuffled {s:.2f} diff {m - s:+.2f}"
                  + (" (collapsed, skipped)" if collapsed else ""), file=sys.stderr)
            if not collapsed:
                scores.append((m - s, -float(g), g))
        print(max(scores)[2])
    if run:
        main()
    return locals()


def tool_score_sweep(run: bool = False) -> dict:
    """Former ``score_sweep.py`` (code unchanged; run=True runs its main)."""
    __doc__ = DOCS['score-sweep']  # noqa: F841 (the script's own docstring, used by its argparse)
    import json,sys,re,collections
    from pathlib import Path
    D=Path(sys.argv[1])
    em={}
    for p in D.glob('*.jsonl'):
        m=re.match(r'(memory|shuffled_memory)-(.+)-N(\d+)$',p.stem)
        if not m: continue
        rows=[json.loads(l) for l in p.read_text().split('\n') if l]
        em[(m[2],m[1],int(m[3]))]=100*sum(r['exact_match'] for r in rows)/len(rows)
    tags=sorted({k[0] for k in em})
    Ns=[1,2,4,16]
    out=[]
    for t in tags:
        try:
            mem=[em[(t,'memory',n)] for n in Ns]; sh=[em[(t,'shuffled_memory',n)] for n in Ns]
        except KeyError: continue
        score=sum(a-b for a,b in zip(mem,sh))/4
        out.append((score,sum(mem)/4,t,mem,sh))
    out.sort(key=lambda x:(-x[0],-x[1]))
    print(f"{'tag':22} {'score':>6} {'memEM':>6}   memory N1/2/4/16        shuffled N1/2/4/16")
    for s,m,t,mem,sh in out:
        print(f"{t:22} {s:6.2f} {m:6.2f}   "+' '.join(f'{x:5.1f}' for x in mem)+'   '+' '.join(f'{x:5.1f}' for x in sh))
    return locals()


def tool_first_token(run: bool = False) -> dict:
    """Former ``check_first_token.py`` (code unchanged; run=True runs its main)."""
    __doc__ = DOCS['first-token']  # noqa: F841 (the script's own docstring, used by its argparse)
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    ci, load = (lambda ns: (ns["ci"], ns["load"]))(tool_global_bootstrap())  # was: from bootstrap_global import ci, load

    data = Path("runs/delta-rule/global-v1")
    corpus = [json.loads(line) for line in (data / "corpus.jsonl").open()]
    questions = {r["question_id"]: r for r in map(json.loads, (data / "questions.jsonl").open())}
    affected = {r["question_id"] for r in corpus if r["group"] == "dev_in" and any(
        a and r["passage"].lower().lstrip().startswith(a.lower()) for a in questions[r["question_id"]]["aliases"])}
    print(f"dev_in passages starting with an answer alias: {len(affected)}")
    print("| run | all: memory − cf | answer fully written: memory − cf |\n|---|---|---|")
    for m in sorted(Path("runs/delta-rule").rglob("memory-dev_in*.jsonl")):
        cf = m.with_name(m.name.replace("memory-", "counterfactual-"))
        if "corpus" in m.name or "smoke" in m.parts or not cf.exists():
            continue
        a, b = load(m), load(cf)
        ids = sorted(set(a) & set(b))
        keep = [i for i in ids if i not in affected]
        full = ci({i: a[i] for i in ids}, {i: b[i] for i in ids})
        part = ci({i: a[i] for i in keep}, {i: b[i] for i in keep})
        print(f"| {m.parent.relative_to('runs/delta-rule')}/{m.stem.replace('memory-dev_in', '')} | "
              f"{full[0]:+.1f} [{full[1]:+.1f}, {full[2]:+.1f}] | {part[0]:+.1f} [{part[1]:+.1f}, {part[2]:+.1f}] (n {len(keep)}) |")
    return locals()

# library API used by ci/ (from analyze import bootstrap_diff, load)
_LIB = tool_summary()
load, bootstrap_diff = _LIB["load"], _LIB["bootstrap_diff"]


COMMANDS = {"summary": tool_summary, "global-summary": tool_global_summary, "global-bootstrap": tool_global_bootstrap, "select-expand": tool_select_expand, "select-gate": tool_select_gate, "score-sweep": tool_score_sweep, "first-token": tool_first_token}


def dispatch() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(__doc__)
    sub = sys.argv[1]
    sys.argv = [f"analyze.py {sub}"] + sys.argv[2:]
    COMMANDS[sub](run=True)


if __name__ == "__main__":
    dispatch()
