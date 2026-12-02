#!/usr/bin/env python3
"""Tables for issue #19: EM per cell with paired bootstrap CIs, the decomposition of the amendment,
routing diagnostics, strata and counterfactual follow rates.

Reads ``--results-dir`` written by ``run_qa.py`` (``<variant>/<cell>-<size>.jsonl``, ``closed_book.jsonl``,
``layouts.jsonl``) and prints markdown.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from memwmlm.memory.concept_index import paired_bootstrap


def load(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {r["question_id"]: r for r in (json.loads(l) for l in path.read_text(encoding="utf-8").split("\n") if l)}


def em(recs: dict[str, dict], ids: list[str]) -> float:
    return 100 * statistics.mean(recs[i]["exact_match"] for i in ids)


def diff(a: dict[str, dict], b: dict[str, dict], ids: list[str], key: str = "exact_match") -> str:
    if not a or not b:
        return "n/a"
    m, lo, hi = paired_bootstrap([a[i][key] for i in ids], [b[i][key] for i in ids])
    return f"{100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--sizes", default="M16,M64,M256,M1024,Mglobal")
    p.add_argument("--group", default=None, help="restrict to a question group (e.g. dev_in for Mglobal)")
    args = p.parse_args()
    d = args.results_dir
    closed = load(d / "closed_book.jsonl")
    cells = ["G", "C.O", "C.OK", "C.K", "C.T", "C.Z", "R.O", "R.OK", "R.K", "P.O", "P.K", "P.T", "P.Z"]

    for size in args.sizes.split(","):
        mem = {c: load(d / "memory" / f"{c}-{size}.jsonl") for c in cells}
        if not any(mem.values()):
            continue
        first = next(v for v in mem.values() if v)
        ids = [i for i, r in first.items() if args.group in (None, r.get("group"))]
        if size == "Mglobal" and args.group is None:
            ids = [i for i, r in first.items() if r.get("group") == "dev_in"]
        print(f"\n## {size} (questions: {len(ids)}" + (f", closed-book {em(closed, ids):.1f}" if closed else "") + ")\n")
        print("| cell | EM | vs closed-book | vs G | gold covered | passages read | states read | MB read |")
        print("|---|---:|---|---|---:|---:|---:|---:|")
        for c in cells:
            r = mem[c]
            if not r or any(i not in r for i in ids):
                continue
            cov = [r[i]["gold_covered"] for i in ids if r[i]["gold_covered"] is not None]
            print(f"| {c} | {em(r, ids):.1f} | {diff(r, closed, ids)} | {diff(r, mem['G'], ids) if c != 'G' else '-'} | "
                  f"{statistics.mean(cov):.2f} | {statistics.mean(r[i]['coverage'] for i in ids):.1f} | "
                  f"{statistics.mean(r[i]['n_states'] for i in ids):.2f} | "
                  f"{statistics.mean(r[i]['bytes_read'] for i in ids) / 1e6:.0f} |")
        pairs = [("R.O - G (capacity + partition, best-case states)", "R.O", "G"),
                 ("C.O - R.O (grouping by concept, best-case states)", "C.O", "R.O"),
                 ("P.O - C.O (interference left in best-case shared states)", "P.O", "C.O"),
                 ("R.OK - G (capacity + partition, gated concept routing)", "R.OK", "G"),
                 ("C.OK - R.OK (grouping by concept, gated concept routing)", "C.OK", "R.OK"),
                 ("P.O - C.OK (interference left in the states concept routing reads)", "P.O", "C.OK"),
                 ("C.K - C.OK (routing gap vs gated concept routing)", "C.K", "C.OK"),
                 ("C.K - C.O (routing gap, C)", "C.K", "C.O"), ("P.K - P.O (routing gap, P)", "P.K", "P.O"),
                 ("P.T - P.O (routing gap, text)", "P.T", "P.O"), ("C.K - C.T (concept vs text routing)", "C.K", "C.T"),
                 ("P.K - P.T (concept vs text routing, per-passage)", "P.K", "P.T"), ("C.K - P.T (concept index vs BM25 passages)", "C.K", "P.T"),
                 ("C.K - C.Z (vs random states)", "C.K", "C.Z"), ("C.K - R.K (concept content vs random content)", "C.K", "R.K")]
        print("\n| difference | EM points [95% CI] |\n|---|---|")
        for name, a, b in pairs:
            if mem[a] and mem[b]:
                print(f"| {name} | {diff(mem[a], mem[b], ids)} |")
        if closed and mem["P.O"]:
            ceiling = em(mem["P.O"], ids) - em(closed, ids)
            print("\nRetention rho = (EM - closed-book) / (P.O EM - closed-book):",
                  ", ".join(f"{c} {(em(mem[c], ids) - em(closed, ids)) / ceiling:.2f}" for c in cells
                            if mem[c] and ceiling > 0 and all(i in mem[c] for i in ids)))

        for variant, label in (("shuffled", "shuffled corpus"), ("ablated", "gold-ablated corpus"),
                               ("counterfactual", "answer-swapped corpus")):
            rows = []
            for c in cells:
                other = load(d / variant / f"{c}-{size}.jsonl")
                if other and mem[c] and all(i in other for i in ids) and all(i in mem[c] for i in ids):
                    line = f"| {c} | {em(mem[c], ids):.1f} | {em(other, ids):.1f} | {diff(mem[c], other, ids)} |"
                    if variant == "counterfactual":
                        line += f" {100 * statistics.mean(other[i]['cf_follow_exact_match'] for i in ids):.1f} |"
                    rows.append(line)
            if rows:
                print(f"\n{label}:\n\n| cell | memory EM | {variant} EM | memory - {variant} |" + (" swapped answer followed % |" if variant == "counterfactual" else ""))
                print("|---|---:|---:|---|" + ("---:|" if variant == "counterfactual" else ""))
                print("\n".join(rows))

        if size == "Mglobal":  # questions whose gold passage is not written (dev_out): harm / spurious gain
            out_ids = [i for i, r in first.items() if r.get("group") == "dev_out"]
            if out_ids and closed:
                print(f"\ndev_out (gold not written, {len(out_ids)} questions; closed-book {em(closed, out_ids):.1f}):\n")
                print("| cell | EM | vs closed-book |\n|---|---:|---|")
                for c in cells:
                    if mem[c] and all(i in mem[c] for i in out_ids):
                        print(f"| {c} | {em(mem[c], out_ids):.1f} | {diff(mem[c], closed, out_ids)} |")

        strata = {"named questions": lambda r: r["named"], "descriptive questions": lambda r: not r["named"]}
        if closed:
            strata.update({"closed-book right": lambda r, _c=closed: _c[r["question_id"]]["exact_match"] > 0,
                           "closed-book wrong": lambda r, _c=closed: _c[r["question_id"]]["exact_match"] == 0})
        print("\n| stratum (n) | " + " | ".join(c for c in ("G", "C.K", "P.K", "P.T", "C.OK", "P.O")) + " |\n|---|" + "---:|" * 6)
        for name, pred in strata.items():
            sel = [i for i in ids if pred(first[i])]
            if sel:
                print(f"| {name} ({len(sel)}) | " + " | ".join(f"{em(mem[c], sel):.1f}" if mem[c] else "-" for c in ("G", "C.K", "P.K", "P.T", "C.OK", "P.O")) + " |")

    layouts = d / "layouts.jsonl"
    if layouts.exists():
        print("\n## Layouts\n\n| instance | variant | layout | states | total state GB | replication | passages/state mean/p50/p90/max | tokens/state mean/p90/max |")
        print("|---|---|---|---:|---:|---:|---|---|")
        seen = {}
        for l in filter(None, layouts.read_text().split("\n")):
            r = json.loads(l)
            seen[(r["instance"], r["variant"], r["layout"])] = r
        for (inst, variant, name), r in seen.items():
            if inst.endswith("-0") or inst.startswith("global"):
                pp, tp = r["passages_per_state"], r["tokens_per_state"]
                print(f"| {inst} | {variant} | {name} | {r['states']} | {r['total_state_bytes'] / 1e9:.2f} | {r['replication']} | "
                      f"{pp['mean']}/{pp['p50']}/{pp['p90']}/{pp['max']} | {tp['mean']}/{tp['p90']}/{tp['max']} |")


if __name__ == "__main__":
    main()
