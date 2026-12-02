#!/usr/bin/env python3
"""Stage 0 (no training): how well do mention keys select the states holding the gold passage?

Runs on the *calibration* corpus only (the 1,024 train passages of banks-v2 ``calibration.jsonl``, each
question asked against that corpus). For every (layer, key normalisation, tau) it builds the concept
layout C and reports, for k states:

  recall     share of questions whose gold passage is in a selected state
  coverage   mean number of distinct passages in the selected states
  enrichment recall / (coverage / corpus size): gain over choosing passages at random with the same coverage

plus layout statistics (states, size distribution, replication, surface purity / fragmentation of nodes)
and the statement-vs-question alignment of mention keys. Text routing (BM25) and random routing are
reported once. ``choose`` applies the pre-declared selection rule and writes the choices file.

Selection rule (README): among all (layer, norm, tau), maximise recall at k = 2 subject to mean coverage
<= --max-coverage passages; ties go to lower coverage.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path

import torch

from concept_common import BANKS_DIR, GLOBAL_DIR, WORK_DIR, KeyTable, calibration_qids, load_rows, make_instance
from memwmlm.memory import concept_index as ci


def surface(text: str) -> str:
    return re.sub(r"^(the|a|an)\s+", "", text.strip().lower())


def layout_stats(layout: ci.Layout, table: KeyTable, ids: list[str]) -> dict:
    sizes = sorted(layout.sizes())
    by_surface: dict[str, set[int]] = defaultdict(set)
    purity = []
    node_surfaces: list[list[str]] = [[] for _ in range(layout.n_states)]
    # surfaces per node need the mention -> node map; recompute by nearest node key (the node a mention joined)
    for p, tid in enumerate(ids):
        keys = table.mentions(tid)
        if keys.shape[0] == 0:
            continue
        nearest = (keys @ layout.keys.T).argmax(dim=1).tolist()
        for m, j in zip(table.spans(tid), nearest):
            node_surfaces[j].append(surface(m["text"]))
            by_surface[surface(m["text"])].add(j)
    for surfs in node_surfaces:
        if surfs:
            purity.append(max(surfs.count(s) for s in set(surfs)) / len(surfs))
    repeated = [len(v) for s, v in by_surface.items() if sum(s == x for surfs in node_surfaces for x in surfs) >= 2]
    return {"states": layout.n_states, "size_mean": round(statistics.mean(sizes), 2), "size_median": sizes[len(sizes) // 2],
            "size_p90": sizes[int(0.9 * len(sizes))], "size_max": sizes[-1], "replication": round(layout.replication, 2),
            "singleton_states": sum(s == 1 for s in sizes), "surface_purity": round(statistics.mean(purity), 3),
            "states_per_repeated_surface": round(statistics.mean(repeated), 2) if repeated else None}


def alignment(table: KeyTable, ids: list[str], questions: list[dict]) -> dict:
    """Do the keys of one concept agree between a statement and a question about it?"""

    corpus_keys, corpus_surf = [], []
    for tid in ids:
        keys = table.mentions(tid)
        corpus_keys.append(keys)
        corpus_surf.extend(surface(m["text"]) for m in table.spans(tid))
    corpus_keys = torch.cat(corpus_keys)
    same_cos, hits, total = [], 0, 0
    for q in questions:
        qk = table.mentions(f"q:{q['question_id']}")
        spans = table.spans(f"q:{q['question_id']}")
        for i, span in enumerate(spans):
            if span["fallback"]:
                continue
            s = surface(span["text"])
            matches = [j for j, c in enumerate(corpus_surf) if c == s]
            if not matches:
                continue
            sims = corpus_keys @ qk[i]
            same_cos.append(float(sims[matches].max()))
            hits += corpus_surf[int(sims.argmax())] == s
            total += 1
    rand = float((corpus_keys[torch.randint(0, corpus_keys.shape[0], (2000,))]
                  * corpus_keys[torch.randint(0, corpus_keys.shape[0], (2000,))]).sum(-1).mean())
    return {"question_mentions_with_same_surface_in_corpus": total,
            "mean_cos_to_best_same_surface": round(statistics.mean(same_cos), 3) if same_cos else None,
            "nearest_mention_is_same_surface": round(hits / total, 3) if total else None,
            "mean_cos_random_mention_pairs": round(rand, 3)}


def route_eval(layout: ci.Layout, table: KeyTable, instance, ks: list[int]) -> dict:
    kmax = max(ks)
    out = {k: {"hit": [], "cov": [], "named_hit": [], "desc_hit": []} for k in ks}
    n = len(instance.passage_ids)
    for q in instance.questions:
        qk = table.mentions(f"q:{q['question_id']}")
        states, _ = ci.route_concept_states(layout, qk, kmax)
        for k in ks:
            chosen = states[:k]
            passages = {p for s in chosen for p in layout.members[s]}
            hit = float(q["gold"] in passages)
            out[k]["hit"].append(hit)
            out[k]["cov"].append(len(passages))
            out[k]["named_hit" if q["named"] else "desc_hit"].append(hit)
    res = {}
    for k, v in out.items():
        recall = statistics.mean(v["hit"])
        cov = statistics.mean(v["cov"])
        res[str(k)] = {"recall": round(recall, 4), "coverage": round(cov, 2),
                       "enrichment": round(recall / max(cov / n, 1e-9), 2),
                       "recall_named": round(statistics.mean(v["named_hit"]), 4) if v["named_hit"] else None,
                       "recall_descriptive": round(statistics.mean(v["desc_hit"]), 4) if v["desc_hit"] else None}
    return res


def baselines(instance, ks: list[int], seed: int = 0) -> dict:
    rng = random.Random(seed)
    n = len(instance.passage_ids)
    bm25 = {k: [] for k in ks}
    for q in instance.questions:
        ranked = instance.bm25_rank(q["question"])
        for k in ks:
            bm25[k].append(float(q["gold"] in ranked[:k]))
    return {"bm25_passage_recall": {str(k): round(statistics.mean(v), 4) for k, v in bm25.items()},
            "random_passage_recall": {str(k): round(k / n, 4) for k in ks}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--texts", type=Path, default=WORK_DIR / "texts.jsonl")
    p.add_argument("--keys", type=Path, default=WORK_DIR / "keys.pt")
    p.add_argument("--layers", default="6,9,12,15,18,21")
    p.add_argument("--norms", default="center,zscore")
    p.add_argument("--source", choices=("context", "isolated"), default="context",
                   help="isolated = mention surface encoded alone (diagnostic arm; not part of the selection rule)")
    p.add_argument("--taus", default="0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95")
    p.add_argument("--ks", default="1,2,4")
    p.add_argument("--max-coverage", type=float, default=32.0)
    p.add_argument("--banks-dir", type=Path, default=BANKS_DIR)
    p.add_argument("--global-dir", type=Path, default=GLOBAL_DIR)
    p.add_argument("--output", type=Path, default=WORK_DIR / "stage0_calibration.json")
    args = p.parse_args()
    ks = [int(x) for x in args.ks.split(",")]
    rows = load_rows(args.global_dir / "questions.jsonl")
    cal = calibration_qids(args.banks_dir)
    records = []
    baseline = None
    for layer in (int(x) for x in args.layers.split(",")):
        for norm in args.norms.split(","):
            table = KeyTable(args.texts, args.keys, layer, norm, cal, source=args.source)
            instance = make_instance("calibration", cal, cal, rows, table)
            if baseline is None:
                baseline = baselines(instance, ks)
                baseline["questions"] = len(instance.questions)
                baseline["questions_named"] = sum(q["named"] for q in instance.questions)
                baseline["corpus_passages"] = len(instance.passage_ids)
                print(json.dumps(baseline), flush=True)
            align = alignment(table, instance.passage_ids, instance.questions)
            for tau in (float(x) for x in args.taus.split(",")):
                layout = table.build_layout(instance.passage_ids, tau)
                rec = {"layer": layer, "norm": norm, "tau": tau, "alignment": align,
                       "layout": layout_stats(layout, table, instance.passage_ids),
                       "routing": route_eval(layout, table, instance, ks)}
                records.append(rec)
                r2 = rec["routing"].get("2", rec["routing"][str(ks[0])])
                print(f"L{layer:>2} {norm:<6} tau {tau:.2f} states {rec['layout']['states']:>5} "
                      f"size_med {rec['layout']['size_median']} p90 {rec['layout']['size_p90']} max {rec['layout']['size_max']} | "
                      f"k2 recall {r2['recall']:.3f} cov {r2['coverage']:.1f} enr {r2['enrichment']:.1f}", flush=True)
    feasible = [r for r in records if r["routing"]["2"]["coverage"] <= args.max_coverage]
    best = max(feasible, key=lambda r: (r["routing"]["2"]["recall"], -r["routing"]["2"]["coverage"])) if feasible else None
    result = {"source": args.source, "baselines": baseline, "records": records, "rule": f"max recall@2 s.t. coverage@2 <= {args.max_coverage}",
              "chosen": None if best is None else {"layer": best["layer"], "norm": best["norm"], "tau": best["tau"]}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    print("CHOSEN", json.dumps(result["chosen"]))


if __name__ == "__main__":
    main()
