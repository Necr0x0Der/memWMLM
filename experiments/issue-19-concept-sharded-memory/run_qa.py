#!/usr/bin/env python3
"""QA with sharded delta-rule memory (issue #19, Phases A-C of the 2026-12-02 amendment).

A *layout* decides which passages share a state (G one state, C concept nodes, R random partition
matched to C, P one state per passage); a *routing* decides which states a question reads (O oracle,
K concept keys, T BM25 text, Z random). A question reads the **mean** of its k selected states
(identical to the mean of the k reads: the read is linear in the state). Qwen is frozen, the reader is
the PR #15 Variant 1 per-token-beta LoRA checkpoint, and memory is always written by frozen Qwen.

Cells (layout.routing): G, C.O, C.K, C.T, C.Z, R.O, R.K, P.O, P.K, P.T, P.Z and, added after the first
M16 results (see README "Post-lock additions"), C.OK and R.OK: concept routing restricted to the states
that hold the gold passage.
Variants: memory (corpus holds the gold passages), shuffled (corpus = unrelated calibration passages),
counterfactual (every corpus passage replaced by its answer-swapped version), ablated (global corpus only:
the dev_in questions asked against the corpus without their own gold passages; the paired substitute for
"shuffled" at global scale, where no unrelated corpus of the same size exists).
Output: one resumable JSONL per (variant, cell, size) under ``--output-dir``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from concept_common import (
    BANKS_DIR, GLOBAL_DIR, WORK_DIR, Instance, KeyTable, calibration_qids, load_rows, make_instance,
)
from run_banks import encode_passages, read_jsonl, render_closed  # noqa: E402
from train_lora_banks import load_lora  # noqa: E402
from triviaqa import score_prediction  # noqa: E402

from memwmlm.memory import concept_index as ci
from memwmlm.models.delta_qwen import DeltaMemoryConfig, DeltaMemoryQwen
from memwmlm.models.qwen import QwenChatPromptFormatter
from memwmlm.models.shard_writer import StateWriter

ALL_CELLS = ("G", "C.O", "C.K", "C.T", "C.Z", "R.O", "R.K", "P.O", "P.K", "P.T", "P.Z", "C.OK", "R.OK")


def git(*cmd: str) -> str | None:
    r = subprocess.run(["git", *cmd], capture_output=True, text=True, check=False)
    return r.stdout.strip() if r.returncode == 0 else None


class Env:
    def __init__(self, args) -> None:
        self.args = args
        self.tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision, local_files_only=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16,
                                                          local_files_only=True).to(args.device).eval()
        self.fmt = QwenChatPromptFormatter(self.tok)
        self.memory = DeltaMemoryQwen(self.model, DeltaMemoryConfig(
            rule="delta", beta=1.0, alpha=1.0, gate=1.0, skip_first_token=True, center_keys=True))
        args.write_batch_size, args.sink_prefix = 64, True
        calib = read_jsonl(args.banks_dir / "calibration.jsonl")[:256]
        k, _, m = encode_passages(self.memory, self.tok, [r["passage"] for r in calib], args)
        self.memory.calibrate_key_mean(k, m)
        del k
        self.loras = load_lora(self.model, self.memory, args.lora)
        sink = self.tok.convert_tokens_to_ids("<|endoftext|>")
        self.writer = StateWriter(self.memory, self.tok, sink, self.loras, batch_size=64)
        L, H, D = len(self.memory.layer_indices), self.memory.num_kv_heads, self.memory.head_dim
        self.state_bytes = L * H * D * D * 4
        self.cache: dict[tuple, torch.Tensor] = {}

    # ------------------------------------------------------------ states
    def state(self, key: tuple, passages: list[str]) -> torch.Tensor:
        if key in self.cache:
            value = self.cache.pop(key)
            self.cache[key] = value
            return value
        value = self.writer.write(passages)
        self.cache[key] = value
        while len(self.cache) > self.args.max_cached_states:
            self.cache.pop(next(iter(self.cache)))
        return value

    def mean_state(self, states: list[torch.Tensor]) -> torch.Tensor:
        if not states:
            return torch.zeros(len(self.memory.layer_indices), self.memory.num_kv_heads, self.memory.head_dim,
                               self.memory.head_dim, device=self.args.device)
        return states[0] if len(states) == 1 else torch.stack(states).mean(dim=0)

    # ------------------------------------------------------------ generation
    @torch.no_grad()
    def generate(self, rows: list[dict], per_row_states: list[torch.Tensor] | None) -> list[str]:
        self.tok.padding_side = "left"
        prompts = [self.fmt(render_closed(r["question"])) for r in rows]
        inputs = self.tok(prompts, padding=True, return_tensors="pt").to(self.args.device)
        if per_row_states is None:
            state = None
        else:
            stacked = torch.stack(per_row_states)  # [B, L, Hkv, D, D]
            state = {index: stacked[:, n] for n, index in enumerate(self.memory.layer_indices)}
        with self.memory.reading(state):
            out = self.model.generate(**inputs, do_sample=False, max_new_tokens=self.args.max_new_tokens,
                                      pad_token_id=self.tok.pad_token_id, top_p=None, top_k=None, temperature=None)
        return [self.tok.decode(ids, skip_special_tokens=True).strip() for ids in out[:, inputs["input_ids"].shape[1]:]]


def layouts_of(table: KeyTable, instance: Instance, tau: float, seed: int, need: set[str]) -> dict[str, ci.Layout]:
    n = len(instance.passage_ids)
    out: dict[str, ci.Layout] = {}
    concept = table.build_layout(instance.passage_ids, tau) if need & {"C", "R", "P"} else None
    if "G" in need:
        out["G"] = ci.global_layout(n)
    if "C" in need or "R" in need or "P" in need:
        out["C"] = concept
    if "R" in need:
        out["R"] = ci.random_matched_layout(concept, n, seed)
    if "P" in need:
        out["P"] = ci.passage_layout(n)
    return out


def route(cell: str, layouts: dict[str, ci.Layout], table: KeyTable, instance: Instance, q: dict, k: int,
          seed: int) -> list[int]:
    """State ids (in the cell's layout) read by question ``q``."""

    layout_name, routing = cell.split(".") if "." in cell else (cell, "-")
    layout = layouts[layout_name]
    if layout_name == "G":
        return [0]
    gold = q["gold"]
    if routing == "O":
        if gold is None:
            return []
        return [gold] if layout_name == "P" else ci.oracle_states(layout, gold, k)
    if routing == "OK":  # concept routing restricted to the states that hold the gold passage
        if gold is None:
            return []
        return ci.gated_states(layout, gold, table.mentions(f"q:{q['question_id']}"), k)
    if routing == "Z":
        return ci.random_states(layout, k, random.Random(f"{seed}:{q['question_id']}"))
    if routing == "K":
        qk = table.mentions(f"q:{q['question_id']}")
        if layout_name == "P":
            return ci.top_passages(ci.passage_scores(layouts["C"], qk), k)
        return ci.route_concept_states(layout, qk, k)[0]
    if routing == "T":
        ranked = instance.bm25_rank(q["question"])
        return ranked[:k] if layout_name == "P" else ci.states_for_passages(layout, ranked, k)
    raise ValueError(cell)


def layout_report(layout: ci.Layout, instance: Instance, env: Env, name: str) -> dict:
    sizes = sorted(layout.sizes())
    tokens = [len(env.tok(t, add_special_tokens=False)["input_ids"]) for t in instance.passage_texts]
    state_tokens = sorted(sum(tokens[p] for p in m) for m in layout.members)
    q = lambda v, f: v[min(len(v) - 1, int(f * len(v)))]
    return {"instance": instance.name, "layout": name, "states": layout.n_states, "total_state_bytes": layout.n_states * env.state_bytes,
            "replication": round(layout.replication, 3), "passages_per_state": {"mean": round(sum(sizes) / len(sizes), 2),
            "p50": q(sizes, 0.5), "p90": q(sizes, 0.9), "max": sizes[-1]},
            "tokens_per_state": {"mean": round(sum(state_tokens) / len(state_tokens), 1), "p90": q(state_tokens, 0.9),
                                 "max": state_tokens[-1]},
            "largest_states_hold_share_of_passage_slots": round(sum(sizes[-max(1, len(sizes) // 100):]) / max(sum(sizes), 1), 3)}


def run_instance(env: Env, table: KeyTable, instance: Instance, variant: str, size_tag: str, cells: list[str],
                 args, out_dir: Path, reports: list[dict]) -> None:
    if variant in ("shuffled", "ablated"):  # the gold passage is absent: oracle routing is undefined
        cells = [c for c in cells if not c.endswith((".O", ".OK"))]
    need = {c.split(".")[0] for c in cells}
    layouts = layouts_of(table, instance, args.tau, args.seed, need)
    env.cache.clear()
    for name, layout in layouts.items():
        if name in "GCRP":
            reports.append({**layout_report(layout, instance, env, name), "variant": variant})
    for cell in cells:
        layout_name = cell.split(".")[0]
        layout = layouts[layout_name]
        out = out_dir / variant / f"{cell}-{size_tag}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        done = {json.loads(l)["question_id"] for l in out.read_text(encoding="utf-8").split("\n") if l} if out.exists() else set()
        todo = [q for q in instance.questions if q["question_id"] not in done]
        if not todo:
            continue
        started = time.perf_counter()
        with out.open("a", encoding="utf-8") as handle:
            for start in range(0, len(todo), args.batch_size):
                rows = todo[start : start + args.batch_size]
                routed = [route(cell, layouts, table, instance, q, args.k, args.seed) for q in rows]
                states = []
                for ids in routed:
                    parts = [env.state((instance.name, variant, layout_name, s),
                                       [instance.passage_texts[p] for p in layout.members[s]]) for s in ids]
                    states.append(env.mean_state(parts))
                preds = env.generate(rows, states)
                for q, ids, pred in zip(rows, routed, preds, strict=True):
                    covered = {p for s in ids for p in layout.members[s]}
                    em, f1 = score_prediction(pred, q["aliases"])
                    rec = {"question_id": q["question_id"], "instance": instance.name, "prediction": pred,
                           "exact_match": em, "f1": f1, "states": ids, "n_states": len(ids), "coverage": len(covered),
                           "gold_covered": None if q["gold"] is None else int(q["gold"] in covered),
                           "named": q["named"], "group": q.get("group"), "bytes_read": len(ids) * env.state_bytes}
                    if variant == "counterfactual":
                        cf_em, cf_f1 = score_prediction(pred, q["counterfactual"]["aliases"])
                        rec.update({"cf_follow_exact_match": cf_em, "cf_valid": q["counterfactual"]["valid"]})
                    handle.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
                handle.flush()
        print(json.dumps({"cell": cell, "variant": variant, "size": size_tag, "instance": instance.name,
                          "questions": len(todo), "seconds": round(time.perf_counter() - started, 1)}), flush=True)


def build_instances(args, rows, table) -> list[tuple[str, str, list[Instance]]]:
    """(variant, size tag, instances) in run order."""

    if args.split == "calibration":
        questions = calibration_qids(args.banks_dir)
    else:
        questions = [r["question_id"] for r in read_jsonl(args.banks_dir / "eval.jsonl")]
    calibration = calibration_qids(args.banks_dir)
    plans = []
    for size in args.sizes:
        n = len(questions)
        if n % size:
            continue
        banks = [questions[i : i + size] for i in range(0, n, size)]
        for variant in args.variants:
            if variant != "memory" and args.split != "eval":
                continue
            instances = []
            for b, bank in enumerate(banks):
                if variant == "memory":
                    inst = make_instance(f"bank{size}-{b}", bank, bank, rows, table)
                elif variant == "counterfactual":
                    inst = make_instance(f"bank{size}-{b}-cf", bank, bank, rows, table, counterfactual=set(bank))
                else:  # shuffled: unrelated calibration passages, same corpus size
                    pool = [c for c in calibration if c not in set(questions)]
                    offset = (b * size) % max(len(pool) - size + 1, 1)
                    inst = make_instance(f"bank{size}-{b}-shuf", pool[offset : offset + size], bank, rows, table)
                instances.append(inst)
            plans.append((variant, f"M{size}", instances))
    if args.global_corpus:
        corpus = read_jsonl(args.global_dir / "corpus.jsonl")
        qids = [c["question_id"] for c in corpus]
        asked = [r["question_id"] for r in read_jsonl(args.banks_dir / "eval.jsonl")]
        for variant in args.variants:
            if variant == "shuffled":
                continue
            if variant == "ablated":  # same dev_in questions, corpus without their gold passages (paired control)
                kept = [c["question_id"] for c in corpus if c["group"] != "dev_in"]
                inst = make_instance("global-abl", kept, [q for q in asked if rows[q]["group"] == "dev_in"], rows, table)
                plans.append((variant, "Mglobal", [inst]))
                continue
            cf = {c["question_id"] for c in corpus if c["group"] == "dev_in"} if variant == "counterfactual" else set()
            inst = make_instance("global-cf" if cf else "global", qids, [q for q in asked if not cf or rows[q]["group"] == "dev_in"],
                                 rows, table, counterfactual=cf)
            plans.append((variant, "Mglobal", [inst]))
    return plans


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lora", type=Path, required=True, help="PR #15 V1 per-token-beta reader checkpoint")
    p.add_argument("--texts", type=Path, default=WORK_DIR / "texts.jsonl")
    p.add_argument("--keys", type=Path, default=WORK_DIR / "keys.pt")
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--norm", default="center")
    p.add_argument("--tau", type=float, required=True)
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split", choices=("eval", "calibration"), default="eval")
    p.add_argument("--sizes", type=lambda s: [int(x) for x in s.split(",") if x], default=[16, 64, 256, 1024])
    p.add_argument("--global-corpus", action="store_true")
    p.add_argument("--variants", type=lambda s: s.split(","), default=["memory"])
    p.add_argument("--cells", type=lambda s: s.split(","), default=list(ALL_CELLS))
    p.add_argument("--closed-book", action="store_true", help="also run closed-book with the same LoRA (no memory)")
    p.add_argument("--banks-dir", type=Path, default=BANKS_DIR)
    p.add_argument("--global-dir", type=Path, default=GLOBAL_DIR)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--max-cached-states", type=int, default=2000)
    p.add_argument("--limit", type=int, default=None, help="first K questions of every instance (smoke tests)")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    bad = [c for c in args.cells if c not in ALL_CELLS]
    if bad:
        raise SystemExit(f"unknown cells {bad}")

    rows = load_rows(args.global_dir / "questions.jsonl")
    table = KeyTable(args.texts, args.keys, args.layer, args.norm, calibration_qids(args.banks_dir), args.device)
    env = Env(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    meta = {"args": {k: str(v) for k, v in vars(args).items()}, "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain")), "torch": torch.__version__,
            "banks_manifest_sha256": hashlib.sha256((args.banks_dir / "manifest.json").read_bytes()).hexdigest(),
            "texts_sha256": hashlib.sha256(args.texts.read_bytes()).hexdigest()}
    (args.output_dir / f"meta-{'-'.join(args.variants)}-{args.split}.json").write_text(json.dumps(meta, indent=2) + "\n")

    if args.closed_book:
        questions = calibration_qids(args.banks_dir) if args.split == "calibration" else \
            [r["question_id"] for r in read_jsonl(args.banks_dir / "eval.jsonl")]
        inst = make_instance("closed", [], questions, rows, table)
        out = args.output_dir / "closed_book.jsonl"
        if not out.exists():
            with out.open("w") as handle:
                for start in range(0, len(inst.questions), args.batch_size):
                    batch = inst.questions[start : start + args.batch_size]
                    for q, pred in zip(batch, env.generate(batch, None), strict=True):
                        em, f1 = score_prediction(pred, q["aliases"])
                        handle.write(json.dumps({"question_id": q["question_id"], "prediction": pred, "exact_match": em,
                                                 "f1": f1, "named": q["named"], "group": q.get("group")}) + "\n")

    reports: list[dict] = []
    for variant, size_tag, instances in build_instances(args, rows, table):
        for inst in instances:
            if args.limit:
                inst.questions = inst.questions[: args.limit]
            run_instance(env, table, inst, variant, size_tag, args.cells, args, args.output_dir, reports)
    with (args.output_dir / "layouts.jsonl").open("a") as handle:
        for r in reports:
            handle.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
