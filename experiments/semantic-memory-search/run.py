#!/usr/bin/env python3
"""Train the value channel; evaluate automatic streaming memory and BM25."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import string
import subprocess
import time

from data import gold_at, read_worlds
from store import Episodes, Fact, Facts, validate_ops, validate_route


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def normalize(text):
    return text.strip().rstrip(".").casefold()


def correct_answer(prediction, question):
    if question.get("answer_format") == "list" and question["answer"] != "Unknown":
        try:
            predicted, expected = json.loads(prediction), json.loads(question["answer"])
            if not isinstance(predicted, list) or not all(isinstance(x, str) for x in predicted):
                return False
            names = [normalize(x) for x in predicted]
            return len(names) == len(set(names)) and sorted(names) == sorted(normalize(x) for x in expected)
        except (ValueError, TypeError):
            return False
    if question.get("source") == "squad":
        def squad_normalize(value):
            value = "".join(c for c in value.lower() if c not in string.punctuation)
            return " ".join(re.sub(r"\b(a|an|the)\b", " ", value).split())
        return any(squad_normalize(prediction) == squad_normalize(a)
                   for a in question.get("aliases", [question["answer"]]))
    return normalize(prediction) == normalize(question["answer"])


def provenance(args):
    import torch
    import transformers
    from neural import MODEL, REVISION, PROMPT_VERSION, RECORD_PATH
    code = Path(__file__).parent
    manifest = json.loads((args.data / "manifest.json").read_text())
    actual_hashes = {split: sha(args.data / f"{split}.jsonl") for split in ("train", "validation", "test")}
    if any(actual_hashes[s] != manifest["files"][s]["sha256"] for s in actual_hashes):
        raise ValueError("dataset files differ from their manifest")
    return {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "model": MODEL, "revision": REVISION, "prompt": PROMPT_VERSION,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "git": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "dirty": subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout,
            "code_sha256": {p.name: sha(p) for p in sorted(code.glob("*.py"))},
            "reused_record_model_sha256": sha(RECORD_PATH),
            "data_manifest": manifest, "data_sha256": actual_hashes,
            "tiny_random_model": args.tiny}


def new_backend(args, checkpoint=None):
    import torch
    from neural import Backend, load_model, record, MODEL, REVISION
    model, tokenizer = load_model(args.device, args.tiny, not args.allow_download)
    if checkpoint:
        cp = torch.load(checkpoint, map_location="cpu", weights_only=False)  # own/trusted checkpoints only
        if cp["model"] != MODEL or cp["revision"] != REVISION or cp["tiny"] != args.tiny:
            raise ValueError("checkpoint/model mismatch")
        backend = Backend(model, tokenizer, record.RecordConfig.from_json(cp["config"]))
        backend.memory.load_trainable_state(cp["state"])
    else:
        backend = Backend(model, tokenizer, record.RecordConfig(
            memory_tokens=args.memory_tokens, lora_rank=args.rank, lora_alpha=2 * args.rank,
            projector_hidden=32 if args.tiny else 2048))
    return backend


def examples(worlds):
    result = []
    for world in worlds:
        if not world.get("has_annotations", True) and not world.get("training_annotations"):
            raise ValueError("natural-text training requires question-blind write annotations first")
        for q in world["queries"]:
            state = gold_at(world, q["prefix"])
            if world.get("training_annotations"):
                # Training-only paragraph provenance chooses all extracted facts from
                # that paragraph, not a span selected by looking at the gold answer.
                q = {**q, "addresses": [list(k) for k, v in state.items()
                                          if set(v["sources"]) & set(q["sources"])]}
            result.append((state, q))
    return result


def example_loss(backend, item, decode_weight=0.):
    from neural import READ_FACTS
    state, q = item
    rows = []
    for entity, relation in q["addresses"]:
        fact = state.get((entity, relation))
        if fact:
            op = {"entity": fact["writer_entity"], "relation": fact["writer_relation"],
                  "observation": fact["observation"], "span": fact["span"]}
            rows.append((entity, relation, backend.encode_tensor(op)))
    qa = backend.loss(q["question"], rows, q["answer"])
    if decode_weight and rows:
        target = {"facts": [{"entity": e, "relation": r, "value": state[(e, r)]["value"]}
                            for e, r, _ in rows]}
        decoded = backend.loss("Read every supplied row.", rows,
                               json.dumps(target, ensure_ascii=False), instruction=READ_FACTS)
        return qa + decode_weight * decoded
    return qa


def train(args):
    import torch
    from neural import MODEL, REVISION
    if args.steps < 1 or args.val_every < 1 or args.val_questions < 1:
        raise ValueError("positive steps/validation settings required")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    backend = new_backend(args)
    all_train_rows = examples(read_worlds(args.data / "train.jsonl"))
    # With no selected records the answer pass is entirely frozen: no gradient
    # can reach the interface. Keep these questions in evaluation, not optimizer steps.
    train_rows = [(state, q) for state, q in all_train_rows
                  if any(tuple(address) in state for address in q["addresses"])]
    val_rows = examples(read_worlds(args.data / "validation.jsonl"))
    rng.shuffle(val_rows)
    val_rows = val_rows[:args.val_questions]
    if not train_rows or not val_rows:
        raise ValueError("train and validation must be nonempty")
    params = [p for p in backend.memory.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    meta = provenance(args)
    meta["trainable_parameters"] = sum(p.numel() for p in params)
    meta["excluded_no_record_train_questions"] = len(all_train_rows) - len(train_rows)
    meta["validation_ids"] = [q["id"] for _, q in val_rows]
    write_json(args.output / "run.json", meta)
    best = float("inf")
    with (args.output / "train.jsonl").open("w") as log:
        for step in range(args.steps + 1):
            if step:
                optimizer.zero_grad(set_to_none=True)
                loss = example_loss(backend, rng.choice(train_rows), args.decode_weight)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"nonfinite loss at step {step}")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(params, 1.)
                if not torch.isfinite(norm):
                    raise RuntimeError(f"nonfinite gradient at step {step}")
                optimizer.step()
                log.write(json.dumps({"step": step, "train_ce": loss.item(), "grad_norm": norm.item()}) + "\n")
            if step % args.val_every == 0 or step == args.steps:
                with torch.no_grad():
                    val = sum(example_loss(backend, x, args.decode_weight).item() for x in val_rows) / len(val_rows)
                log.write(json.dumps({"step": step, "validation_ce": val}) + "\n")
                log.flush()
                print(json.dumps({"step": step, "validation_ce": val}), flush=True)
                if val < best:
                    best = val
                    torch.save({"config": backend.memory.config.to_json(), "state": backend.memory.trainable_state(),
                                "model": MODEL, "revision": REVISION, "tiny": args.tiny, "step": step,
                                "validation_ce": val, "metadata": meta}, args.output / "best.pt")
    write_json(args.output / "checkpoint.json", {"sha256": sha(args.output / "best.pt"), "best_validation_ce": best})


def op_signature(ops):
    return sorted((o["entity"], o["relation"], o["op"], o.get("span", ""), tuple(o.get("from", []))) for o in ops)


def call_totals(calls):
    result = {}
    for call in calls:
        target = result.setdefault(call["stage"], {"input_tokens": 0, "output_tokens": 0, "seconds": 0.})
        for field in target:
            target[field] += call[field]
    return result


def evidence_covered(question, available):
    paths = question.get("support_sets", [[question["sources"]]] if question["sources"] else [])
    if not paths:
        return None
    available = set(available)
    return all(any(set(path).issubset(available) for path in alternatives) for alternatives in paths)


def streaming_world(backend, world, variant, args, event_log):
    from neural import EXTRACT, ROUTE
    if variant in ("combined", "oracle"):
        sem_budget = int(args.budget_bytes * args.semantic_fraction)
        episode_budget = args.budget_bytes - sem_budget
    elif variant in ("semantic", "symbolic", "shuffled"):
        sem_budget, episode_budget = args.budget_bytes, 0
    elif variant in ("rag", "rag_iterative"):
        sem_budget, episode_budget = 0, args.budget_bytes
    else:
        sem_budget, episode_budget = 0, 0
    facts, episodes = Facts(sem_budget), Episodes(episode_budget, backend.tokenizer)
    by_prefix = {}
    for q in world["queries"]:
        by_prefix.setdefault(q["prefix"], []).append(q)
    diagnostics = Counter()
    previous_answers = {}
    backend.calls.clear()  # diagnostics only; never used by extraction/retrieval
    world_call_start = len(backend.calls)
    write_seconds = 0.
    for step, episode in enumerate(world["episodes"], 1):
        start = time.perf_counter()
        if sem_budget:
            error, raw = None, None
            if variant == "oracle":
                ops = episode["writes"]
            else:
                parsed, raw, error = backend.json_call(EXTRACT, {
                    "entities": facts.entities(), "recent_observations": episodes.recent(args.parser_context_tokens),
                    "known_relations": sorted({row.relation for row in facts.rows.values()}),
                    "current_observation": episode["text"]}, "extract")
                try:
                    ops = validate_ops(parsed, episode["text"])
                except (ValueError, TypeError) as exc:
                    ops, error = [], error or str(exc)
            diagnostics["observations"] += 1
            diagnostics["parse_errors"] += bool(error)
            annotated = world.get("has_annotations", True)
            if annotated:
                diagnostics["operations_exact"] += op_signature(ops) == op_signature(episode["writes"])
            predicted_signatures = set(op_signature(ops))
            gold_signatures = set(op_signature(episode["writes"]))
            if annotated:
                diagnostics["missed_gold_operations"] += len(gold_signatures - predicted_signatures)
            gold_keys = {(o["entity"], o["relation"]) for o in episode["writes"]}
            for op in ops:
                address = op["entity"], op["relation"]
                existing = address in facts.rows
                diagnostics["new_row_attempts"] += not existing
                if annotated:
                    diagnostics["unexpected_allocations"] += not existing and address not in gold_keys
                diagnostics["non_gold_overwrite_decisions"] += (annotated and existing and op["op"] != "confirm"
                    and op_signature([op])[0] not in gold_signatures)
                encoder = (lambda x: x["span"]) if variant == "symbolic" else backend.encode
                diagnostics["failed_writes"] += not facts.update(op, step, encoder)
            event_log.write(json.dumps({"world": world["id"], "variant": variant, "step": step,
                                        "raw": raw, "error": error, "predicted_operations": ops,
                                        "gold_operations": episode["writes"] if annotated else None}, ensure_ascii=False) + "\n")
        if episode_budget:
            episodes.append(episode["id"], episode["text"])
        write_seconds += time.perf_counter() - start
        if facts.size + episodes.size > args.budget_bytes:
            raise AssertionError("persistent byte budget exceeded")
        for q in by_prefix.get(step, []):
            start = time.perf_counter()
            query_call_start = len(backend.calls)
            addresses, raw, error = [], None, None
            iterative = (variant == "rag_iterative" or (getattr(args, "search_mode", "direct") == "iterative"
                         and variant not in ("oracle", "rag", "null")))
            if sem_budget and not iterative:
                if variant == "oracle":
                    addresses = [tuple(x) for x in q["addresses"]]
                else:
                    parsed, raw, error = backend.json_call(ROUTE, {
                        "question": q["question"], "entities": facts.entities(),
                        "known_relations": sorted({row.relation for row in facts.rows.values()})}, "route")
                    try:
                        addresses = validate_route(parsed)
                    except (ValueError, TypeError) as exc:
                        error = error or str(exc)
            chosen = [facts.rows[k] for k in addresses if k in facts.rows]
            donors = {}
            if variant == "shuffled":
                keys = sorted(facts.rows)
                if len(keys) >= 2:
                    donors = {k: keys[(i + 1) % len(keys)] for i, k in enumerate(keys)}
                    chosen = [Fact(r.entity, r.relation, facts.rows[donors[r.key]].payload,
                                   r.step, r.sources, r.aliases, r.confirmations) for r in chosen]
                else:
                    chosen = []  # no valid derangement; report this query separately
            search_result = None
            remaining_tokens = args.read_tokens
            texts = []
            if iterative:
                from search import iterative_search
                search_facts = facts
                if variant == "shuffled":
                    search_facts = Facts(facts.budget)
                    search_facts.rows = {k: Fact(r.entity, r.relation, facts.rows[donors[k]].payload,
                                                r.step, r.sources, r.aliases, r.confirmations)
                                        for k, r in facts.rows.items()} if donors else {}
                mode = "text" if variant == "rag_iterative" else "hybrid" if variant == "combined" else "semantic"
                search_result = iterative_search(backend, q["question"], search_facts, episodes,
                    args.read_tokens, args.top_k, args.search_steps, args.read_batch_size, mode)
                addresses = search_result["attempted_addresses"]
                chosen, texts = search_result["facts"], search_result["episodes"]
                remaining_tokens = search_result["remaining_tokens"]
                error = search_result["status"] if search_result["status"] == "plan_error" else None
            if variant != "rag_iterative":
                already = {episode_id for episode_id, _ in texts}
                texts += [(r.id, episodes.text(r)) for r in episodes.search(q["question"], args.top_k)
                          if r.id not in already]
            prompt, soft, read = backend.build(q["question"], chosen,
                texts, remaining_tokens)
            if search_result:
                read["answer_read_tokens"] = read["read_tokens"]
                read["search_read_tokens"] = search_result["spent_tokens"]
                read["read_tokens"] += search_result["spent_tokens"]
                read["sources"] = sorted(set(read["sources"]) | set(search_result["sources"]))
                read["keys"] = sorted({tuple(k) for k in read["keys"]} | set(search_result["read_keys"]))
                if search_result["truncated"] or search_result["status"] not in ("answer",):
                    prompt += ("\nSearch was not certified complete. Do not invent missing members or facts. "
                               "Use Unknown when the requested exhaustive answer or exact count is unsupported.")
            if read["read_tokens"] > args.read_tokens:
                raise AssertionError("total search + final read exceeded budget")
            prediction = backend.generate(prompt, "answer", soft, args.max_new_tokens)
            gold_addresses = {tuple(x) for x in q.get("addresses", [])}
            correct = correct_answer(prediction, q)
            past = previous_answers.setdefault(tuple(sorted(gold_addresses)), set())
            stale = (normalize(prediction) != normalize(q["answer"]) and normalize(prediction) in past
                     if q.get("address_labels", True) else None)
            past.add(normalize(q["answer"]))
            yield {"world": world["id"], "family": world["family"], "variant": variant,
                   "question": q, "prediction": prediction, "correct": correct, "stale": stale,
                   "read": read, "addresses": addresses, "route_raw": raw, "route_error": error,
                   "address_exact": set(addresses) == gold_addresses if sem_budget and q.get("address_labels", True) else None,
                   "search": {k: v for k, v in search_result.items() if k not in ("facts", "episodes")}
                             if search_result else None,
                   "evidence_complete": evidence_covered(q, read["sources"]),
                   "gold_source_delay": step - max(q["sources"]) if q["sources"] else None,
                   "gold_sources_in_buffer": evidence_covered(q, [r.id for r in episodes.rows]),
                   "shuffle_valid": len(facts.rows) >= 2 if variant == "shuffled" else None,
                   "shuffle_donors": [[list(k), list(v)] for k, v in donors.items()],
                   "bytes": {"semantic": facts.size, "episodic": episodes.size},
                   "rows": len(facts.rows), "episodes": len(episodes.rows),
                   "evictions": {"semantic": facts.evictions, "episodic": episodes.evictions},
                   "diagnostics": dict(diagnostics), "write_seconds_cumulative": write_seconds,
                   "query_seconds": time.perf_counter() - start,
                   "query_calls": backend.calls[query_call_start:],
                   "world_calls_cumulative": call_totals(backend.calls[world_call_start:])}


def summarize(rows):
    def mean(xs):
        return sum(xs) / len(xs) if xs else None
    out = {}
    for variant in sorted({r["variant"] for r in rows}):
        rs = [r for r in rows if r["variant"] == variant]
        groups = {}
        for r in rs:
            q = r["question"]
            if q["group"] and q["group"].endswith(("-updated", "-delayed")):
                groups.setdefault(q["group"], []).append(r["correct"])
        out[variant] = {"questions": len(rs), "em": mean([r["correct"] for r in rs]),
                        "joint_updated_untouched": mean([all(g) for g in groups.values() if len(g) == 2]),
                        "joint_groups": sum(len(g) == 2 for g in groups.values()),
                        "by_kind": {k: mean([r["correct"] for r in rs if r["question"]["kind"] == k])
                                    for k in sorted({r["question"]["kind"] for r in rs})},
                        "by_group_size": {str(n): mean([r["correct"] for r in rs if r["question"].get("group_size", 0) == n])
                                          for n in sorted({r["question"].get("group_size", 0) for r in rs})},
                        "address_exact": mean([r["address_exact"] for r in rs if r["address_exact"] is not None]),
                        "evidence_complete": mean([r["evidence_complete"] for r in rs if r["evidence_complete"] is not None]),
                        "stale_rate": mean([r["stale"] for r in rs if r["stale"] is not None]),
                        "max_bytes": max(sum(r["bytes"].values()) for r in rs),
                        "max_read_tokens": max(r["read"]["read_tokens"] for r in rs),
                        "mean_query_seconds": mean([r["query_seconds"] for r in rs])}
        final = {r["world"]: r for r in rs}.values()
        totals = Counter()
        calls = {}
        for r in final:
            totals.update(r["diagnostics"])
            for stage, counts in r["world_calls_cumulative"].items():
                target = calls.setdefault(stage, Counter())
                target.update(counts)
        out[variant]["extraction"] = dict(totals)
        out[variant]["model_calls"] = calls
        out[variant]["em_source_outside_buffer"] = mean([r["correct"] for r in rs
            if r["gold_sources_in_buffer"] is False])
        out[variant]["questions_source_outside_buffer"] = sum(r["gold_sources_in_buffer"] is False for r in rs)
    return out


def evaluate(args):
    import torch
    if not 0 <= args.semantic_fraction <= 1 or min(args.budget_bytes, args.read_tokens) < 0:
        raise ValueError("invalid budgets")
    args.output.mkdir(parents=True, exist_ok=False)
    backend = new_backend(args, args.checkpoint)
    backend.memory.requires_grad_(False)
    backend.json_max_tokens = args.parser_max_new_tokens
    worlds = read_worlds(args.data / f"{args.split}.jsonl")
    if args.max_worlds:
        worlds = worlds[:args.max_worlds]
    meta = provenance(args)
    meta["checkpoint_sha256"] = sha(args.checkpoint)
    meta["record_shape"] = backend.shape
    meta["data_sha256"] = sha(args.data / f"{args.split}.jsonl")
    write_json(args.output / "run.json", meta)
    rows = []
    with (args.output / "predictions.jsonl").open("w") as log, (args.output / "writes.jsonl").open("w") as events:
        with torch.no_grad():
            for variant in args.variants.split(","):
                if variant not in ("combined", "semantic", "symbolic", "rag", "rag_iterative", "oracle", "null", "shuffled"):
                    raise ValueError(f"unknown variant {variant}")
                if variant == "oracle" and any(not w.get("has_annotations", True) for w in worlds):
                    raise ValueError("oracle requires real write/address annotations; raw corpora have none")
                for world in worlds:
                    for row in streaming_world(backend, world, variant, args, events):
                        rows.append(row)
                        log.write(json.dumps(row, ensure_ascii=False) + "\n")
                        log.flush()
                    print(json.dumps({"variant": variant, "world": world["id"]}), flush=True)
    write_json(args.output / "summary.json", summarize(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("train", "evaluate"))
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--tiny", action="store_true", help="random tiny model: software checks ONLY")
    p.add_argument("--allow-download", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--memory-tokens", type=int, default=1)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--decode-weight", type=float, default=1.)
    p.add_argument("--val-every", type=int, default=100)
    p.add_argument("--val-questions", type=int, default=32)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--split", choices=("validation", "test"), default="validation")
    p.add_argument("--max-worlds", type=int, default=0)
    p.add_argument("--variants", default="combined,semantic,symbolic,rag,rag_iterative,oracle,null,shuffled")
    p.add_argument("--search-mode", choices=("iterative", "direct"), default="iterative")
    p.add_argument("--search-steps", type=int, default=6)
    p.add_argument("--read-batch-size", type=int, default=4)
    p.add_argument("--budget-bytes", type=int, default=65536)
    p.add_argument("--semantic-fraction", type=float, default=.75)
    p.add_argument("--read-tokens", type=int, default=256)
    p.add_argument("--parser-context-tokens", type=int, default=256)
    p.add_argument("--parser-max-new-tokens", type=int, default=512)
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=256)
    args = p.parse_args()
    if args.command == "evaluate" and not args.checkpoint:
        p.error("evaluate requires --checkpoint (trusted local file)")
    if min(args.memory_tokens, args.rank, args.parser_max_new_tokens, args.max_new_tokens,
           args.search_steps, args.read_batch_size) < 1:
        p.error("memory tokens, rank and generation limits must be positive")
    if min(args.parser_context_tokens, args.top_k, args.max_worlds) < 0:
        p.error("context, top-k and world limits must be nonnegative")
    (train if args.command == "train" else evaluate)(args)


if __name__ == "__main__":
    main()
