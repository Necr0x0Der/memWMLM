#!/usr/bin/env python3
"""Issue #16 stage 2: run the conditions on the test partition of the custom split (README "Stage 2").

Conditions: sequential, one-shot, last-session, null, shuffled, counterfactual (a qa checkpoint) and
lora-context (the control checkpoint). Each writes ``runs/issue-16/stage2-eval/gen-<condition>.jsonl``
in the stage-0 record format (``judge.py`` applies) with the automatic metric per record, and updates
``summary.json``. Test questions are generated here once; nothing is selected on them.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import CONTEXT_TEMPLATE, MEMORY_TEMPLATE, ROOT, QwenChatPromptFormatter, build_model, render_history, write_history
from common import auto_correct, load_partition
from session_memory import null_memory  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_stage1 import counterfactual_sessions  # noqa: E402
from train_stage2 import set_source_layer  # noqa: E402

CONDITIONS = ["sequential", "one-shot", "last-session", "null", "shuffled", "counterfactual", "lora-context"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True, help="training output dir (config.json + best.pt)")
    p.add_argument("--conditions", nargs="+", default=None)
    p.add_argument("--weights", default="best.pt", help="checkpoint file in --checkpoint (stage 6: last.pt, no selection)")
    p.add_argument("--partition", default="test", help="validation is allowed for dry runs; test is the report")
    p.add_argument("--out", type=Path, default=ROOT / "runs/issue-16/stage2-eval")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--seed", type=int, default=20261111)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads((args.checkpoint / "config.json").read_text())
    mode = config["mode"]
    assert mode in {"qa", "lora-context", "qa-context"}, mode
    defaults = {"lora-context": ["lora-context"], "qa": CONDITIONS[:-1], "qa-context": ["sequential", "null", "shuffled"]}
    conditions = args.conditions or defaults[mode]
    out_dir = args.out if args.partition == "test" else args.out / args.partition
    out_dir.mkdir(parents=True, exist_ok=True)
    records = load_partition(args.partition)
    if args.limit:
        records = records[: args.limit]

    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"], local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    qwen = AutoModelForCausalLM.from_pretrained(config["model"], revision=config["revision"],
                                                dtype=getattr(torch, config["dtype"]), local_files_only=True).to("cuda")
    formatter = QwenChatPromptFormatter(tokenizer)
    model = build_model(qwen, config["cells"], config["memory_width"], config["injection_layers"], config["lora_rank"],
                        writer=config.get("writer", "pool"), tokenizer=tokenizer, reader_layers=config.get("reader_layers"))
    set_source_layer(model, config.get("source_layer", -1))
    if mode == "lora-context":
        for name, p in model.named_parameters():
            if ".lora_" not in name:
                p.requires_grad_(False)
    if config.get("freeze_lora"):
        for name, p in model.named_parameters():
            if ".lora_" in name:
                p.requires_grad_(False)
    model.load_trainable_state_dict(torch.load(args.checkpoint / args.weights, map_location="cuda"))
    model.eval()
    cap, max_sessions = config["max_session_tokens"], config["max_sessions"]
    # turn writer (stage 7): cells vary per session, so the per-question "memory_bytes" field is the size measure
    bytes_per_session = None if config.get("writer") == "turn" else config["cells"] * 2 * config["memory_width"] * 2

    def generate(prompt: str, memory=None) -> tuple[str, int, int, bool]:
        enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            if memory is not None:
                with model.read_memory(memory), model.lora_mode("application"):
                    out = model.qwen.generate(**enc, do_sample=False, max_new_tokens=args.max_new_tokens, pad_token_id=tokenizer.pad_token_id)
            else:
                with model.lora_mode("application"):
                    out = model.qwen.generate(**enc, do_sample=False, max_new_tokens=args.max_new_tokens, pad_token_id=tokenizer.pad_token_id)
        new = out[0, enc["input_ids"].shape[1]:]
        finished = new.shape[0] < args.max_new_tokens or int(new[-1]) in {tokenizer.eos_token_id, tokenizer.pad_token_id}
        return tokenizer.decode(new, skip_special_tokens=True).strip(), enc["input_ids"].shape[1], int(new.shape[0]), finished

    rng = random.Random(args.seed)
    seq_memory = {}
    if any(c in conditions for c in ("sequential", "null", "shuffled")):
        with torch.inference_mode():
            for r in records:
                seq_memory[r["question_id"]] = write_history(model, tokenizer, formatter, r["haystack_dates"], r["haystack_sessions"], cap, max_sessions)
    donor = {}
    if "shuffled" in conditions:
        by_n: dict[int, list[str]] = {}
        for r in records:
            by_n.setdefault(len(r["haystack_sessions"]), []).append(r["question_id"])
        for n, ids in by_n.items():
            ids = sorted(ids)
            if len(ids) < 2:
                continue
            perm = ids[:]
            while any(a == b for a, b in zip(ids, perm)):
                rng.shuffle(perm)
            donor.update(dict(zip(ids, perm)))
    ku_answers = [r["answer"] for r in records if r["base_type"] == "knowledge-update" and r["question_type"] != "abstention"]

    summary_path = out_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {"conditions": {}, "checkpoints": {}}
    summary["checkpoints"][mode] = {"checkpoint": str(args.checkpoint), "weights": args.weights, "bytes_per_session": bytes_per_session,
                                    "max_new_tokens": args.max_new_tokens, "partition": args.partition,
                                    "started": datetime.now().isoformat(timespec="seconds")}
    for cond in conditions:
        out_path = out_dir / f"gen-{cond}.jsonl"
        n_ok, n, by_type, bytes_read, follow, resist, n_cf = 0, 0, {}, [], 0, 0, 0
        with out_path.open("w", encoding="utf-8") as f, torch.inference_mode():
            for r in records:
                qid = r["question_id"]
                dates, sessions = r["haystack_dates"], r["haystack_sessions"]
                t0 = time.perf_counter()
                extra = {}
                if cond == "lora-context":
                    prompt = formatter(CONTEXT_TEMPLATE.format(render_history(dates, sessions), r["question_date"], r["question"]))
                    memory = None
                else:
                    if mode == "qa-context":  # README stage 5: the history stays in the prompt, memory read on top
                        prompt = formatter(CONTEXT_TEMPLATE.format(render_history(dates, sessions), r["question_date"], r["question"]))
                    else:
                        prompt = formatter(MEMORY_TEMPLATE.format(r["question_date"], r["question"]))
                    if cond == "sequential":
                        memory = seq_memory[qid]
                    elif cond == "one-shot":
                        memory = write_history(model, tokenizer, formatter, dates, sessions, cap, max_sessions, one_shot=True)
                    elif cond == "last-session":
                        memory = write_history(model, tokenizer, formatter, dates[-1:], sessions[-1:], cap, max_sessions)
                    elif cond == "null":
                        memory = null_memory(seq_memory[qid])
                    elif cond == "shuffled":
                        if qid not in donor:
                            continue
                        memory = seq_memory[donor[qid]]
                        extra["donor"] = donor[qid]
                    elif cond == "counterfactual":
                        if r["base_type"] != "knowledge-update" or r["question_type"] == "abstention":
                            continue
                        cf = counterfactual_sessions(r, sessions, ku_answers, rng)
                        if cf is None:
                            continue
                        edited, new_value = cf
                        memory = write_history(model, tokenizer, formatter, dates, edited, cap, max_sessions)
                        extra["counterfactual_answer"] = new_value
                    else:
                        raise ValueError(cond)
                hyp, n_prompt, n_out, finished = generate(prompt, memory)
                ok = auto_correct(hyp, r["answer"], r["question_type"])
                rec = {"question_id": qid, "question_type": r["base_type"], "question": r["question"],
                       "question_date": r["question_date"], "answer": r["answer"], "hypothesis": hyp,
                       "n_sessions": len(sessions), "session_order": r["haystack_session_ids"], "prompt_tokens": n_prompt,
                       "output_tokens": n_out, "finished": finished, "seconds": round(time.perf_counter() - t0, 2),
                       "auto_correct": ok, "condition": cond, "partition": args.partition, **extra}
                if memory is not None:
                    rec["memory_cells"] = int(memory.keys.shape[1])
                    rec["memory_bytes"] = int(memory.keys.shape[1]) * 2 * config["memory_width"] * 2
                    bytes_read.append(rec["memory_bytes"])
                if cond == "counterfactual":
                    n_cf += 1
                    follow += auto_correct(hyp, new_value, r["base_type"])
                    resist += ok
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_ok += ok
                n += 1
                t = by_type.setdefault(r["question_type"], [0, 0])
                t[0] += ok
                t[1] += 1
        s = {"n": n, "auto_accuracy": round(n_ok / max(1, n), 4),
             "by_type": {k: round(v[0] / v[1], 4) for k, v in sorted(by_type.items())}}
        if bytes_read:
            s["mean_bytes_read"] = round(sum(bytes_read) / len(bytes_read))
        if cond == "counterfactual":
            s.update({"follow_rate": round(follow / max(1, n_cf), 4), "original_rate": round(resist / max(1, n_cf), 4)})
        summary["conditions"][cond] = s
        print(cond, s, flush=True)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    summary["checkpoints"][mode]["finished"] = datetime.now().isoformat(timespec="seconds")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
