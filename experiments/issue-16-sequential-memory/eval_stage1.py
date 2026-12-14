#!/usr/bin/env python3
"""Issue #16 stage 1: run the memory conditions on LongMemEval oracle (500 questions).

Conditions (README "Stage 1"): sequential, one-shot, last-session, null, shuffled, counterfactual
(sidecar checkpoint) and lora-context (LoRA control checkpoint). Each writes
``runs/issue-16/stage1-eval/gen-<condition>.jsonl`` in the stage-0 record format (so ``judge.py`` and
``analyze.py`` apply) plus the automatic metric per record, and ``summary.json`` with accuracies and bytes.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import (CONTEXT_TEMPLATE, MEMORY_TEMPLATE, ROOT, QwenChatPromptFormatter, auto_correct_stage1 as auto_correct, build_model,
                           render_history, write_history)
from session_memory import null_memory  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_generation import DATA, DATA_SHA256, ordered_sessions, sha256  # noqa: E402

CONDITIONS = ["sequential", "one-shot", "last-session", "null", "shuffled", "counterfactual", "lora-context"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True, help="training output dir (config.json + best.pt)")
    p.add_argument("--conditions", nargs="+", default=None, help="default: all memory conditions for a sidecar "
                   "checkpoint, lora-context for a LoRA checkpoint")
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--out", type=Path, default=ROOT / "runs/issue-16/stage1-eval")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--seed", type=int, default=20261111)
    return p.parse_args()


def counterfactual_sessions(entry: dict, sessions: list[list[dict]], alternatives: list[str], rng: random.Random):
    """Replace the gold string wherever it occurs verbatim in the sessions; return (sessions, new_value) or None."""
    gold = str(entry["answer"])
    if not any(gold in t["content"] for s in sessions for t in s):
        return None
    m = re.fullmatch(r"(\D*?)(\d+)(\D*)", gold)
    if m:
        new = f"{m.group(1)}{int(m.group(2)) + rng.choice([2, 3, 5, 7])}{m.group(3)}"
    else:
        pool = [a for a in alternatives if a != gold and abs(len(a) - len(gold)) <= 8]
        if not pool:
            return None
        new = rng.choice(pool)
    edited = [[{**t, "content": t["content"].replace(gold, new)} for t in s] for s in sessions]
    return edited, new


def main() -> None:
    args = parse_args()
    config = json.loads((args.checkpoint / "config.json").read_text())
    mode = config["mode"]
    conditions = args.conditions or (["lora-context"] if mode == "lora-context" else CONDITIONS[:-1])
    args.out.mkdir(parents=True, exist_ok=True)
    assert sha256(args.data) == DATA_SHA256 or args.data != DATA
    entries = json.loads(args.data.read_text(encoding="utf-8"))
    if args.limit:
        entries = entries[: args.limit]

    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"], local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    qwen = AutoModelForCausalLM.from_pretrained(config["model"], revision=config["revision"],
                                                dtype=getattr(torch, config["dtype"]), local_files_only=True).to("cuda")
    formatter = QwenChatPromptFormatter(tokenizer)
    model = build_model(qwen, config["cells"], config["memory_width"], config["injection_layers"], config["lora_rank"])
    if mode == "lora-context":
        for name, p in model.named_parameters():
            if ".lora_" not in name:
                p.requires_grad_(False)
    model.load_trainable_state_dict(torch.load(args.checkpoint / "best.pt", map_location="cuda"))
    model.eval()
    bytes_per_session = config["cells"] * 2 * config["memory_width"] * 2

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

    # sequential memories once (null and shuffled reuse them)
    prepared = []
    for e in entries:
        sess = ordered_sessions(e)
        prepared.append({"entry": e, "dates": [s[0] for s in sess], "ids": [s[1] for s in sess], "sessions": [s[2] for s in sess]})
    rng = random.Random(args.seed)
    seq_memory = {}
    if any(c in conditions for c in ("sequential", "null", "shuffled")):
        with torch.inference_mode():
            for p in prepared:
                seq_memory[p["entry"]["question_id"]] = write_history(model, tokenizer, formatter, p["dates"], p["sessions"],
                                                                      config["max_session_tokens"], config["max_sessions"])
    # shuffled: a derangement among histories with the same session count
    donor = {}
    if "shuffled" in conditions:
        by_n: dict[int, list[str]] = {}
        for p in prepared:
            by_n.setdefault(len(p["sessions"]), []).append(p["entry"]["question_id"])
        for n, ids in by_n.items():
            ids = sorted(ids)
            if len(ids) < 2:
                continue
            perm = ids[:]
            while any(a == b for a, b in zip(ids, perm)):
                rng.shuffle(perm)
            donor.update(dict(zip(ids, perm)))
    ku_answers = [str(e["answer"]) for e in entries if e["question_type"] == "knowledge-update" and not e["question_id"].endswith("_abs")]

    summary_path = args.out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {"conditions": {}, "checkpoints": {}}
    summary.setdefault("checkpoints", {})[mode] = {"checkpoint": str(args.checkpoint), "bytes_per_session": bytes_per_session,
                                                   "max_new_tokens": args.max_new_tokens,
                                                   "started": datetime.now().isoformat(timespec="seconds")}
    for cond in conditions:
        out_path = args.out / f"gen-{cond}.jsonl"
        n_ok, n, by_type, bytes_read, follow, resist, n_cf = 0, 0, {}, [], 0, 0, 0
        with out_path.open("w", encoding="utf-8") as f, torch.inference_mode():
            for p in prepared:
                e = p["entry"]
                qid = e["question_id"]
                t0 = time.perf_counter()
                extra = {}
                if cond == "lora-context":
                    prompt = formatter(CONTEXT_TEMPLATE.format(render_history(p["dates"], p["sessions"]), e["question_date"], e["question"]))
                    memory = None
                else:
                    prompt = formatter(MEMORY_TEMPLATE.format(e["question_date"], e["question"]))
                    if cond == "sequential":
                        memory = seq_memory[qid]
                    elif cond == "one-shot":
                        memory = write_history(model, tokenizer, formatter, p["dates"], p["sessions"],
                                               config["max_session_tokens"], config["max_sessions"], one_shot=True)
                    elif cond == "last-session":
                        memory = write_history(model, tokenizer, formatter, p["dates"][-1:], p["sessions"][-1:],
                                               config["max_session_tokens"], config["max_sessions"])
                    elif cond == "null":
                        memory = null_memory(seq_memory[qid])
                    elif cond == "shuffled":
                        if qid not in donor:
                            continue
                        memory = seq_memory[donor[qid]]
                        extra["donor"] = donor[qid]
                    elif cond == "counterfactual":
                        if e["question_type"] != "knowledge-update" or qid.endswith("_abs"):
                            continue
                        cf = counterfactual_sessions(e, p["sessions"], ku_answers, rng)
                        if cf is None:
                            continue
                        edited, new_value = cf
                        memory = write_history(model, tokenizer, formatter, p["dates"], edited,
                                               config["max_session_tokens"], config["max_sessions"])
                        extra["counterfactual_answer"] = new_value
                    else:
                        raise ValueError(cond)
                hyp, n_prompt, n_out, finished = generate(prompt, memory)
                ok = auto_correct(hyp, str(e["answer"]), e["question_type"] if not qid.endswith("_abs") else "abstention")
                rec = {"question_id": qid, "question_type": e["question_type"], "question": e["question"],
                       "question_date": e["question_date"], "answer": e["answer"], "hypothesis": hyp,
                       "n_sessions": len(p["sessions"]), "session_order": p["ids"], "prompt_tokens": n_prompt,
                       "output_tokens": n_out, "finished": finished, "seconds": round(time.perf_counter() - t0, 2),
                       "auto_correct": ok, "condition": cond, **extra}
                if memory is not None:
                    rec["memory_cells"] = int(memory.keys.shape[1])
                    rec["memory_bytes"] = int(memory.keys.shape[1]) * 2 * config["memory_width"] * 2
                    bytes_read.append(rec["memory_bytes"])
                if cond == "counterfactual":
                    n_cf += 1
                    follow += auto_correct(hyp, new_value, e["question_type"])
                    resist += ok
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_ok += ok
                n += 1
                t = by_type.setdefault(e["question_type"], [0, 0])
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
