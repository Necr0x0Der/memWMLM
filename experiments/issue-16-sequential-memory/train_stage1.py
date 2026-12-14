#!/usr/bin/env python3
"""Issue #16 stage 1: train the per-session memory sidecar, or the full-context LoRA control.

--mode sidecar       frozen Qwen3-1.7B; SessionWriter (R cells per session) + MemoryReader in the top
                     layers + application LoRA; loss on answer tokens with all sessions written.
--mode lora-context  no memory; the same LoRA on the same layers, the history in context (official
                     template); same data, epochs, batch and optimiser.

Checkpoints (trainable parameters + config) under --out; selection on the synthetic validation
automatic metric, never on LongMemEval.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import time
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import (CONTEXT_TEMPLATE, MEMORY_TEMPLATE, ROOT, QwenChatPromptFormatter, answer_batch, auto_correct_stage1 as auto_correct,
                           build_model, group_histories, load_jsonl, render_history, repeat_rows, stack_memories,
                           write_history)
from memwmlm.training.reset_pair import causal_answer_loss  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["sidecar", "lora-context"], default="sidecar")
    p.add_argument("--train", type=Path, default=ROOT / "runs/issue-16/synth/train.jsonl")
    p.add_argument("--val", type=Path, default=ROOT / "runs/issue-16/synth/val.jsonl")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=4, help="histories per step")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--cells", type=int, default=8)
    p.add_argument("--memory-width", type=int, default=1024)
    p.add_argument("--injection-layers", type=int, default=4)
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--max-session-tokens", type=int, default=2048)
    p.add_argument("--max-sessions", type=int, default=6)
    p.add_argument("--max-context-tokens", type=int, default=8192, help="lora-context: skip longer histories")
    p.add_argument("--val-questions", type=int, default=300)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--max-steps", type=int, default=0, help="stop early (smoke tests)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dtype", default="bfloat16")
    return p.parse_args()


def git_revision() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def context_prompt(formatter, r: dict) -> str:
    return formatter(CONTEXT_TEMPLATE.format(render_history(r["haystack_dates"], r["haystack_sessions"]),
                                             r["question_date"], r["question"]))


def memory_prompt(formatter, r: dict) -> str:
    return formatter(MEMORY_TEMPLATE.format(r["question_date"], r["question"]))


@torch.inference_mode()
def evaluate(model, tokenizer, formatter, histories: list[list[dict]], args, max_new_tokens: int = 24) -> dict:
    model.eval()
    tokenizer.padding_side = "left"
    correct, total, by_type = 0, 0, {}
    for group in histories:
        if args.mode == "sidecar":
            memory = write_history(model, tokenizer, formatter, group[0]["haystack_dates"], group[0]["haystack_sessions"],
                                   args.max_session_tokens, args.max_sessions)
            prompts = [memory_prompt(formatter, r) for r in group]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            mem = repeat_rows(memory, [len(group)])
            with model.read_memory(mem), model.lora_mode("application"):
                out = model.qwen.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id)
        else:
            prompts = [context_prompt(formatter, r) for r in group]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with model.lora_mode("application"):
                out = model.qwen.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id)
        preds = tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, pred in zip(group, preds, strict=True):
            ok = auto_correct(pred, r["answer"], r["question_type"])
            correct += ok
            total += 1
            t = by_type.setdefault(r["question_type"], [0, 0])
            t[0] += ok
            t[1] += 1
    model.train()
    return {"accuracy": correct / max(1, total), "n": total,
            "by_type": {k: round(v[0] / v[1], 3) for k, v in sorted(by_type.items())}}


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    qwen = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=getattr(torch, args.dtype),
                                                local_files_only=True).to("cuda")
    formatter = QwenChatPromptFormatter(tokenizer)
    model = build_model(qwen, args.cells, args.memory_width, args.injection_layers, args.lora_rank)
    if args.mode == "lora-context":  # memory modules exist but are unused; train LoRA only
        for name, p in model.named_parameters():
            if ".lora_" not in name:
                p.requires_grad_(False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)

    train_groups = group_histories(load_jsonl(args.train))
    val_groups = group_histories(load_jsonl(args.val))
    val_subset, n = [], 0
    for g in val_groups:
        if n >= args.val_questions:
            break
        val_subset.append(g)
        n += len(g)
    if args.mode == "lora-context":  # drop histories whose context prompt is too long
        keep = []
        for g in train_groups:
            if len(tokenizer(context_prompt(formatter, g[0]), add_special_tokens=False).input_ids) <= args.max_context_tokens:
                keep.append(g)
        train_groups = keep

    steps_per_epoch = len(train_groups) // args.batch
    total_steps = steps_per_epoch * args.epochs if not args.max_steps else min(args.max_steps, steps_per_epoch * args.epochs)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / 100) * max(0.05, 1 - s / max(1, total_steps)))
    meta = {
        "issue": 16, "stage": 1, "mode": args.mode, "model": args.model, "revision": args.revision, "dtype": args.dtype,
        "cells": args.cells, "memory_width": args.memory_width, "injection_layers": args.injection_layers,
        "lora_rank": args.lora_rank, "bytes_per_session_bf16": args.cells * 2 * args.memory_width * 2,
        "epochs": args.epochs, "batch_histories": args.batch, "lr": args.lr, "weight_decay": args.weight_decay,
        "max_session_tokens": args.max_session_tokens, "max_sessions": args.max_sessions,
        "train": rel(args.train), "train_sha256": sha256(args.train), "train_histories": len(train_groups),
        "val": rel(args.val), "val_sha256": sha256(args.val), "val_questions": sum(len(g) for g in val_subset),
        "trainable_parameters": n_trainable, "lora": model.lora_summary(), "seed": args.seed, "total_steps": total_steps,
        "repository_commit": git_revision(), "started": datetime.now().isoformat(timespec="seconds"),
    }
    (args.out / "config.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(f"{args.mode}: {len(train_groups)} histories, {total_steps} steps, {n_trainable:,} trainable params", flush=True)

    log = (args.out / "log.jsonl").open("a", encoding="utf-8")
    best, step, t0 = -1.0, 0, time.perf_counter()
    model.train()
    for epoch in range(args.epochs):
        order = list(range(len(train_groups)))
        rng.shuffle(order)
        for b in range(steps_per_epoch):
            if args.max_steps and step >= args.max_steps:
                break
            groups = [train_groups[i] for i in order[b * args.batch : (b + 1) * args.batch]]
            if args.mode == "sidecar":
                memories = [write_history(model, tokenizer, formatter, g[0]["haystack_dates"], g[0]["haystack_sessions"],
                                          args.max_session_tokens, args.max_sessions) for g in groups]
                memory = repeat_rows(stack_memories(memories), [len(g) for g in groups])
                prompts = [memory_prompt(formatter, r) for g in groups for r in g]
                answers = [r["answer"] for g in groups for r in g]
                ids, mask, labels, keep = answer_batch(tokenizer, prompts, answers, model.device)
                logits = model(input_ids=ids, attention_mask=mask, memory=memory, use_cache=False, return_dict=True,
                               logits_to_keep=keep).logits
            else:
                prompts = [context_prompt(formatter, r) for g in groups for r in g]
                answers = [r["answer"] for g in groups for r in g]
                ids, mask, labels, keep = answer_batch(tokenizer, prompts, answers, model.device)
                with model.lora_mode("application"):
                    logits = model.qwen(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True,
                                        logits_to_keep=keep).logits
            loss = causal_answer_loss(logits.float(), labels[:, -keep:])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            step += 1
            if step % 20 == 0:
                rec = {"step": step, "epoch": epoch, "loss": round(loss.item(), 4), "lr": scheduler.get_last_lr()[0],
                       "elapsed_s": round(time.perf_counter() - t0)}
                log.write(json.dumps(rec) + "\n"); log.flush()
                print(rec, flush=True)
            if step % args.eval_every == 0 or step == total_steps:
                result = evaluate(model, tokenizer, formatter, val_subset, args)
                rec = {"step": step, "val": result}
                log.write(json.dumps(rec) + "\n"); log.flush()
                print(rec, flush=True)
                torch.save(model.trainable_state_dict(), args.out / "last.pt")
                if result["accuracy"] > best:
                    best = result["accuracy"]
                    torch.save(model.trainable_state_dict(), args.out / "best.pt")
                    (args.out / "best.json").write_text(json.dumps({"step": step, **result}, indent=2) + "\n")
    meta["finished"] = datetime.now().isoformat(timespec="seconds")
    meta["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    meta["best_val_accuracy"] = best
    (args.out / "config.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
