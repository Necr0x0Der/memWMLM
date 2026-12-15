#!/usr/bin/env python3
"""Issue #16 stage 2: training on the custom LongMemEval split (README "Stage 2").

--mode lora-context  the control: LoRA r8 on q/o of the top 4 layers, history in the official prompt,
                     answer loss on the 300 train questions; checkpoint on the validation automatic metric.
--mode copy          step A: SessionWriter + reader + LoRA trained to reproduce each train session from its
                     own record (user-turn tokens weighted); after every epoch the gate metrics on the
                     validation sessions (own / null / shuffled record); checkpoint on own-record user loss.
--mode qa            step B: initialised from a copy checkpoint (--init; omitted = from scratch); answer loss with the history
                     written sequentially plus the copy loss on one random train session per step;
                     checkpoint on the validation automatic metric.

No optimizer step ever sees a validation or test history. Outputs under --out: config.json, log.jsonl,
best.pt / last.pt (trainable parameters only), best.json.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import time
import types
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import (CONTEXT_TEMPLATE, MEMORY_TEMPLATE, ROOT, QwenChatPromptFormatter, answer_batch, build_model,
                           render_history, repeat_rows, stack_memories, write_history)
from common import (SPLIT, auto_correct, copy_loss, copy_target, last_hidden, load_partition, rel, session_source,
                           unique_sessions)
from session_memory import null_memory, write_session  # noqa: E402
from run_generation import sha256  # noqa: E402
from memwmlm.training.reset_pair import causal_answer_loss  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["lora-context", "copy", "qa", "qa-context"], required=True,
                   help="qa-context: the qa recipe (memory + readers) with the history also in the prompt (README stage 5)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--init", type=Path, default=None, help="qa: directory of the copy checkpoint to start from")
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    p.add_argument("--epochs", type=int, default=None, help="default: copy 10, qa 20, lora-context 20")
    p.add_argument("--batch", type=int, default=4, help="qa / lora-context: histories per step")
    p.add_argument("--accumulate", type=int, default=4, help="copy: sessions per optimizer step")
    p.add_argument("--lr", type=float, default=None, help="default: copy 1e-4, qa 5e-5, lora-context 1e-4")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--cells", type=int, default=8)
    p.add_argument("--writer", choices=["pool", "chunk", "turn"], default="pool",
                   help="pool: SessionWriter (stages 1-6); chunk / turn: stage 7 writers (README 'Stage 7')")
    p.add_argument("--memory-width", type=int, default=1024)
    p.add_argument("--injection-layers", type=int, default=4)
    p.add_argument("--reader-layers", type=int, nargs="+", default=None,
                   help="0-based layers for the readers and application LoRA (stage 8); default: the last --injection-layers")
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--source-layer", type=int, default=-1, help="hidden_states index the writer pools (-1 = last layer)")
    p.add_argument("--max-session-tokens", type=int, default=6144)
    p.add_argument("--max-sessions", type=int, default=6)
    p.add_argument("--max-context-tokens", type=int, default=8192, help="lora-context: skip longer train histories")
    p.add_argument("--user-weight", type=float, default=4.0, help="copy loss weight of user-turn tokens")
    p.add_argument("--aux-weight", type=float, default=1.0, help="qa: weight of the copy loss term")
    p.add_argument("--eval-every", type=int, default=150, help="qa / lora-context: steps between validations")
    p.add_argument("--train-loss-every", type=int, default=1,
                   help="every N epochs, without updates: qa / lora-context log the mean answer loss over all train "
                        "questions (and validation questions, gold-string targets); copy logs the mean copy loss and "
                        "user-turn loss / accuracy over all train sessions with their own records; 0 disables")
    p.add_argument("--train-probe", type=int, default=40, help="copy: train sessions scored like validation")
    p.add_argument("--max-steps", type=int, default=0, help="stop early (smoke tests)")
    p.add_argument("--val-limit", type=int, default=0, help="smoke tests: validation questions/sessions used")
    p.add_argument("--targets", type=Path, default=None,
                   help="qa / lora-context: JSON from make_data.py targets; answers in the model's own format, no leading "
                        "space, train questions without a target are dropped (data check D fix). Default: gold strings.")
    p.add_argument("--lr-floor", type=float, default=0.05, help="linear decay stops at this fraction of --lr")
    p.add_argument("--resume", type=Path, default=None,
                   help="qa / lora-context: continue from <dir>/last.pt + last-state.pt (same settings; --epochs may be larger)")
    p.add_argument("--freeze-lora", action="store_true",
                   help="qa / qa-context: keep the application LoRA at its initial values (up-projection zero, so it adds "
                        "nothing); writer and readers train (stage 6, memory without LoRA)")
    p.add_argument("--filter-context", action="store_true",
                   help="qa: drop train histories whose context prompt exceeds --max-context-tokens, as the context modes "
                        "do, so all stage-6 runs train on the same questions")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dtype", default="bfloat16")
    return p.parse_args()


def git_revision() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def set_source_layer(model, layer: int) -> None:
    """Pool the writer over ``hidden_states[layer]`` instead of the last layer (experiment-level override)."""
    if layer == -1:
        return

    def write_memory(self, source_input_ids, source_attention_mask):
        with torch.no_grad(), self.read_memory(None), self.lora_mode("source"):
            outputs = self.qwen(input_ids=source_input_ids, attention_mask=source_attention_mask,
                                output_hidden_states=True, use_cache=False, return_dict=True)
        return self.writer(outputs.hidden_states[layer].detach(), source_attention_mask)

    model.write_memory = types.MethodType(write_memory, model)


def context_prompt(formatter, r: dict) -> str:
    return formatter(CONTEXT_TEMPLATE.format(render_history(r["haystack_dates"], r["haystack_sessions"]),
                                             r["question_date"], r["question"]))


def memory_prompt(formatter, r: dict) -> str:
    return formatter(MEMORY_TEMPLATE.format(r["question_date"], r["question"]))


def answer_loss_batch(model, tokenizer, formatter, batch: list[dict], targets: dict | None, args) -> torch.Tensor:
    """Mean answer-token cross-entropy of one batch of questions (memory prompt for qa, history in context otherwise).

    Targets: the model-format answers when ``targets`` is given (no leading space, EOS only for finished answers),
    else the gold strings with a leading space and EOS (stage-1 rendering).
    """
    answers = [targets[r["question_id"]][0] if targets else r["answer"] for r in batch]
    eos_flags = [targets[r["question_id"]][1] for r in batch] if targets else None
    space = targets is None
    if args.mode in ("qa", "qa-context"):
        memories = [write_history(model, tokenizer, formatter, r["haystack_dates"], r["haystack_sessions"],
                                  args.max_session_tokens, args.max_sessions) for r in batch]
        memory = repeat_rows(stack_memories(memories), [1] * len(batch))
        prompt = memory_prompt if args.mode == "qa" else context_prompt
        ids, mask, labels, keep = answer_batch(tokenizer, [prompt(formatter, r) for r in batch], answers, model.device, space, eos_flags)
        logits = model(input_ids=ids, attention_mask=mask, memory=memory, use_cache=False, return_dict=True,
                       logits_to_keep=keep).logits
    else:
        ids, mask, labels, keep = answer_batch(tokenizer, [context_prompt(formatter, r) for r in batch], answers, model.device, space, eos_flags)
        with model.lora_mode("application"):
            logits = model.qwen(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True,
                                logits_to_keep=keep).logits
    return causal_answer_loss(logits.float(), labels[:, -keep:])


@torch.inference_mode()
def mean_answer_loss(model, tokenizer, formatter, records: list[dict], targets: dict | None, args) -> float:
    """Answer loss averaged over all ``records`` (per-question mean of per-batch means, batch 1), no updates.

    Train questions use their training targets; validation questions (no targets) use the gold strings as the
    stage-1 rendering did, so the validation number is comparable across runs but not with the train number.
    """
    model.eval()
    total = 0.0
    for r in records:
        total += answer_loss_batch(model, tokenizer, formatter, [r], targets, args).item()
    model.train()
    return round(total / max(1, len(records)), 4)


@torch.inference_mode()
def record_similarity(model, tokenizer, formatter, sessions: list[dict], args) -> float:
    """Mean pairwise cosine of the written records (keys) across sessions: 1.0 = the same record for every session."""
    model.eval()
    keys = []
    for s in sessions:
        ids, mask = session_source(tokenizer, formatter, s, args.max_session_tokens)
        rec = write_session(model, ids.to(model.device), mask.to(model.device), s["ordinal"])
        if getattr(model.writer, "kind", "pool") == "turn":  # variable cell count: compare the mean key per session
            keys.append(rec.keys[0][~rec.mask[0]].float().mean(dim=0))
        else:
            keys.append(rec.keys[0].float().flatten())
    k = torch.nn.functional.normalize(torch.stack(keys), dim=-1)
    c = k @ k.T
    model.train()
    return round(c[~torch.eye(len(keys), dtype=torch.bool, device=c.device)].mean().item(), 4)


@torch.inference_mode()
def evaluate_qa(model, tokenizer, formatter, records: list[dict], args, max_new_tokens: int = 64) -> dict:
    """Automatic metric on the validation questions (memory prompt for qa, history in context for the control)."""
    model.eval()
    correct, total, by_type = 0, 0, {}
    for r in records:
        if args.mode in ("qa", "qa-context"):
            memory = write_history(model, tokenizer, formatter, r["haystack_dates"], r["haystack_sessions"],
                                   args.max_session_tokens, args.max_sessions)
            prompt = memory_prompt if args.mode == "qa" else context_prompt
            enc = tokenizer(prompt(formatter, r), return_tensors="pt", add_special_tokens=False).to(model.device)
            with model.read_memory(memory), model.lora_mode("application"):
                out = model.qwen.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id)
        else:
            enc = tokenizer(context_prompt(formatter, r), return_tensors="pt", add_special_tokens=False).to(model.device)
            with model.lora_mode("application"):
                out = model.qwen.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id)
        pred = tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        ok = auto_correct(pred, r["answer"], r["question_type"])
        correct += ok
        total += 1
        t = by_type.setdefault(r["question_type"], [0, 0])
        t[0] += ok
        t[1] += 1
    model.train()
    return {"accuracy": round(correct / max(1, total), 4), "n": total,
            "by_type": {k: round(v[0] / v[1], 3) for k, v in sorted(by_type.items())}}


def derangement(sessions: list[dict], rng: random.Random) -> list[int]:
    """Index of a different session with the same ordinal where possible (else any other session)."""
    by_ord: dict[int, list[int]] = {}
    for i, s in enumerate(sessions):
        by_ord.setdefault(s["ordinal"], []).append(i)
    perm = list(range(len(sessions)))
    for idx in by_ord.values():
        if len(idx) < 2:
            continue
        p = idx[:]
        while any(a == b for a, b in zip(idx, p)):
            rng.shuffle(p)
        for a, b in zip(idx, p):
            perm[a] = b
    for i in range(len(perm)):
        if perm[i] == i:
            perm[i] = (i + 1) % len(perm)
    return perm


@torch.inference_mode()
def evaluate_copy(model, tokenizer, formatter, sessions: list[dict], prepared: list[tuple], perm: list[int], args) -> dict:
    """Gate metrics: user-turn token accuracy / loss with the session's own, the null and a shuffled record."""
    model.eval()
    records = []
    for s, (src_ids, src_mask, _, _, _) in zip(sessions, prepared, strict=True):
        records.append(write_session(model, src_ids.to(model.device), src_mask.to(model.device), s["ordinal"]))
    sums = {c: torch.zeros(3, dtype=torch.float64) for c in ("own", "null", "shuffled")}
    for i, (_, _, tgt_ids, labels, weights) in enumerate(prepared):
        for cond, mem in (("own", records[i]), ("null", null_memory(records[i])), ("shuffled", records[perm[i]])):
            d = copy_loss(model, last_hidden(model, tgt_ids, mem), labels, weights, grad=False)
            n = d["user_tokens"].item()
            sums[cond] += torch.tensor([d["user_loss"].item() * n, d["user_accuracy"].item() * n, n], dtype=torch.float64)
    model.train()
    out = {c: {"user_loss": round((v[0] / v[2]).item(), 4), "user_accuracy": round((v[1] / v[2]).item(), 4)} for c, v in sums.items()}
    own_gain = out["own"]["user_accuracy"] - out["null"]["user_accuracy"]
    shuf_gain = out["shuffled"]["user_accuracy"] - out["null"]["user_accuracy"]
    out["gain_own"] = round(own_gain, 4)
    out["gain_shuffled"] = round(shuf_gain, 4)
    out["gate"] = bool(own_gain >= 0.10 and shuf_gain <= 0.2 * own_gain)
    out["user_tokens"] = int(sums["own"][2].item())
    out.update(cell_similarity(records, perm))
    return out


def mean_copy_loss(model, sessions: list[dict], prepared: list[tuple]) -> dict:
    """Copy mode, no updates: mean training loss (per session, as optimised) and user-turn loss / accuracy (per token)
    over all given sessions, each with its own record."""
    model.eval()
    loss, user = 0.0, torch.zeros(3, dtype=torch.float64)
    with torch.no_grad():
        for s, (src_ids, src_mask, tgt_ids, labels, weights) in zip(sessions, prepared, strict=True):
            rec = write_session(model, src_ids.to(model.device), src_mask.to(model.device), s["ordinal"])
            d = copy_loss(model, last_hidden(model, tgt_ids, rec), labels, weights, grad=False)
            n = d["user_tokens"].item()
            loss += d["loss"].item()
            user += torch.tensor([d["user_loss"].item() * n, d["user_accuracy"].item() * n, n], dtype=torch.float64)
    model.train()
    return {"train_mean_copy_loss": round(loss / len(sessions), 4), "train_mean_user_loss": round((user[0] / user[2]).item(), 4),
            "train_mean_user_accuracy": round((user[1] / user[2]).item(), 4), "train_sessions_scored": len(sessions)}


def cell_similarity(records: list, perm: list[int]) -> dict:
    """Mean cosine between the cells (keys) of one record, and between cells of a record and of its shuffled partner."""
    within, across, cells = [], [], []
    for i, rec in enumerate(records):
        k = torch.nn.functional.normalize(rec.keys[0][~rec.mask[0]].float(), dim=-1)
        o = records[perm[i]]
        ko = torch.nn.functional.normalize(o.keys[0][~o.mask[0]].float(), dim=-1)
        n = k.shape[0]
        cells.append(n)
        if n > 1:
            c = k @ k.T
            within.append(c[~torch.eye(n, dtype=torch.bool, device=c.device)].mean().item())
        across.append((k @ ko.T).mean().item())
    return {"cell_cos_within": round(sum(within) / max(1, len(within)), 4),
            "cell_cos_across": round(sum(across) / len(across), 4), "mean_cells": round(sum(cells) / len(cells), 2)}


def main() -> None:
    args = parse_args()
    defaults = {"copy": (10, 1e-4), "qa": (20, 5e-5), "qa-context": (20, 5e-5), "lora-context": (20, 1e-4)}
    args.epochs = args.epochs or defaults[args.mode][0]
    args.lr = args.lr or defaults[args.mode][1]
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
    model = build_model(qwen, args.cells, args.memory_width, args.injection_layers, args.lora_rank,
                        writer=args.writer, tokenizer=tokenizer, reader_layers=args.reader_layers)
    set_source_layer(model, args.source_layer)
    if args.mode == "lora-context":
        for name, p in model.named_parameters():
            if ".lora_" not in name:
                p.requires_grad_(False)
    if args.freeze_lora:
        assert args.mode in ("qa", "qa-context"), "--freeze-lora is for the memory modes"
        for name, p in model.named_parameters():
            if ".lora_" in name:
                p.requires_grad_(False)
    init_meta = None
    if args.mode in ("qa", "qa-context") and args.init is not None:  # without --init: random writer/readers, LoRA at zero (from scratch)
        init_meta = json.loads((args.init / "config.json").read_text())
        for key in ("cells", "memory_width", "injection_layers", "lora_rank", "source_layer"):
            assert init_meta[key] == getattr(args, key), (key, init_meta[key], getattr(args, key))
        assert init_meta.get("writer", "pool") == args.writer, ("writer", init_meta.get("writer", "pool"), args.writer)
        assert init_meta.get("reader_layers") == args.reader_layers, ("reader_layers", init_meta.get("reader_layers"), args.reader_layers)
        model.load_trainable_state_dict(torch.load(args.init / "best.pt", map_location="cuda"))
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)

    train_records = load_partition("train")
    val_records = load_partition("validation")
    train_sessions = unique_sessions(train_records)
    val_sessions = unique_sessions(val_records)
    if args.val_limit:
        val_records, val_sessions = val_records[: args.val_limit], val_sessions[: args.val_limit]
    skipped = 0
    targets, target_counts = None, None
    if args.targets is not None and args.mode != "copy":
        tfile = json.loads(args.targets.read_text(encoding="utf-8"))
        assert tfile["split_sha256"] == sha256(SPLIT) and tfile["partition"] == "train", "targets built for another split"
        targets = {q: (t["target"], bool(t.get("finished", True))) for q, t in tfile["targets"].items()}
        target_counts = tfile["counts"]
        train_records = [r for r in train_records if r["question_id"] in targets]  # train_sessions keeps all 300 histories
    if args.mode in ("lora-context", "qa-context") or args.filter_context:
        keep = []
        for r in train_records:
            if len(tokenizer(context_prompt(formatter, r), add_special_tokens=False).input_ids) <= args.max_context_tokens:
                keep.append(r)
        skipped = len(train_records) - len(keep)
        train_records = keep

    if args.mode == "copy":
        def prepare(s):
            src_ids, src_mask = session_source(tokenizer, formatter, s, args.max_session_tokens)
            tgt_ids, labels, weights = copy_target(tokenizer, formatter, s, args.max_session_tokens, args.user_weight)
            return src_ids, src_mask, tgt_ids, labels, weights
        train_prepared = [prepare(s) for s in train_sessions]
        val_prepared = [prepare(s) for s in val_sessions]
        probe = list(range(min(args.train_probe, len(train_sessions))))
        val_perm = derangement(val_sessions, random.Random(20261207))
        probe_perm = derangement([train_sessions[i] for i in probe], random.Random(20261207))
        steps_per_epoch = len(train_sessions) // args.accumulate
    else:
        train_prepared = val_prepared = None
        steps_per_epoch = len(train_records) // args.batch
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / 50) * max(args.lr_floor, 1 - s / max(1, total_steps)))

    meta = {
        "issue": 16, "stage": 2, "mode": args.mode, "model": args.model, "revision": args.revision, "dtype": args.dtype,
        "cells": args.cells, "memory_width": args.memory_width, "injection_layers": args.injection_layers,
        "lora_rank": args.lora_rank, "source_layer": args.source_layer, "writer": args.writer,
        "reader_layers": args.reader_layers, "reader_layer_indices": list(model.layer_indices),
        "bytes_per_session_bf16": None if args.writer == "turn" else args.cells * 2 * args.memory_width * 2,
        "bytes_per_cell_bf16": 2 * args.memory_width * 2,
        "epochs": args.epochs, "batch_histories": args.batch, "accumulate_sessions": args.accumulate, "lr": args.lr,
        "weight_decay": args.weight_decay, "user_weight": args.user_weight, "aux_weight": args.aux_weight,
        "max_session_tokens": args.max_session_tokens, "max_sessions": args.max_sessions,
        "max_context_tokens": args.max_context_tokens, "skipped_train_histories": skipped,
        "targets": rel(args.targets) if args.targets else None, "targets_sha256": sha256(args.targets) if args.targets else None,
        "target_counts": target_counts, "answer_leading_space": targets is None,
        "split": rel(SPLIT), "split_sha256": sha256(SPLIT), "train_questions": len(train_records),
        "train_sessions": len(train_sessions), "val_questions": len(val_records), "val_sessions": len(val_sessions),
        "init": rel(args.init) if args.init else None, "init_config": init_meta,
        "trainable_parameters": n_trainable, "lora": model.lora_summary(), "seed": args.seed,
        "steps_per_epoch": steps_per_epoch, "total_steps": total_steps, "lr_floor": args.lr_floor,
        "resume": rel(args.resume) if args.resume else None,
        "freeze_lora": args.freeze_lora, "filter_context": args.filter_context,
        "repository_commit": git_revision(), "started": datetime.now().isoformat(timespec="seconds"),
    }
    (args.out / "config.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(f"{args.mode}: {len(train_records)} train questions / {len(train_sessions)} sessions, {total_steps} steps, "
          f"{n_trainable:,} trainable params", flush=True)

    log = (args.out / "log.jsonl").open("a", encoding="utf-8")

    def record(rec: dict) -> None:
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(rec, flush=True)

    def save(name: str) -> None:
        torch.save(model.trainable_state_dict(), args.out / f"{name}.pt")

    def save_state(name: str, epoch: int, step: int, best: dict) -> None:
        """<name>.pt plus everything needed to continue training from this point (--resume); one file, overwritten."""
        save(name)
        torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "epoch": epoch, "step": step,
                    "best": best, "rng": rng.getstate(), "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state()}, args.out / f"{name}-state.pt")

    best = {"score": None}
    step, t0 = 0, time.perf_counter()
    first_epoch = 0
    if args.resume is not None:
        model.load_trainable_state_dict(torch.load(args.resume / "last.pt", map_location="cuda"))
        state = torch.load(args.resume / "last-state.pt", map_location="cuda", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step, first_epoch, best = state["step"], state["epoch"] + 1, state["best"]
        rng.setstate(state["rng"])
        torch.set_rng_state(state["torch_rng"].cpu())
        torch.cuda.set_rng_state(state["cuda_rng"].cpu())
        print(f"resumed from {args.resume} at epoch {first_epoch}, step {step}", flush=True)
    model.train()
    stop = False
    for epoch in range(first_epoch, args.epochs):
        if stop:
            break
        if args.mode == "copy":
            order = list(range(len(train_sessions)))
            rng.shuffle(order)
            for b in range(steps_per_epoch):
                if args.max_steps and step >= args.max_steps:
                    stop = True
                    break
                optimizer.zero_grad(set_to_none=True)
                acc_loss, acc_user = 0.0, 0.0
                for i in order[b * args.accumulate : (b + 1) * args.accumulate]:
                    s = train_sessions[i]
                    src_ids, src_mask, tgt_ids, labels, weights = train_prepared[i]
                    rec_mem = write_session(model, src_ids.to(model.device), src_mask.to(model.device), s["ordinal"])
                    d = copy_loss(model, last_hidden(model, tgt_ids, rec_mem), labels, weights)
                    (d["loss"] / args.accumulate).backward()
                    acc_loss += d["loss"].item() / args.accumulate
                    acc_user += d["user_accuracy"].item() / args.accumulate
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                step += 1
                if step % 10 == 0:
                    record({"step": step, "epoch": epoch, "loss": round(acc_loss, 4), "train_user_accuracy": round(acc_user, 4),
                            "lr": scheduler.get_last_lr()[0], "elapsed_s": round(time.perf_counter() - t0)})
            val = evaluate_copy(model, tokenizer, formatter, val_sessions, val_prepared, val_perm, args)
            tr = evaluate_copy(model, tokenizer, formatter, [train_sessions[i] for i in probe], [train_prepared[i] for i in probe],
                               probe_perm, args)
            record({"step": step, "epoch": epoch, "val": val, "train_probe": tr})
            if args.train_loss_every and (epoch + 1) % args.train_loss_every == 0:
                record({"step": step, "epoch": epoch, **mean_copy_loss(model, train_sessions, train_prepared),
                        "elapsed_s": round(time.perf_counter() - t0)})
            save("last")
            if best["score"] is None or val["own"]["user_loss"] < best["score"]:
                best = {"score": val["own"]["user_loss"], "step": step, "epoch": epoch, "val": val, "train_probe": tr}
                save("best")
                (args.out / "best.json").write_text(json.dumps(best, indent=2) + "\n")
        else:
            order = list(range(len(train_records)))
            rng.shuffle(order)
            for b in range(steps_per_epoch):
                if args.max_steps and step >= args.max_steps:
                    stop = True
                    break
                batch = [train_records[i] for i in order[b * args.batch : (b + 1) * args.batch]]
                # Two backward passes (answer, then copy): the gradient is the same sum as backward of
                # (loss + aux_weight * aux), but the answer graph is freed before the copy graph is built,
                # which lowers peak memory (stage 5 OOMed at epoch 14 with one combined backward).
                optimizer.zero_grad(set_to_none=True)
                loss = answer_loss_batch(model, tokenizer, formatter, batch, targets, args)
                loss.backward()
                aux = torch.zeros((), device=model.device)
                if args.mode in ("qa", "qa-context") and args.aux_weight > 0:
                    s = train_sessions[rng.randrange(len(train_sessions))]
                    src_ids, src_mask = session_source(tokenizer, formatter, s, args.max_session_tokens)
                    tgt_ids, c_labels, c_weights = copy_target(tokenizer, formatter, s, args.max_session_tokens, args.user_weight)
                    rec_mem = write_session(model, src_ids.to(model.device), src_mask.to(model.device), s["ordinal"])
                    aux = copy_loss(model, last_hidden(model, tgt_ids, rec_mem), c_labels, c_weights)["loss"]
                    (args.aux_weight * aux).backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                step += 1
                if step % 10 == 0:
                    record({"step": step, "epoch": epoch, "answer_loss": round(loss.item(), 4), "copy_loss": round(aux.item(), 4),
                            "lr": scheduler.get_last_lr()[0], "elapsed_s": round(time.perf_counter() - t0)})
                if step % args.eval_every == 0 or step == total_steps:
                    val = evaluate_qa(model, tokenizer, formatter, val_records, args)
                    record({"step": step, "epoch": epoch, "val": val})
                    # no save("last") here: last.pt must stay paired with last-state.pt (epoch end) for --resume
                    if best["score"] is None or val["accuracy"] > best["score"]:
                        best = {"score": val["accuracy"], "step": step, "epoch": epoch, "val": val}
                        save_state("best", epoch, step, best)
                        (args.out / "best.json").write_text(json.dumps(best, indent=2) + "\n")
            if args.train_loss_every and (epoch + 1) % args.train_loss_every == 0:
                rec = {"step": step, "epoch": epoch, "train_mean_answer_loss": mean_answer_loss(model, tokenizer, formatter, train_records, targets, args),
                       "val_mean_answer_loss": mean_answer_loss(model, tokenizer, formatter, val_records, None, args)}
                if args.mode in ("qa", "qa-context"):
                    rec["record_cos_across_sessions"] = record_similarity(model, tokenizer, formatter, val_sessions[:40], args)
                rec["elapsed_s"] = round(time.perf_counter() - t0)
                record(rec)
            save_state("last", epoch, step, best)
    meta["finished"] = datetime.now().isoformat(timespec="seconds")
    meta["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    meta["steps_done"] = step
    meta["best"] = {k: v for k, v in best.items() if k != "train_probe"}
    (args.out / "config.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
