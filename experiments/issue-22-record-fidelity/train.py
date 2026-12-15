#!/usr/bin/env python3
"""Train the issue #22 record writer + reader projector on plain rows or the #24 counterfactual mix.

Each step: ``--batch-size`` rows; records of their passages (writer LoRA + m memory tokens); loss =
lambda_qa * CE_answer(question | own record) + lambda_rec * CE_reconstruct(passage | own record). Qwen3-1.7B stays
frozen. Every ``--val-every`` steps: validation CE on a fixed validation subset with the own record, and (logged
only) with a shuffled record (another row's) and the null record (empty passage). Checkpoint = lowest validation
CE_answer (mean over versions for #24, CE_reconstruct when lambda_qa = 0).

Two-stage control (amendment 2026-12-05): stage 1 ``--lambda-qa 0`` trains the writer (and projector) on
reconstruction only; stage 2 ``--init STAGE1 --freeze-writer --lambda-rec 0`` freezes the writer (LoRA + memory
tokens) and trains only the projector on answers, starting from the stage-1 projector.

Usage (repo root):
  python experiments/issue-22-record-fidelity/train.py --memory-tokens 4 --output runs/record-fidelity/m4/record.pt
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from record_model import (  # noqa: E402
    RECONSTRUCT_PROMPT_VERSION, RECORD_PROMPT_VERSION, RecordConfig, RecordMemory, render_record_question,
    render_record_reconstruct,
)

MODEL, REVISION = "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


VERSIONS = ("original", "same_type", "nonsense")


def version_row(row: dict, version: str) -> dict:
    """The row with one passage version of the issue #24 data: that passage and the answer written in it."""
    if version == "original":
        return row
    cf = row["counterfactual"][version]
    return {**row, "passage": cf["passage"], "answer_surface": cf["answer_surface"]}


def git(*cmd: str) -> str:
    r = subprocess.run(["git", *cmd], capture_output=True, text=True, check=False)
    return r.stdout.strip()


def step_loss(memory: RecordMemory, rows: list[dict], lambda_rec: float, record_rows: list[dict] | None = None,
              null: bool = False, qa: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """(CE_answer, CE_reconstruct) for ``rows``; the records come from ``record_rows`` (default: the rows'
    own passages) or from empty passages (``null``)."""

    source = record_rows if record_rows is not None else rows
    passages = ["" if null else r["passage"] for r in source]
    soft = memory.projector(memory.write(passages))
    if qa:
        ce_qa = memory.lm_loss([render_record_question(r["question"]) for r in rows], soft,
                               [r["answer_surface"] for r in rows])
    else:  # reconstruction-only training step (stage 1 of the two-stage control): no answer pass
        ce_qa = torch.zeros((), device=soft.device)
    if lambda_rec > 0:
        ce_rec = memory.lm_loss([render_record_reconstruct()] * len(rows), soft, [r["passage"] for r in rows])
    else:
        ce_rec = torch.zeros((), device=ce_qa.device)
    return ce_qa, ce_rec


def backward_batch(memory: RecordMemory, rows: list[dict], lambda_qa: float, lambda_rec: float,
                   micro_batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Accumulate one logical batch. Caller clears gradients and clips/steps once per batch."""
    if micro_batch_size >= len(rows):
        qa, rec = step_loss(memory, rows, lambda_rec, qa=lambda_qa > 0)
        (lambda_qa * qa + lambda_rec * rec).backward()
        return qa.detach(), rec.detach()

    chunks = [rows[i:i + micro_batch_size] for i in range(0, len(rows), micro_batch_size)]

    def token_weights(field: str) -> list[float]:
        # lm_loss averages over supervised tokens, including one <|im_end|> per target.
        counts = [sum(len(memory.tokenizer(r[field], add_special_tokens=False)["input_ids"]) + 1
                      for r in chunk) for chunk in chunks]
        total = sum(counts)
        return [n / total for n in counts]

    qa_weights = token_weights("answer_surface") if lambda_qa > 0 else [0.] * len(chunks)
    rec_weights = token_weights("passage") if lambda_rec > 0 else [0.] * len(chunks)
    total_qa = torch.zeros((), device=memory.device)
    total_rec = torch.zeros((), device=memory.device)
    for chunk, w_qa, w_rec in zip(chunks, qa_weights, rec_weights, strict=True):
        qa, rec = step_loss(memory, chunk, lambda_rec, qa=lambda_qa > 0)
        (lambda_qa * w_qa * qa + lambda_rec * w_rec * rec).backward()
        total_qa.add_(qa.detach(), alpha=w_qa)
        total_rec.add_(rec.detach(), alpha=w_rec)
    return total_qa, total_rec


@torch.no_grad()
def validate(memory: RecordMemory, val: list[dict], batch: int, lambda_rec: float) -> dict:
    sums = {"ce_qa": 0.0, "ce_rec": 0.0, "ce_qa_shuffled": 0.0, "ce_qa_null": 0.0}
    n = 0
    for start in range(0, len(val), batch):
        rows = val[start:start + batch]
        shifted = rows[1:] + rows[:1]  # another row's passage (fixed derangement inside the batch)
        qa, rec = step_loss(memory, rows, lambda_rec)
        qa_s, _ = step_loss(memory, rows, 0.0, record_rows=shifted)
        qa_n, _ = step_loss(memory, rows, 0.0, null=True)
        k = len(rows)
        sums["ce_qa"] += qa.item() * k
        sums["ce_rec"] += rec.item() * k
        sums["ce_qa_shuffled"] += qa_s.item() * k
        sums["ce_qa_null"] += qa_n.item() * k
        n += k
    return {key: round(v / n, 4) for key, v in sums.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("runs/delta-rule/squad"),
                   help="output dir of issue-6 prepare_squad.py (train.jsonl, val.jsonl, manifest.json)")
    p.add_argument("--mix", choices=("plain", "counterfactual"), default="plain",
                   help="counterfactual: issue #24 data (--data runs/counterfactual/data); a batch is batch_size / 4 "
                        "passages x 4 versions (original, 2 same-type, 1 nonsense swap), as in issue-24 train.py; "
                        "selection = mean val CE_answer over the three versions")
    p.add_argument("--memory-tokens", type=int, required=True, help="m, vectors per record")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--lambda-rec", type=float, default=1.0)
    p.add_argument("--lambda-qa", type=float, default=1.0)
    p.add_argument("--init", type=Path, default=None, help="start from this record checkpoint (same m)")
    p.add_argument("--freeze-writer", action="store_true", help="train the projector only (needs --init)")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--micro-batch-size", type=int, default=None,
                   help="maximum training rows per forward/backward pass (default: full batch); "
                        "one optimizer step still uses --batch-size rows")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--val-rows", type=int, default=512)
    p.add_argument("--val-every", type=int, default=250)
    p.add_argument("--val-batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--revision", default=REVISION)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.micro_batch_size is not None and args.micro_batch_size < 1:
        p.error("--micro-batch-size must be positive")
    if args.batch_size < 1 or (args.mix == "counterfactual" and args.batch_size % 4):
        p.error("--batch-size must be positive and a multiple of 4 for the counterfactual mix")
    if args.freeze_writer and args.init is None:
        raise SystemExit("--freeze-writer needs --init (a trained writer)")
    if args.lambda_qa <= 0 and args.lambda_rec <= 0:
        raise SystemExit("at least one of --lambda-qa / --lambda-rec must be positive")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16,
                                                 local_files_only=True).to(args.device).eval()
    config = RecordConfig(memory_tokens=args.memory_tokens, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha)
    memory = RecordMemory(model, tokenizer, config)
    init_meta = None
    if args.init is not None:
        init = torch.load(args.init, map_location="cpu", weights_only=False)
        if RecordConfig.from_json(init["config"]) != config:
            raise SystemExit(f"--init config {init['config']} differs from {config.to_json()}")
        memory.load_trainable_state(init["state"])
        init_meta = {"path": str(args.init), "selected_step": init.get("selected_step"), "args": init.get("args")}
    if args.freeze_writer:
        memory.memory_tokens.requires_grad_(False)
        for lora in memory.loras:
            lora.down.weight.requires_grad_(False)
            lora.up.weight.requires_grad_(False)
    select_key = "ce_qa" if args.lambda_qa > 0 else "ce_rec"
    if args.mix == "counterfactual":
        if args.lambda_qa <= 0:
            raise SystemExit("--mix counterfactual needs the answer loss")
        select_key = "select"

    train = read_jsonl(args.data / "train.jsonl")
    val = read_jsonl(args.data / "val.jsonl")
    random.Random(1).shuffle(val)  # fixed subset, independent of --seed
    val = val[: args.val_rows]
    rng = random.Random(args.seed)
    if args.mix == "counterfactual":
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "issue-24-sidecar-comparison"))
        from prepare_counterfactual import GROUP_OF_TYPE  # noqa: E402
        from train_text_lora import as_item, swapped  # noqa: E402
        train = [as_item(r) for r in train]
        pools, groups = {}, {}
        for it in train:
            if it["type_agree"]:
                pools.setdefault(it["answer_type"], []).append(it)
                groups.setdefault(GROUP_OF_TYPE[it["answer_type"]], []).append(it)
        far = {g: [d for g2, ds in groups.items() if g2 != g for d in ds] for g in groups}

    def draw() -> list[dict]:
        if args.mix == "plain":
            return rng.sample(train, args.batch_size)
        rows = []
        while len(rows) < args.batch_size:
            it = rng.choice(train)
            sw = swapped(it, pools, far, rng)
            if sw is None:
                continue
            rows.append(it)
            rows += [version_row(r, kind) for kind, r in sw]
        return rows

    params = [p_ for p_ in memory.parameters() if p_.requires_grad]
    n_params = {"trained": sum(p_.numel() for p_ in params),
                "lora": sum(p_.numel() for l_ in memory.loras for p_ in (l_.down.weight, l_.up.weight)),
                "memory_tokens": memory.memory_tokens.numel(),
                "projector": sum(p_.numel() for p_ in memory.projector.parameters())}
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))
    meta = {"issue": 22, "config": config.to_json(), "args": {k: str(v) for k, v in vars(args).items()},
            "trainable_parameters": n_params, "record_bytes_bf16": memory.record_bytes(),
            "init": init_meta, "freeze_writer": args.freeze_writer, "selection": f"lowest val {select_key}",
            "prompt_versions": {"qa": RECORD_PROMPT_VERSION, "reconstruct": RECONSTRUCT_PROMPT_VERSION},
            "squad_manifest": json.loads((args.data / "manifest.json").read_text()) if (args.data / "manifest.json").exists() else None,
            "train_rows": len(train), "val_rows": len(val), "repository_commit": git("rev-parse", "HEAD"),
            "working_tree_dirty": bool(git("status", "--porcelain")), "torch": torch.__version__}
    micro_batch_size = min(args.micro_batch_size or args.batch_size, args.batch_size)
    print(json.dumps({**{k: meta[k] for k in ("trainable_parameters", "record_bytes_bf16", "train_rows", "val_rows")},
                      "batch_size": args.batch_size, "micro_batch_size": micro_batch_size}), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    log, best = [], None

    def evaluate(step: int) -> None:
        nonlocal best
        memory.eval()
        row = {"step": step, **validate(memory, val, args.val_batch, args.lambda_rec)}
        if args.mix == "counterfactual":
            for v in VERSIONS[1:]:
                row[f"ce_qa_{v}"] = validate(memory, [version_row(r, v) for r in val], args.val_batch, 0.0)["ce_qa"]
            row["select"] = round((row["ce_qa"] + row["ce_qa_same_type"] + row["ce_qa_nonsense"]) / 3, 4)
        memory.train()
        if step > 0 and (best is None or row[select_key] < best[0]):
            best = (row[select_key], step, memory.trainable_state())
            row["selected"] = True
        log.append(row)
        print(json.dumps(row), flush=True)

    evaluate(0)
    started, running = time.time(), []
    for step in range(1, args.steps + 1):
        rows = draw()
        opt.zero_grad(set_to_none=True)
        ce_qa, ce_rec = backward_batch(memory, rows, args.lambda_qa, args.lambda_rec, micro_batch_size)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, args.clip)
        opt.step()
        sched.step()
        running.append((ce_qa.item(), ce_rec.item(), grad_norm.item()))
        if step % 50 == 0:
            avg = [sum(x[i] for x in running) / len(running) for i in range(3)]
            print(json.dumps({"step": step, "ce_qa": round(avg[0], 4), "ce_rec": round(avg[1], 4),
                              "grad_norm": round(avg[2], 3), "seconds": round(time.time() - started)}), flush=True)
            running = []
        if step % args.val_every == 0 or step == args.steps:
            evaluate(step)

    torch.save({**meta, "state": best[2], "selected_step": best[1], f"selected_val_{select_key}": best[0]},
               args.output)
    args.output.with_suffix(".log.json").write_text(json.dumps(log, indent=1) + "\n")
    print(json.dumps({"saved": str(args.output), "selected_step": best[1], f"val_{select_key}": best[0]}), flush=True)


if __name__ == "__main__":
    main()
