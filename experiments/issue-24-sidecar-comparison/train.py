#!/usr/bin/env python3
"""Issue #24 step 1: train the bAbI per-token sidecar on the #22 task (SQuAD only), from the repro checkpoint.

Loss and data as #22 ``train.py``: each step ``--batch-size`` SQuAD rows; memory of their passages; loss =
lambda_qa * CE_answer(question | own memory) + lambda_rec * CE_reconstruct(passage | own memory). Every
``--val-every`` steps: validation CE on the same fixed SQuAD-dev subset as #22 (own, shuffled, null memory).
Checkpoint = lowest validation CE_answer. Optimiser as the repro run of the init checkpoint (AdamW, constant lr,
no warmup, clipping); the sidecar is bf16 like the Qwen weights, as in repro.

--mix counterfactual (plan step 3): data = runs/counterfactual/data (TriviaQA); a batch is batch_size / 4
passages, each in 4 versions (original, two same-type swaps, one nonsense swap, drawn on the fly as in
train_text_lora.py); each version's memory is written from its own passage, the answer target is the answer
written in that passage and the reconstruction target is that passage. Validation: CE_answer on the val rows for
the original, same-type and nonsense passages (fixed swaps of the file); selection = their mean.

Usage (repo root, PYTHONPATH=src):
  python experiments/issue-24-sidecar-comparison/train.py --output runs/sidecar-comparison/repro-init/sidecar.pt
  python experiments/issue-24-sidecar-comparison/train.py --mix counterfactual --data runs/counterfactual/data \
      --output runs/counterfactual/sidecar-cf/sidecar.pt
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
from sidecar import (  # noqa: E402
    QUESTION_PROMPT_VERSION, SidecarMemory, render_question, render_reconstruct,
)

from memwmlm.models.memory_qwen import MemoryQwenConfig  # noqa: E402

VERSIONS = ("original", "same_type", "nonsense")


def version_row(row: dict, version: str) -> dict:
    """The row as seen with one passage version: that passage, and the answer written in it."""
    if version == "original":
        return row
    cf = row["counterfactual"][version]
    return {**row, "passage": cf["passage"], "answer_surface": cf["answer_surface"]}


MODEL, REVISION = "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
INIT = Path("runs/repro_stageA/checkpoint_4096.pt")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


def git(*cmd: str) -> str:
    return subprocess.run(["git", *cmd], capture_output=True, text=True, check=False).stdout.strip()


def step_loss(memory: SidecarMemory, rows: list[dict], lambda_rec: float, record_rows: list[dict] | None = None,
              null: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    source = record_rows if record_rows is not None else rows
    state = memory.write(["" if null else r["passage"] for r in source])
    ce_qa = memory.lm_loss([render_question(r["question"]) for r in rows], state, [r["answer_surface"] for r in rows])
    if lambda_rec > 0:
        ce_rec = memory.lm_loss([render_reconstruct()] * len(rows), state, [r["passage"] for r in rows])
    else:
        ce_rec = torch.zeros((), device=ce_qa.device)
    return ce_qa, ce_rec


@torch.no_grad()
def validate(memory: SidecarMemory, val: list[dict], batch: int, lambda_rec: float) -> dict:
    sums = {"ce_qa": 0.0, "ce_rec": 0.0, "ce_qa_shuffled": 0.0, "ce_qa_null": 0.0}
    n = 0
    for start in range(0, len(val), batch):
        rows = val[start:start + batch]
        shifted = rows[1:] + rows[:1]
        qa, rec = step_loss(memory, rows, lambda_rec)
        qa_s, _ = step_loss(memory, rows, 0.0, record_rows=shifted)
        qa_n, _ = step_loss(memory, rows, 0.0, null=True)
        k = len(rows)
        for key, value in (("ce_qa", qa), ("ce_rec", rec), ("ce_qa_shuffled", qa_s), ("ce_qa_null", qa_n)):
            sums[key] += value.item() * k
        n += k
    return {key: round(v / n, 4) for key, v in sums.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("runs/delta-rule/squad"))
    p.add_argument("--mix", choices=("plain", "counterfactual"), default="plain")
    p.add_argument("--init", type=Path, default=INIT, help="repro sidecar checkpoint ('none' = from scratch)")
    p.add_argument("--lambda-rec", type=float, default=1.0)
    p.add_argument("--lambda-qa", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=7e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--warmup", type=int, default=0, help="linear lr warmup steps (e.g. when continuing without "
                                                          "optimizer state)")
    p.add_argument("--init-optimizer", type=Path, default=None, help="optimizer state saved by a previous run")
    p.add_argument("--val-rows", type=int, default=512)
    p.add_argument("--val-every", type=int, default=1000)
    p.add_argument("--val-batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--revision", default=REVISION)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, local_files_only=True)
    qwen = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16,
                                                local_files_only=True).to(args.device).eval()
    init_meta = None
    if str(args.init) != "none":
        init = torch.load(args.init, map_location="cpu", weights_only=False, mmap=True)
        config = MemoryQwenConfig.from_checkpoint(init["memory_config"])
        memory = SidecarMemory(qwen, tokenizer, config)
        memory.model.load_trainable_state_dict(init["sidecar_state_dict"])
        init_meta = {"path": str(args.init), "step": init.get("step"), "task": init.get("task"),
                     "training_config": init.get("training_config")}
        del init
    else:
        config = MemoryQwenConfig(memory_width=4096, writer_heads=8, reader_heads=8, injection_indices=(0, 1, 2, 3),
                                  gate_bias_init=0.0, lora_rank=8, lora_alpha=16.0, lora_dropout=0.1,
                                  source_lora_rank=8, source_lora_alpha=16.0, source_lora_dropout=0.1)
        memory = SidecarMemory(qwen, tokenizer, config)

    train = read_jsonl(args.data / "train.jsonl")
    val = read_jsonl(args.data / "val.jsonl")
    random.Random(1).shuffle(val)  # the same validation subset as #22 train.py
    val = val[: args.val_rows]
    rng = random.Random(args.seed)
    if args.mix == "counterfactual":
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

    params = [p_ for p_ in memory.model.parameters() if p_.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay)
    if args.init_optimizer is not None:
        opt.load_state_dict(torch.load(args.init_optimizer, map_location=args.device, weights_only=False))
    meta = {"issue": 24, "memory_config": dict(config.__dict__), "args": {k: str(v) for k, v in vars(args).items()},
            "trainable_parameters": memory.model.trainable_parameter_summary(), "init": init_meta,
            "selection": "lowest val ce_qa" if args.mix == "plain" else "lowest mean val ce_qa over versions", "prompt_versions": {"question": QUESTION_PROMPT_VERSION,
                                                                 "source": "repro render_source_episode",
                                                                 "reconstruct": "repro render_application_episode"},
            "train_rows": len(train), "val_rows": len(val), "repository_commit": git("rev-parse", "HEAD"),
            "working_tree_dirty": bool(git("status", "--porcelain")), "torch": torch.__version__}
    print(json.dumps({k: meta[k] for k in ("trainable_parameters", "train_rows", "val_rows", "init")}), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    log, best = [], None

    def evaluate(step: int) -> None:
        nonlocal best
        memory.model.train(False)
        row = {"step": step, **validate(memory, val, args.val_batch, args.lambda_rec)}
        if args.mix == "counterfactual":
            for v in VERSIONS[1:]:
                vr = validate(memory, [version_row(r, v) for r in val], args.val_batch, 0.0)
                row[f"ce_qa_{v}"] = vr["ce_qa"]
            row["select"] = round((row["ce_qa"] + row["ce_qa_same_type"] + row["ce_qa_nonsense"]) / 3, 4)
        else:
            row["select"] = row["ce_qa"]
        memory.model.train(True)
        if step > 0 and (best is None or row["select"] < best[0]):
            best = (row["select"], step, {k: v.clone() for k, v in memory.model.trainable_state_dict().items()})
            row["selected"] = True
        log.append(row)
        print(json.dumps(row), flush=True)

    evaluate(0)
    started, running = time.time(), []
    for step in range(1, args.steps + 1):
        rows = draw()
        ce_qa, ce_rec = step_loss(memory, rows, args.lambda_rec)
        loss = args.lambda_qa * ce_qa + args.lambda_rec * ce_rec
        if args.warmup:
            for g in opt.param_groups:
                g["lr"] = args.lr * min(1.0, step / args.warmup)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, args.clip)
        opt.step()
        running.append((ce_qa.item(), ce_rec.item(), grad_norm.item()))
        if step % 50 == 0:
            avg = [sum(x[i] for x in running) / len(running) for i in range(3)]
            print(json.dumps({"step": step, "ce_qa": round(avg[0], 4), "ce_rec": round(avg[1], 4),
                              "grad_norm": round(avg[2], 3), "seconds": round(time.time() - started)}), flush=True)
            running = []
        if step % args.val_every == 0 or step == args.steps:
            evaluate(step)

    torch.save({**meta, "format": "issue24-sidecar", "sidecar_state_dict": best[2], "selected_step": best[1],
                "selected_val_select": best[0]}, args.output)
    torch.save(opt.state_dict(), args.output.with_suffix(".opt.pt"))  # last step, for continuation
    args.output.with_suffix(".log.json").write_text(json.dumps(log, indent=1) + "\n")
    print(json.dumps({"saved": str(args.output), "selected_step": best[1], "val_select": best[0]}), flush=True)


if __name__ == "__main__":
    main()
