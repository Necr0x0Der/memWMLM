#!/usr/bin/env python3
"""Issue #24, plan step 2: Qwen3-1.7B + LoRA with the passage as text in the context.

LoRA on q_proj/o_proj of every block (``FullContextLoRA`` of the bAbI full-context control, here over all 28
layers). Prompt: the issue #6 context prompt (text_baseline.py, instruction "relevant"); loss: answer CE on the
answer surface + <|im_end|>.

--mix original:      every batch row is an original passage, scored on its own answer.
--mix counterfactual: a batch is batch_size / 4 passages, each in 4 versions: the original, two same-type swaps
                      and one nonsense swap, each scored on the answer written in its passage. Swaps are drawn on
                      the fly from the training rows (prepare_counterfactual.swap / pick, donors among answers
                      with agreeing type labels), so every epoch sees new ones.
Validation every --val-every steps: answer CE on --val-rows rows of val.jsonl for the original, same-type and
nonsense passages (fixed swaps of the file). Selection: lowest mean CE over the versions trained on.

Usage (repo root):
  PYTHONPATH=src python experiments/issue-24-sidecar-comparison/train_text_lora.py --mix counterfactual \
      --output runs/counterfactual/lora-cf/lora.pt
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from prepare_counterfactual import GROUP_OF_TYPE, answer_span, pick
from text_baseline import prompt, read_jsonl

from memwmlm.models.qwen import QwenChatPromptFormatter
from memwmlm.training.full_context_lora import FullContextLoRA

MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
VERSIONS = ("original", "same_type", "nonsense")


def as_item(row: dict) -> dict:
    return {**row, "span": answer_span(row)}


def target(row: dict, version: str) -> str:
    return row["answer_surface"] if version == "original" else row["counterfactual"][version]["answer_surface"]


def batch_tensors(tok, formatter, rows: list[dict], versions: list[str]):
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    seqs, starts = [], []
    for r, v in zip(rows, versions):
        pre = tok(formatter(prompt(r, v)), add_special_tokens=False).input_ids
        ans = tok(target(r, v), add_special_tokens=False).input_ids
        seqs.append(pre + ans + [eos])
        starts.append(len(pre))
    n = max(map(len, seqs))
    ids = torch.full((len(seqs), n), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    labels = torch.full_like(ids, -100)
    for i, (s, st) in enumerate(zip(seqs, starts)):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
        labels[i, st:len(s)] = ids[i, st:len(s)]
    return ids.cuda(), mask.cuda(), labels.cuda()


def answer_ce(model, tok, formatter, rows, versions, batch_size: int = 32) -> float:
    total, count = 0.0, 0
    with torch.inference_mode():
        for i in range(0, len(rows), batch_size):
            ids, mask, labels = batch_tensors(tok, formatter, rows[i:i + batch_size], versions[i:i + batch_size])
            logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
            loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), labels[:, 1:], reduction="sum",
                                                     ignore_index=-100)
            total += loss.item()
            count += (labels[:, 1:] != -100).sum().item()
    return total / count


def swapped(item: dict, pools: dict, far: dict, rng: random.Random) -> dict | None:
    """One row with fresh same_type (x2) and nonsense swaps, or None if no valid swap was found."""
    out = []
    for kind, pool in (("same_type", pools.get(item["answer_type"], [])), ("same_type", pools.get(item["answer_type"], [])),
                       ("nonsense", far[GROUP_OF_TYPE[item["answer_type"]]])):
        cf = pick(item, pool, rng)
        if cf is None or not cf["valid"]:
            return None
        out.append((kind, {**item, "counterfactual": {kind: cf}}))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mix", choices=["original", "counterfactual"], required=True)
    p.add_argument("--data-dir", type=Path, default=Path("runs/counterfactual/data"))
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32.0)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--layers", type=int, default=28)
    p.add_argument("--from-start", action="store_true", help="adapt the first N blocks instead of the last N")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--val-every", type=int, default=1000)
    p.add_argument("--val-rows", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16,
                                                local_files_only=True).cuda()
    model = FullContextLoRA(base, args.rank, args.alpha, args.dropout, args.layers, args.from_start).cuda()
    formatter = QwenChatPromptFormatter(tok)
    params = model.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    train = [as_item(r) for r in read_jsonl(args.data_dir / "train.jsonl")]
    val = read_jsonl(args.data_dir / "val.jsonl")[: args.val_rows]
    pools, groups = {}, {}
    for it in train:
        if it["type_agree"]:
            pools.setdefault(it["answer_type"], []).append(it)
            groups.setdefault(GROUP_OF_TYPE[it["answer_type"]], []).append(it)
    far = {g: [d for g2, ds in groups.items() if g2 != g for d in ds] for g in groups}
    val_versions = VERSIONS if args.mix == "counterfactual" else ("original",)

    def validate(step: int) -> dict:
        model.train(False)
        row = {"step": step, **{f"val_ce_{v}": round(answer_ce(model, tok, formatter, val, [v] * len(val)), 4)
                                for v in VERSIONS}}
        row["select"] = round(sum(row[f"val_ce_{v}"] for v in val_versions) / len(val_versions), 4)
        model.train(True)
        return row

    args.output.parent.mkdir(parents=True, exist_ok=True)
    log, best = [validate(0)], None
    print(json.dumps({"trainable": sum(p.numel() for p in params), **model.summary(), "args": vars(args)},
                     default=str), flush=True)
    print(json.dumps(log[0]), flush=True)
    model.train(True)
    started, running = time.time(), []
    for step in range(1, args.steps + 1):
        rows, versions = [], []
        if args.mix == "original":
            for it in rng.sample(train, args.batch_size):
                rows.append(it), versions.append("original")
        else:
            while len(rows) < args.batch_size:
                it = rng.choice(train)
                sw = swapped(it, pools, far, rng)
                if sw is None:
                    continue
                rows.append(it), versions.append("original")
                for kind, r in sw:
                    rows.append(r), versions.append(kind)
        ids, mask, labels = batch_tensors(tok, formatter, rows, versions)
        loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, args.clip)
        opt.step()
        running.append((loss.item(), gn.item()))
        if step % 50 == 0:
            a = [sum(x) / len(x) for x in zip(*running)]
            running = []
            print(json.dumps({"step": step, "ce": round(a[0], 4), "grad_norm": round(a[1], 3),
                              "seconds": round(time.time() - started)}), flush=True)
        if step % args.val_every == 0:
            row = validate(step)
            if best is None or row["select"] < best[0]:
                best = (row["select"], step)
                row["selected"] = True
                torch.save({"format": "issue24-text-lora", "model": MODEL, "revision": REVISION,
                            "lora": {"rank": args.rank, "alpha": args.alpha, "dropout": args.dropout,
                                     "layers": args.layers, "from_start": args.from_start},
                            "args": vars(args), "step": step, "adapter_state_dict": model.adapter_state_dict()},
                           args.output)
            log.append(row)
            print(json.dumps(row), flush=True)
    args.output.with_suffix(".log.json").write_text(json.dumps(log, indent=1) + "\n")
    print(json.dumps({"saved": str(args.output), "selected_step": best[1], "select": best[0]}), flush=True)


if __name__ == "__main__":
    main()
