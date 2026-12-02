#!/usr/bin/env python3
"""Train Variant R (README amendment 2026-11-30): a separate reader network over the V1 memory, on SQuAD only.

Memory = V1 delta-rule state written by frozen Qwen3-1.7B (centred keys, D 128, all layers) with a per-token
beta (``TokenBeta``) trained jointly. Reader = :class:`memwmlm.models.delta_reader.DeltaReader` after every
decoder layer; Qwen frozen, no LoRA, attention does not read the memory. Each step: banks of N SQuAD passages
(N in {1, 4, 16, 64}), 8 closed-book prompts + gold answers; loss = CE with the right memory + max(0, margin -
(CE with a memory of N other passages - CE right)). Checkpoint = lowest mean val CE_right among validations
with mean (CE_wrong - CE_right) > 0. No TriviaQA data is used for training, calibration or selection.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_banks import encode_passages, read_jsonl, render_closed  # noqa: E402

from memwmlm.models.delta_qwen import DeltaMemoryConfig, DeltaMemoryQwen, TokenBeta  # noqa: E402
from memwmlm.models.delta_reader import DeltaReader, ReaderQwen  # noqa: E402
from memwmlm.models.qwen import QwenChatPromptFormatter  # noqa: E402


class Trainer:
    def __init__(self, model, memory, attached, tokenizer, args):
        self.model, self.m, self.r, self.tok, self.args = model, memory, attached, tokenizer, args
        self.fmt = QwenChatPromptFormatter(tokenizer)
        self.end = tokenizer.convert_tokens_to_ids("<|im_end|>")

    def states(self, banks):
        out = []
        for bank in banks:
            with torch.no_grad():
                k, v, mask = encode_passages(self.m, self.tok, [r["passage"] for r in bank], self.args)
            out.append(self.m.build_state(k, v, mask, hidden=self.m.last_hidden))  # differentiable in beta
        return {layer: torch.stack([s[layer] for s in out]) for layer in out[0]}

    def loss(self, prompt_rows, state):
        ids, labels = [], []
        for r in prompt_rows:
            prompt = self.tok(self.fmt(render_closed(r["question"])))["input_ids"]
            answer = self.tok(r["answer_surface"], add_special_tokens=False)["input_ids"] + [self.end]
            ids.append(prompt + answer)
            labels.append([-100] * len(prompt) + answer)
        width, pad, dev = max(map(len, ids)), self.tok.pad_token_id, self.args.device
        input_ids = torch.tensor([x + [pad] * (width - len(x)) for x in ids], device=dev)
        label_ids = torch.tensor([x + [-100] * (width - len(x)) for x in labels], device=dev)
        attention = torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x in ids], device=dev)
        with self.r.reading(state):
            hidden = self.model.model(input_ids=input_ids, attention_mask=attention, use_cache=False).last_hidden_state
        targets = label_ids[:, 1:]
        keep = targets != -100
        logits = self.model.lm_head(hidden[:, :-1][keep])
        return nn.functional.cross_entropy(logits.float(), targets[keep])

    def episode(self, rows, n, rng):
        """8 prompts reading their own bank, and the same prompts reading banks of N other passages."""

        n_banks = max(1, self.args.prompts // n)
        picked = rng.sample(rows, n_banks * n)
        banks = [picked[b * n:(b + 1) * n] for b in range(n_banks)]
        per_bank = self.args.prompts // n_banks
        prompt_rows, owner = [], []
        for b, bank in enumerate(banks):
            for r in bank[:per_bank]:
                prompt_rows.append(r)
                owner.append(b)
        used = {r["question_id"] for r in picked}
        others = rng.sample([r for r in rows if r["question_id"] not in used], n_banks * n)
        wrong = [others[b * n:(b + 1) * n] for b in range(n_banks)]
        index = torch.tensor(owner, device=self.args.device)
        right_state, wrong_state = self.states(banks), self.states(wrong)
        return (prompt_rows, {k: s[index] for k, s in right_state.items()},
                {k: s[index] for k, s in wrong_state.items()})


@torch.no_grad()
def input_stats(model, attached, memory, tokenizer, rows, args):
    """Per-layer mean / std of decoder-layer outputs over SQuAD passages and closed-book prompts."""

    fmt = QwenChatPromptFormatter(tokenizer)
    attached.capture = {}
    encode_passages(memory, tokenizer, [r["passage"] for r in rows], args)  # passages (sink, as written)
    tokenizer.padding_side = "right"
    batch = tokenizer([fmt(render_closed(r["question"])) for r in rows], padding=True, return_tensors="pt").to(args.device)
    model.model(**batch, use_cache=False)
    captured, attached.capture = attached.capture, None
    means, stds = [], []
    for index in attached.reader.layer_indices:
        x = torch.cat([h.float().reshape(-1, h.shape[-1]) for h in captured[index]])
        means.append(x.mean(0))
        stds.append(x.std(0))
    return torch.stack(means), torch.stack(stds)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("runs/delta-rule/squad"))
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    p.add_argument("--sizes", default="1,4,16,64")
    p.add_argument("--prompts", type=int, default=8)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-beta", type=float, default=1e-2)
    p.add_argument("--beta-init", type=float, default=0.95)
    p.add_argument("--margin", type=float, default=0.5)
    p.add_argument("--val-rows", type=int, default=256)
    p.add_argument("--val-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.write_batch_size, args.sink_prefix = 64, True
    torch.backends.cuda.matmul.allow_tf32 = False
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16,
                                                 local_files_only=True).to(args.device).eval()
    memory = DeltaMemoryQwen(model, DeltaMemoryConfig(beta=1.0, alpha=1.0, gate=0.0, center_keys=True))
    train = read_jsonl(args.data / "train.jsonl")
    val = read_jsonl(args.data / "val.jsonl")
    rng = random.Random(args.seed)
    rng.shuffle(train)
    random.Random(1).shuffle(val)
    val = val[: args.val_rows]
    k, _, m = encode_passages(memory, tokenizer, [r["passage"] for r in train[:256]], args)
    memory.calibrate_key_mean(k, m)
    del k
    memory.beta_proj = TokenBeta(len(memory.layer_indices), memory.num_kv_heads, model.config.hidden_size,
                                 args.beta_init).to(args.device)
    reader = DeltaReader(memory.layer_indices, model.config.hidden_size, memory.num_kv_heads, memory.head_dim,
                         args.rank).to(args.device)
    attached = ReaderQwen(model, reader)
    reader.set_input_stats(*input_stats(model, attached, memory, tokenizer, train[256:384], args))
    train = train[384:]  # rows used for statistics are not trained on
    trainer = Trainer(model, memory, attached, tokenizer, args)
    sizes = [int(x) for x in args.sizes.split(",")]
    val_specs = [(n, 1000 + i) for i, n in enumerate(n for n in sizes for _ in range(4))]
    print(json.dumps({"train_rows": len(train), "val_rows": len(val), "reader_params": sum(p_.numel() for p_ in reader.parameters()),
                      "beta_params": sum(p_.numel() for p_ in memory.beta_proj.parameters())}), flush=True)
    opt = torch.optim.AdamW([{"params": reader.parameters(), "lr": args.lr},
                             {"params": memory.beta_proj.parameters(), "lr": args.lr_beta}], weight_decay=0.0)
    log, best = [], None

    def snapshot(step):
        return {"step": step, "reader": copy.deepcopy({k_: v_.detach().cpu() for k_, v_ in reader.state_dict().items()}),
                "token_beta": {k_: v_.detach().cpu() for k_, v_ in memory.beta_proj.state_dict().items()}}

    def validate(step):
        nonlocal best
        right, wrong = {n: [] for n in sizes}, {n: [] for n in sizes}
        with torch.no_grad():
            for n, seed in val_specs:  # same banks every time
                pr, rs, ws = trainer.episode(val, n, random.Random(seed))
                right[n].append(trainer.loss(pr, rs).item())
                wrong[n].append(trainer.loss(pr, ws).item())
            encode_passages(memory, tokenizer, [r["passage"] for r in val[:4]], args)
            b = memory.beta_proj(memory.last_hidden)
        mean = lambda d: sum(sum(v) / len(v) for v in d.values()) / len(d)  # noqa: E731
        row = {"step": step, **{f"val_N{n}": round(sum(v) / len(v), 4) for n, v in right.items()},
               **{f"wrong_N{n}": round(sum(v) / len(v), 4) for n, v in wrong.items()},
               "val_mean": round(mean(right), 4), "gap_mean": round(mean(wrong) - mean(right), 4),
               "beta_mean": round(b.mean().item(), 4),
               "beta_p10": round(b.flatten().kthvalue(max(1, b.numel() // 10)).values.item(), 4)}
        if step > 0 and row["gap_mean"] > 0 and (best is None or row["val_mean"] < best[0]):
            best = (row["val_mean"], snapshot(step))
            row["selected"] = True
        print(json.dumps(row), flush=True)
        log.append(row)

    validate(0)
    started, running = time.time(), []
    for step in range(1, args.steps + 1):
        n = rng.choice(sizes)
        prompt_rows, right_state, wrong_state = trainer.episode(train, n, rng)
        ce_right = trainer.loss(prompt_rows, right_state)
        ce_wrong = trainer.loss(prompt_rows, wrong_state)
        loss = ce_right + torch.relu(args.margin - (ce_wrong - ce_right))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        running.append((ce_right.item(), ce_wrong.item()))
        if step % 50 == 0:
            print(json.dumps({"step": step, "N_last": n, "ce_right": round(sum(x[0] for x in running) / len(running), 4),
                              "ce_wrong": round(sum(x[1] for x in running) / len(running), 4),
                              "seconds": round(time.time() - started)}), flush=True)
            running = []
        if step % args.val_every == 0 or step == args.steps:
            validate(step)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if best is None:
        print(json.dumps({"warning": "no validation with a positive right/wrong gap; saving the last step"}))
        best = (None, snapshot(args.steps))
    torch.save({**best[1], "rank": args.rank, "layer_indices": list(memory.layer_indices),
                "key_mean": {i: v_.cpu() for i, v_ in memory.key_mean.items()},
                "args": {k_: str(v_) for k_, v_ in vars(args).items()}}, args.output)
    args.output.with_suffix(".log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
