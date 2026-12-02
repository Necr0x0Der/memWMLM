#!/usr/bin/env python3
"""Interference diagnostic of issue #6 (2026-11-26/27), three subcommands (merged 2026-12-02, output unchanged):

  select-ridge OUT_DIR   pick the exact write's lambda from calibration EM (was select_exact_ridge.py)
  self-read --output F   self-read of delta vs exact writes (was diag_exact_write.py)
  one-question ID ...    trace questions through write and read (was diag_one_question.py)

Run from the repo root, e.g. ``python experiments/issue-6-delta-rule-memory/diag_interference.py select-ridge
runs/delta-rule/exact-write``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_banks  # noqa: E402

from memwmlm.models.delta_qwen import DeltaMemoryConfig, DeltaMemoryQwen, dpfp  # noqa: E402
from memwmlm.models.qwen import QwenChatPromptFormatter  # noqa: E402

SELECT_RIDGE_DOC = """Pick lambda of the exact write per key width, write mode and N by calibration memory EM (2026-11-26)."""
SELF_READ_DOC = """Self-read of delta vs exact writes (2026-11-26 interference diagnostic, part 2).

For banks of the first 128 eval passages (N = 1, 4, 16), the state is written exactly as in
``run_banks.py`` (same encoding, key mean, LoRA's per-token beta) and read with each stored token's
own written key: r_t = S^T k_t. Reported per write, mean over layers and KV heads:
  cos   - cosine(r_t, v_t), with the bank's mean value removed from both;
  top1  - share of tokens whose r_t is closest (same centred cosine) to their own v_t among the bank's.
Exact writes use the lambda chosen on calibration for that width, write and N (``diag_interference.py select-ridge``)."""
ONE_QUESTION_DOC = """Trace single questions through the D 128 option-2 memory (V1 LoRA + per-token beta): write or read failure?

Diagnostic (2026-11-27, failure examples). For each question id, with its own passage as an N = 1 memory:

WRITE  per-token beta of the passage tokens (mean over layers x KV heads), and for the answer tokens the
       self-read: is S^T k_answer closest (centred cosine) to v_answer among the passage's values?
       (share of layer x KV-head pairs), for the delta state and the exact (least-squares) state.
READ   the queries Qwen actually uses at the first answer step (recorded during the delta-memory pass).
       Per layer x query head, the answer token's rank among the passage tokens by
         softmax address  q . k  (pre-RoPE, raw keys, Qwen's scaling) -> what attention would pick;
         linear address   q^ . k^ (centred, L2-normalised; what the linear read multiplies by);
         read content     centred cosine of S^T q^ with each token's value (delta and exact states).
       Reported: share of heads where the answer token ranks first, and its mean softmax weight (vs 1/T).
OUTPUT probability of the gold answer's first token and the top-5 next tokens under closed-book (same
       LoRA), delta memory, exact memory and the passage in context."""


# ---------------------------------------------------------------- select-ridge
def main_select_ridge(argv) -> None:
    out = Path(argv[0])
    GRID = ("1e-3", "1e-2", "1e-1", "1", "10")
    choice, scores = {}, {}
    for d, ns in (("d128", (1,)), ("d4096", (1, 4, 16))):
        for w in ("exact", "exact_beta"):
            for n in ns:
                em = {}
                for lam in GRID:
                    rows = [json.loads(x) for x in open(out / f"calib-{d}" / f"memory-{w}-l{lam}-N{n}.jsonl")]
                    em[lam] = round(100 * sum(r["exact_match"] for r in rows) / len(rows), 2)
                scores[f"{d}/{w}/N{n}"] = em
                choice.setdefault(d, {}).setdefault(w, {})[f"N{n}"] = max(em, key=lambda k: (em[k], float(k)))
    print(json.dumps({**choice, "calibration_em": scores}, indent=1))


# ---------------------------------------------------------------- self-read
MODEL, REV = "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
L = Path("runs/delta-rule/lora-banks/1.7b")
CONFIGS = {"d128": (L / "lora-tbeta-none.pt", 0), "d4096": (L / "lora-dtbeta-none.pt", 16)}


@torch.no_grad()
def self_read(memory, tokenizer, passages, args):
    keys, values, mask = run_banks.encode_passages(memory, tokenizer, passages, args)
    hidden = memory.last_hidden if memory.needs_hidden else None
    state = memory.build_state(keys, values, mask, hidden=hidden)
    nu = memory.config.key_expand
    cos, top1 = [], []
    for n, index in enumerate(memory.layer_indices):
        k = keys[n][:, mask].float() - memory.key_mean[index][:, None]
        k = F.normalize(dpfp(k, nu) if nu else k, dim=-1)
        v = values[n][:, mask].float()
        read = k @ state[index]  # [Hkv, T, D]
        mean = v.mean(1, keepdim=True)
        r, vc = F.normalize(read - mean, dim=-1), F.normalize(v - mean, dim=-1)
        cos.append((r * vc).sum(-1).mean().item())
        sim = r @ vc.transpose(-1, -2)  # [Hkv, T, T]
        top1.append((sim.argmax(-1) == torch.arange(sim.shape[-1], device=sim.device)).float().mean().item())
    return sum(cos) / len(cos), sum(top1) / len(top1), int(mask.sum())


def main_self_read(argv) -> None:
    p = argparse.ArgumentParser(description=SELF_READ_DOC)
    p.add_argument("--banks-dir", type=Path, default=Path("runs/delta-rule/banks-v2"))
    p.add_argument("--selected", type=Path, default=Path("runs/delta-rule/exact-write/selected.json"))
    p.add_argument("--passages", type=int, default=128)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)
    args.write_batch_size, args.sink_prefix = 16, True
    lam = json.load(open(args.selected))
    rows = run_banks.read_jsonl(args.banks_dir / "eval.jsonl")[: args.passages]
    calib = run_banks.read_jsonl(args.banks_dir / "calibration.jsonl")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    results = {}
    for name, (lora, nu) in CONFIGS.items():
        model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.bfloat16,
                                                     local_files_only=True).to(args.device).eval()
        memory = DeltaMemoryQwen(model, DeltaMemoryConfig(center_keys=True, key_expand=nu, center_queries=bool(nu)))
        k, _, m = run_banks.encode_passages(memory, tokenizer, [r["passage"] for r in calib[:256]], args)
        memory.calibrate_key_mean(k, m)
        args.lora, args.extra_lora = lora, None
        run_banks._LORAS.clear()
        run_banks._install_lora(model, memory, args)
        for m_ in run_banks._LORAS:
            m_.enabled = False  # written and self-read by frozen Qwen (+ the LoRA's beta)
        for n in (1, 4, 16):
            banks = [rows[i:i + n] for i in range(0, len(rows), n)]
            for write in ("delta", "exact", "exact_beta"):
                memory.config.write = write
                if write != "delta" and f"N{n}" not in lam[name][write]:
                    continue  # D 128 exact writes are evaluated at N = 1 only
                memory.config.exact_ridge = float(lam[name][write][f"N{n}"]) if write != "delta" else 0.0
                out = [self_read(memory, tokenizer, [r["passage"] for r in b], args) for b in banks]
                res = {"cos": sum(o[0] for o in out) / len(out), "top1": sum(o[1] for o in out) / len(out),
                       "tokens": sum(o[2] for o in out) / len(out), "ridge": memory.config.exact_ridge}
                results[f"{name}/N{n}/{write}"] = res
                print(json.dumps({"config": name, "N": n, "write": write, **{k: round(v, 4) for k, v in res.items()}}),
                      flush=True)
        memory.close()
        del model
        torch.cuda.empty_cache()
    args.output.write_text(json.dumps(results, indent=1) + "\n")


# ---------------------------------------------------------------- one-question
LORA = Path("runs/delta-rule/lora-banks/1.7b/lora-tbeta-none.pt")
EXACT_RIDGE = 1.0  # selected on calibration for D 128, exact, N 1 (runs/delta-rule/exact-write/selected.json)


def centred_rank(read, values, target):
    """read [..., D], values [T, D] -> rank (0 = first) of the best target token by centred cosine."""
    mean = values.mean(0)
    sim = F.normalize(read - mean, dim=-1) @ F.normalize(values - mean, dim=-1).T  # [..., T]
    order = sim.argsort(-1, descending=True)
    ranks = torch.stack([(order == t).float().argmax(-1) for t in target], -1).min(-1).values
    return ranks


@torch.no_grad()
def next_token(model, tokenizer, prompt, memory=None, state=None):
    inputs = tokenizer([prompt], return_tensors="pt").to(model.device)
    if memory is not None:
        with memory.reading(state):
            logits = model(**inputs).logits[0, -1].float()
    else:
        logits = model(**inputs).logits[0, -1].float()
    return logits.softmax(-1)


def show(probs, tokenizer, gold_ids):
    top = probs.topk(5)
    tops = ", ".join(f"{tokenizer.decode([i])!r} {p:.2f}" for p, i in zip(top.values.tolist(), top.indices.tolist()))
    g = max(gold_ids, key=lambda i: probs[i].item())
    rank = int((probs > probs[g]).sum())
    return f"gold first token {tokenizer.decode([g])!r}: p {probs[g]:.3f}, rank {rank + 1} | top-5: {tops}"


@torch.no_grad()
def main_one_question(argv) -> None:
    p = argparse.ArgumentParser(description=ONE_QUESTION_DOC)
    p.add_argument("ids", nargs="+")
    p.add_argument("--banks-dir", type=Path, default=Path("runs/delta-rule/banks-v2"))
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)
    args.write_batch_size, args.sink_prefix, args.lora, args.extra_lora = 16, True, LORA, None
    rows = {r["question_id"]: r for r in run_banks.read_jsonl(args.banks_dir / "eval.jsonl")}
    calib = run_banks.read_jsonl(args.banks_dir / "calibration.jsonl")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.bfloat16,
                                                 local_files_only=True).to(args.device).eval()
    formatter = QwenChatPromptFormatter(tokenizer)
    memory = DeltaMemoryQwen(model, DeltaMemoryConfig(center_keys=True))
    k, _, m = run_banks.encode_passages(memory, tokenizer, [r["passage"] for r in calib[:256]], args)
    memory.calibrate_key_mean(k, m)
    run_banks._LORAS.clear()
    run_banks._install_lora(model, memory, args)

    recorded = {}
    original_read = memory._read

    def recording_read(index, q_pre):
        recorded[index] = q_pre[0, :, -1].float()  # [H, D], last prompt position = first answer step
        return original_read(index, q_pre)

    for qid in args.ids:
        row = rows[qid]
        passage, (s, e) = row["passage"], row["answer_span"]
        print(f"\n=== {qid}: {row['question']}\npassage: {passage}\nanswer in passage: {passage[s:e]!r}")
        offsets = tokenizer(passage, return_offsets_mapping=True)["offset_mapping"]
        target = [i for i, (a, b) in enumerate(offsets) if a < e and b > s]

        # ---- write side (frozen Qwen + the LoRA's beta, as in run_banks.build_state)
        for lora in run_banks._LORAS:
            lora.enabled = False
        keys, values, mask = run_banks.encode_passages(memory, tokenizer, [passage], args)
        hidden = memory.last_hidden
        for lora in run_banks._LORAS:
            lora.enabled = True
        T = int(mask.sum())
        assert T == len(offsets), (T, len(offsets))
        ids = tokenizer(passage)["input_ids"]
        beta = memory.beta_proj(hidden[:, mask]).float()  # [L, Hkv, T]
        mean_beta = beta.mean((0, 1))
        print("beta per token (mean over layers x KV heads; * = answer):")
        print("  " + " ".join(f"{tokenizer.decode([t]).strip() or '_'}{'*' if i in target else ''}:{b:.2f}"
                             for i, (t, b) in enumerate(zip(ids, mean_beta.tolist()))))
        ta = torch.tensor(target, device=beta.device)
        print(f"  answer tokens: mean beta {beta[:, :, ta].mean():.2f}; share of layer x head with beta > 0.5: "
              f"{(beta[:, :, ta] > 0.5).float().mean():.2f} (all tokens: {(beta > 0.5).float().mean():.2f})")

        states = {}
        for write, ridge in (("delta", 0.0), ("exact", EXACT_RIDGE)):
            memory.config.write, memory.config.exact_ridge = write, ridge
            states[write] = run_banks.build_state(memory, tokenizer, [passage], args)
        memory.config.write = "delta"

        kc = {}  # centred, normalised written keys per layer [Hkv, T, D]
        for n, index in enumerate(memory.layer_indices):
            kc[index] = F.normalize(keys[n][:, mask].float() - memory.key_mean[index][:, None], dim=-1)
        for write, state in states.items():
            first = []
            for n, index in enumerate(memory.layer_indices):
                v = values[n][:, mask].float()
                for h in range(memory.num_kv_heads):
                    read = kc[index][h, target] @ state[index][h]  # [A, D]
                    first.append(float((centred_rank(read, v[h], target) == 0).any()))
            print(f"  self-read, {write:5s}: answer token reads back as itself in {sum(first) / len(first):.0%} "
                  f"of layer x KV-head pairs")

        # ---- read side: queries at the first answer step, recorded during the delta-memory pass
        closed = formatter(run_banks.render_closed(row["question"]))
        memory._read = recording_read
        p_delta = next_token(model, tokenizer, closed, memory, states["delta"])
        memory._read = original_read
        soft_top, soft_w, lin_top, cont = [], [], [], {"delta": [], "exact": []}
        for n, index in enumerate(memory.layer_indices):
            attn = model.model.layers[index].self_attn
            q = recorded[index]  # [H, D] pre-RoPE, after q_norm (LoRA on)
            qn = F.normalize(q, dim=-1)
            raw = keys[n][:, mask].float()  # [Hkv, T, D]
            v = values[n][:, mask].float()
            for h in range(memory.num_heads):
                g = h // memory.groups
                w = (raw[g] @ q[h] * attn.scaling).softmax(-1)
                soft_top.append(float(w.argmax().item() in target))
                soft_w.append(w[ta].sum().item())
                lin_top.append(float((kc[index][g] @ qn[h]).argmax().item() in target))
                for write in cont:
                    r = qn[h] @ states[write][index][g]
                    cont[write].append(float(centred_rank(r[None], v[g], target)[0].item() == 0))
        H = len(soft_top)
        print(f"read at the first answer step ({len(memory.layer_indices)} layers x {memory.num_heads} heads, "
              f"T = {T} tokens, chance top-1 {len(target) / T:.0%}):")
        print(f"  softmax address picks the answer token first in {sum(soft_top) / H:.0%} of heads; "
              f"mean softmax weight on it {sum(soft_w) / H:.2f} (uniform {len(target) / T:.2f})")
        print(f"  linear address (centred, normalised) picks it first in {sum(lin_top) / H:.0%} of heads")
        for write, c in cont.items():
            print(f"  linear read content closest to the answer's value: {write} {sum(c) / H:.0%} of heads")

        # ---- output: the gold answer's first token
        gold_ids = sorted({tokenizer(form)["input_ids"][0] for a in [passage[s:e]] + row["aliases"][:5]
                           for form in (a, a.capitalize(), " " + a)})
        print("first answer token:")
        print("  closed-book (LoRA):  " + show(next_token(model, tokenizer, closed), tokenizer, gold_ids))
        print("  delta memory:        " + show(p_delta, tokenizer, gold_ids))
        print("  exact memory:        " + show(next_token(model, tokenizer, closed, memory, states["exact"]),
                                             tokenizer, gold_ids))
        ctx = formatter(run_banks.render_context(row["question"], [passage]))
        print("  passage in context:  " + show(next_token(model, tokenizer, ctx), tokenizer, gold_ids))

        # ---- the whole answer, teacher-forced: probability of each gold token given the previous ones
        print("whole answer, token by token (teacher-forced; best of the passage / capitalised surface):")
        for name, prompt, state in (("closed-book", closed, None), ("delta memory", closed, states["delta"]),
                                    ("exact memory", closed, states["exact"]), ("in context", ctx, None)):
            best = None
            for surface in (passage[s:e], passage[s:e].capitalize()):
                gold = tokenizer(surface)["input_ids"]
                inputs = tokenizer([prompt + surface], return_tensors="pt").to(model.device)
                if state is not None:
                    with memory.reading(state):
                        logits = model(**inputs).logits[0].float()
                else:
                    logits = model(**inputs).logits[0].float()
                n = len(gold)
                probs = logits[-n - 1:-1].softmax(-1)[torch.arange(n), torch.tensor(gold, device=logits.device)]
                if best is None or probs.prod() > best[1].prod():
                    best = (gold, probs)
            print(f"  {name:13s} " + " ".join(f"{tokenizer.decode([t])!r} {p:.2f}" for t, p in zip(*best))
                  + f" | whole answer {best[1].prod():.3f}")
    memory.close()


COMMANDS = {"select-ridge": main_select_ridge, "self-read": main_self_read, "one-question": main_one_question}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(__doc__)
    COMMANDS[sys.argv[1]](sys.argv[2:])
