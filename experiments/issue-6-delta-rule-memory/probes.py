#!/usr/bin/env python3
"""Issue #6 probes: head retrieval, state fidelity (Variant 1) and the Variant 2 right-vs-wrong-memory probe.

Usage (from the repo root): python experiments/issue-6-delta-rule-memory/probes.py <subcommand> [args]

  head-retrieval     former probe_head_retrieval.py
  state-fidelity     former probe_state_fidelity.py
  v2                 former probe_v2.py

Merged 2026-12-02 from one script per subcommand; each script's code is unchanged inside its ``tool_*`` function,
and ``<subcommand> --help`` shows its original description.
"""

from __future__ import annotations

import sys

DOCS = {
    'head-retrieval': """Diagnostic for Variant 1: can frozen Qwen heads *address* the right passage?

For banks of N calibration passages, each passage is encoded independently and
its pre-RoPE, ``k_norm``-ed, L2-normalised keys are captured per layer/KV head.
Each question is rendered with the closed-book prompt and its pre-RoPE queries
are captured. A passage's score under head (l, h) is the maximum cosine
similarity between any query token and any of its key tokens (``maxsim``), or
that of the final prompt token only (``last``). Top-1 retrieval accuracy of the
question's own passage is reported per head, with BM25 and chance (1/N) as
references.

This measures content addressing only; it does not test the linear delta-rule
readout or answer generation. Uses the calibration (train) split only.
""",
    'state-fidelity': """Diagnostic for Variant 1: how much does a 128x128 head state retain?

Writes N calibration passages (pre-RoPE ``k_norm`` keys, L2-normalised) into the
per-layer/KV-head state with the delta or Hebbian rule, then reads with the
*stored keys themselves* and reports the mean cosine similarity between read-out
and stored value (self-retrieval fidelity), plus the number of written tokens.
A content-addressable memory that cannot return values for its own keys cannot
answer questions from them. Calibration (train) split only.
""",
    'v2': """Diagnose a trained Variant 2 interface on WikiText validation cloze.

For bank sizes N, writes N validation sentences and asks queries about them,
reporting teacher-forced loss and greedy EM for: the real state, a state of N
*other* validation sentences (wrong memory), and S = 0 (closed-book). Separates
"retrieval works but capacity runs out" from "the read is a generic bias".
""",
}

def tool_head_retrieval(run: bool = False) -> dict:
    """Former ``probe_head_retrieval.py`` (code unchanged; run=True runs its main)."""
    __doc__ = DOCS['head-retrieval']  # noqa: F841 (the script's own docstring, used by its argparse)
    import argparse
    import json
    import sys
    from pathlib import Path

    import torch
    from torch.nn import functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    HERE = Path(__file__).resolve().parent
    sys.path.insert(0, str(HERE))
    from run_banks import BM25, read_jsonl, render_closed  # noqa: E402

    from memwmlm.models.delta_qwen import DeltaMemoryConfig, DeltaMemoryQwen
    from memwmlm.models.qwen import QwenChatPromptFormatter

    
    @torch.no_grad()
    def capture(memory, tokenizer, texts, device, queries=False):
        """Return per-text lists of [L, H, T, D] (keys if not queries) with pads/first token removed."""

        out = []
        memory.capture_queries = queries
        for start in range(0, len(texts), 32):
            chunk = texts[start : start + 32]
            tokenizer.padding_side = "right"
            batch = tokenizer(chunk, padding=True, return_tensors="pt").to(device)
            with memory.capturing() as caps:
                memory.qwen(**batch, use_cache=False)
            stack = torch.stack([torch.cat(caps[i].queries if queries else caps[i].keys) for i in memory.layer_indices])
            for b in range(len(chunk)):
                length = int(batch["attention_mask"][b].sum())
                out.append(F.normalize(stack[:, b, :, 1:length].float(), dim=-1))
        memory.capture_queries = False
        return out

    
    def main() -> None:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("--banks-dir", type=Path, required=True)
        p.add_argument("--ladder", default="16,64,256")
        p.add_argument("--questions", type=int, default=256)
        p.add_argument("--model", default="Qwen/Qwen3-1.7B")
        p.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--device", default="cuda")
        args = p.parse_args()

        rows = read_jsonl(args.banks_dir / "calibration.jsonl")[: args.questions]
        tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, revision=args.revision, dtype=torch.bfloat16, local_files_only=True
        ).to(args.device).eval()
        memory = DeltaMemoryQwen(model, DeltaMemoryConfig())
        formatter = QwenChatPromptFormatter(tokenizer)

        keys = capture(memory, tokenizer, [r["passage"] for r in rows], args.device)
        queries = capture(memory, tokenizer, [formatter(render_closed(r["question"])) for r in rows],
                          args.device, queries=True)
        groups = memory.groups
        L, H = queries[0].shape[:2]

        report = {"questions": len(rows), "layers": L, "query_heads": H, "rungs": {}}
        for n in (int(x) for x in args.ladder.split(",")):
            if len(rows) % n:
                continue
            hits = {"maxsim": torch.zeros(L, H), "last": torch.zeros(L, H)}
            bm25_hits = 0
            for start in range(0, len(rows), n):
                bank = list(range(start, start + n))
                bm25 = BM25([rows[i]["passage"] for i in bank])
                for local, qi in enumerate(bank):
                    bm25_hits += int(bm25.top(rows[qi]["question"], 1)[0] == local)
                    q = queries[qi].to(args.device)  # [L, H, Tq, D]
                    scores_max, scores_last = [], []
                    for pi in bank:
                        k = keys[pi].repeat_interleave(groups, dim=1).to(args.device)  # [L, H, Tp, D]
                        sim = torch.einsum("lhqd,lhkd->lhqk", q, k)
                        scores_max.append(sim.amax(dim=(2, 3)))
                        scores_last.append(sim[:, :, -1, :].amax(dim=-1))
                    hits["maxsim"] += (torch.stack(scores_max).argmax(0) == local).float().cpu()
                    hits["last"] += (torch.stack(scores_last).argmax(0) == local).float().cpu()
            rung = {"chance": 1 / n, "bm25_top1": bm25_hits / len(rows)}
            for name, h in hits.items():
                acc = h / len(rows)
                flat = acc.flatten()
                best = flat.topk(5)
                rung[name] = {
                    "median_head": float(flat.median()),
                    "mean_head": float(flat.mean()),
                    "best5": [{"layer": int(i // H), "head": int(i % H), "top1": float(v)}
                              for v, i in zip(best.values, best.indices)],
                    "per_layer_best": [float(acc[l].max()) for l in range(L)],
                    "per_head": acc.tolist(),  # [layer][query_head]
                }
            report["rungs"][str(n)] = rung
            print(json.dumps({"N": n, "chance": rung["chance"], "bm25": rung["bm25_top1"],
                              "maxsim_best": rung["maxsim"]["best5"][0], "last_best": rung["last"]["best5"][0],
                              "maxsim_median": rung["maxsim"]["median_head"]}), flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    if run:
        main()
    return locals()


def tool_state_fidelity(run: bool = False) -> dict:
    """Former ``probe_state_fidelity.py`` (code unchanged; run=True runs its main)."""
    __doc__ = DOCS['state-fidelity']  # noqa: F841 (the script's own docstring, used by its argparse)
    import argparse
    import json
    import sys
    from pathlib import Path

    import torch
    from torch.nn import functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    HERE = Path(__file__).resolve().parent
    sys.path.insert(0, str(HERE))
    from run_banks import encode_passages, read_jsonl  # noqa: E402

    from memwmlm.memory import delta_rule
    from memwmlm.models.delta_qwen import DeltaMemoryConfig, DeltaMemoryQwen

    
    def main() -> None:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("--banks-dir", type=Path, required=True)
        p.add_argument("--ladder", default="1,4,16,64,256")
        p.add_argument("--model", default="Qwen/Qwen3-1.7B")
        p.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--device", default="cuda")
        p.add_argument("--write-batch-size", type=int, default=64)
        p.add_argument("--center-keys", action="store_true", help="subtract the bank's mean key before normalising")
        args = p.parse_args()

        rows = read_jsonl(args.banks_dir / "calibration.jsonl")
        tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, revision=args.revision, dtype=torch.bfloat16, local_files_only=True
        ).to(args.device).eval()
        memory = DeltaMemoryQwen(model, DeltaMemoryConfig())

        report = []
        for n in (int(x) for x in args.ladder.split(",")):
            keys, values, _ = encode_passages(memory, tokenizer, [r["passage"] for r in rows[:n]], args)
            # Control: passages never written into the state (rows after the last bank).
            h_keys, h_values, _ = encode_passages(memory, tokenizer, [r["passage"] for r in rows[-16:]], args)
            keys, h_keys = keys.float(), h_keys.float()
            if args.center_keys:
                key_mean = keys.mean(dim=2, keepdim=True)
                keys, h_keys = keys - key_mean, h_keys - key_mean
            keys, h_keys = F.normalize(keys, dim=-1), F.normalize(h_keys, dim=-1)
            values, h_values = values.float(), h_values.float()
            value_mean = values.mean(dim=2, keepdim=True)
            # mean pairwise |cos| between distinct stored keys (key collision level)
            sample = keys[:, :, : min(keys.shape[2], 512)]
            gram = torch.einsum("lhtd,lhsd->lhts", sample, sample).abs()
            t = sample.shape[2]
            off_diag = (gram.sum((-1, -2)) - t) / max(t * (t - 1), 1)
            entry = {"center_keys": args.center_keys, "N": n, "written_tokens": int(keys.shape[2]), "mean_abs_key_cos": float(off_diag.mean())}
            for rule in ("delta", "hebbian"):
                state0 = delta_rule.empty_state(keys.shape[:2], keys.shape[-1], values.shape[-1], device=keys.device)
                if rule == "hebbian":
                    state = torch.einsum("lhtk,lhtv->lhkv", keys, values)
                else:
                    state = delta_rule.write(state0, keys, values, rule="delta")
                read = delta_rule.read(state, keys)
                # value-mean-removed cosine: specific content, not the shared component
                cos = F.cosine_similarity(read - value_mean, values - value_mean, dim=-1)  # [L, H, T]
                raw_cos = F.cosine_similarity(read, values, dim=-1)
                per_layer = cos.mean(dim=(1, 2))
                h_read = delta_rule.read(state, h_keys)
                h_cos = F.cosine_similarity(h_read - value_mean, h_values - value_mean, dim=-1)
                entry[rule] = {
                    "mean_cos_centered": float(cos.mean()),
                    "mean_cos_raw": float(raw_cos.mean()),
                    "unwritten_mean_cos_centered": float(h_cos.mean()),
                    "written_minus_unwritten_best_layer": float((cos.mean(dim=(1, 2)) - h_cos.mean(dim=(1, 2))).max()),
                    "first_passage_mean_cos": float(cos[:, :, : max(1, keys.shape[2] // n)].mean()),
                    "last_passage_mean_cos": float(cos[:, :, -max(1, keys.shape[2] // n):].mean()),
                    "best_layer": int(per_layer.argmax()),
                    "best_layer_cos": float(per_layer.max()),
                }
            report.append(entry)
            print(json.dumps(entry), flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    if run:
        main()
    return locals()


def tool_v2(run: bool = False) -> dict:
    """Former ``probe_v2.py`` (code unchanged; run=True runs its main)."""
    __doc__ = DOCS['v2']  # noqa: F841 (the script's own docstring, used by its argparse)
    import argparse
    import json
    import random
    import sys
    from pathlib import Path

    import torch

    HERE = Path(__file__).resolve().parent
    sys.path.insert(0, str(HERE))
    from run_banks import read_jsonl, render_closed  # noqa: E402
    from train_v2 import cache_dir_for, ClozeFormatter, HiddenCache, cloze_question, load_shots, batch_loss, cloze_em, generate, load_model  # noqa: E402

    from memwmlm.models.delta_interface import DeltaInterface, InterfaceQwen
    from memwmlm.models.qwen import QwenChatPromptFormatter

    
    def main() -> None:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("--checkpoint", type=Path, required=True)
        p.add_argument("--sizes", default="1,8,64,512,2048")
        p.add_argument("--queries", type=int, default=256)
        p.add_argument("--device", default="cuda")
        args = p.parse_args()
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        targs = argparse.Namespace(**ckpt["args"])
        targs.device = args.device
        tokenizer, model = load_model(targs)
        formatter = QwenChatPromptFormatter(tokenizer)
        interface = DeltaInterface(model.config.hidden_size, targs.width,
                                   shift_values=getattr(targs, "shift_values", False),
                                   bias_state=getattr(targs, "bias_state", False)).to(args.device)
        interface.load_state_dict(ckpt["interface"])
        interface.eval()
        wrapped = InterfaceQwen(model, interface, targs.layer)
        data = Path(targs.data)
        val = read_jsonl(data / "val.jsonl")
        formatter = ClozeFormatter(tokenizer, load_shots(data, int(getattr(targs, "fewshot", 0))))
        if getattr(targs, "full_cloze", False):
            for r in val:
                r["cloze"] = r["passage"].replace(r["answer"], "___", 1)
        cache = HiddenCache(cache_dir_for(data, targs.layer, targs.model, targs.revision), "val", model.config.hidden_size)
        rng = random.Random(3)
        results = []
        for n in (int(x) for x in args.sizes.split(",")):
            # queries spread over several banks so small N still gets `queries` questions
            perm = list(range(len(val)))
            rng.shuffle(perm)
            asked_rows, losses = {"real": [], "wrong": [], "null": []}, {"real": [], "wrong": [], "null": []}
            preds = {"real": [], "wrong": [], "null": []}
            answers, start = [], 0
            while len(answers) < args.queries and start + 2 * n <= len(perm):
                bank, other = perm[start : start + n], perm[start + n : start + 2 * n]
                start += 2 * n
                q = rng.sample(bank, min(n, args.queries - len(answers), 64))
                prompts = [cloze_question(val[i]["cloze"]) for i in q]
                ans = [val[i]["answer"] for i in q]
                with torch.no_grad():
                    states = {"real": interface.write(cache.tokens(bank, args.device), chunk_size=1024,
                                                      lengths=cache.lengths(bank)),
                              "wrong": interface.write(cache.tokens(other, args.device), chunk_size=1024,
                                                       lengths=cache.lengths(other)),
                              "null": None}
                    for k, s in states.items():
                        losses[k].append(batch_loss(model, wrapped, tokenizer, formatter, prompts, ans, s,
                                                    args.device).item() * len(q))
                        preds[k] += generate(model, wrapped, tokenizer, [formatter(x) for x in prompts], s, args.device)
                answers += ans
            row = {"N": n, "queries": len(answers)}
            for k in ("real", "wrong", "null"):
                row[f"{k}_loss"] = round(sum(losses[k]) / len(answers), 3)
                row[f"{k}_em"] = round(cloze_em(preds[k], answers), 2)
            print(json.dumps(row), flush=True)
            results.append(row)
        (args.checkpoint.parent / "probe_v2.json").write_text(json.dumps(results, indent=2) + "\n")
    if run:
        main()
    return locals()

COMMANDS = {"head-retrieval": tool_head_retrieval, "state-fidelity": tool_state_fidelity, "v2": tool_v2}


def dispatch() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(__doc__)
    sub = sys.argv[1]
    sys.argv = [f"probes.py {sub}"] + sys.argv[2:]
    COMMANDS[sub](run=True)


if __name__ == "__main__":
    dispatch()
