#!/usr/bin/env python3
"""Issue #6 sanity checks of the frozen Variant 1 memory (2026-11-19/20).

Usage (from the repo root): python experiments/issue-6-delta-rule-memory/sanity.py <subcommand> [args]

  kv                 former sanity_kv.py
  inject             former sanity_inject.py
  cloze              former sanity_cloze.py
  selfread           former sanity_selfread.py

Merged 2026-12-02 from one script per subcommand; each script's code is unchanged inside its ``tool_*`` function,
and ``<subcommand> --help`` shows its original description.
"""

from __future__ import annotations

import sys

DOCS = {
    'kv': """Sanity check: can the delta-rule memory store key->value pairs and return
the right value when read with a key?

Part 1 (synthetic, no LLM): N random (key, value) pairs, d_k = d_v = 128,
written with the same code as the experiments (``write_chunked`` for delta,
outer-product sum for Hebbian), read with the same keys. Keys are iid random,
or correlated (shared direction, like LLM keys), optionally centred and
DPFP-expanded (D = 256 nu). Metric: top-1 = the read-out's nearest stored value
(cosine) is the right one.

Part 2 (real facts): N TriviaQA facts from the training split. Key = frozen
Qwen hidden state (mean over tokens at ``--layer``, first/sink token excluded) of the *question* (exact
lookup) or of the *passage* (the issue-#6 setting: passage written, question
asks). Value = Qwen input embedding of the answer (mean over its tokens).
Keys are standardised per dimension with the written bank's mean and std, then
L2-normalised, optionally DPFP. Read
with the question's key; top-1 = nearest stored answer value is the gold
answer string. Chance = 1/N.
""",
    'inject': """Sanity check, step 2: does frozen Qwen answer from what the memory returns?

N TriviaQA training facts are written into one delta-rule state (``D`` x
``slots * d_model``). Key = standardised, mean-pooled Qwen hidden state of the
question (or of the passage, the issue-#6 setting) at ``--layer`` (sink token
excluded), DPFP-expanded. Value = the input embeddings of the answer's tokens
(``" " + answer``), up to ``--slots`` tokens, zero-padded. A read with the
question key returns ``slots`` vectors; slots whose norm is below half the
mean token-embedding norm are dropped (end of answer). The kept vectors are put
into Qwen's input as soft tokens after "Memory:" and Qwen answers greedily.

Conditions (EM % on ``--eval`` questions of the bank):
  closed_book       plain closed-book prompt (no memory line)
  text_hint         the gold answer typed as text after "Memory:" (upper bound)
  oracle_soft       the exact stored embeddings as soft tokens (= text_hint if
                    the soft-token path is right)
  mem_soft_q        memory read, question keys written
  mem_snap_q        same read, each slot snapped to its nearest vocabulary token
                    and inserted as text
  mem_soft_p / mem_snap_p   passage keys written, question keys read
  shuffled_soft_q   values permuted across facts before writing: "follow" =
                    Qwen gives the answer that was written under its key
""",
    'cloze': """Sanity check 5: does memory help when it is read with the *same passage*?

Memory is filled exactly as in ``run_banks.py`` (banks of N passages, frozen
Qwen3, sink prefix). At test time Qwen does not get the question: it gets the
question's own passage cut right before the answer (``<|endoftext|>`` + the
passage text up to ``answer_span[0]``, the same tokens and sink as when it was
written) and continues it greedily. The answer is not in the prompt; it exists
only in memory. Hit = the normalised continuation starts with the gold answer
(any alias or the passage surface). Items whose prefix has < 3 words are
skipped (the answer starts the passage); banks still contain every passage.

Conditions: none (prefix only, no memory), memory (bank incl. the passage),
shuffled (N calibration passages), counterfactual (the bank's answer-swapped
passages; follow = continuation starts with the swapped answer), oracle (the
full passage in context before the prefix: copy upper bound).

Linear configs choose the gate per N on the calibration split (memory −
shuffled, ties -> smaller, gates where both are < 1% skipped). Config K is the
uncompressed softmax memory (upper-bound test, top-k 4), no gate.
""",
    'selfread': """Sanity check 3: does the real Variant 1 memory return a stored value when
read with that token's own key?

The memory is filled exactly as in ``run_banks.py`` (frozen Qwen3, every
layer and KV head, sink prefix, centred keys and the chosen config). It is then
read through the model's own read path (``DeltaMemoryQwen._read``, gate 1),
with the *keys* of the written passages used as queries: no question, no
matching problem, only the memory's own storage.

Per head and token: ``cos`` = cosine(read-out, stored value), both centred with
the bank's mean value (raw values share a large common direction); ``top1`` =
the stored token whose value is nearest to the read-out is the right token
(chance 1 / stored tokens). Control ``unwritten``: keys of passages that were
*not* written; their ``cos`` to their own (never stored) values is what a read
gives by chance. Reported as means over the 224 heads (and the median head
for ``top1``).
""",
}

def tool_kv(run: bool = False) -> dict:
    """Former ``sanity_kv.py`` (code unchanged; run=True runs its main)."""
    __doc__ = DOCS['kv']  # noqa: F841 (the script's own docstring, used by its argparse)
    import argparse
    import json
    import sys
    from pathlib import Path

    import torch
    from torch.nn import functional as F

    HERE = Path(__file__).resolve().parent
    sys.path.insert(0, str(HERE))
    from run_banks import read_jsonl  # noqa: E402

    from memwmlm.memory import delta_rule
    from memwmlm.models.delta_qwen import dpfp

    SIZES = (16, 64, 128, 256, 512, 1024, 2048)

    
    def store_and_read(keys, values, rule, chunk=512):
        """keys [N, D] unit, values [N, V] -> read-out with the same keys [N, V]."""

        if rule == "delta":
            state = delta_rule.empty_state((), keys.shape[-1], values.shape[-1], device=keys.device)
            state = delta_rule.write_chunked(state, keys, values, torch.ones(keys.shape[0], device=keys.device), chunk)
        else:
            state = keys.T @ values
        return state

    
    def top1(read, values, gold_index):
        """Fraction of rows whose nearest value (cosine) is the gold one; plus mean cosine to gold."""

        sim = F.normalize(read, dim=-1) @ F.normalize(values, dim=-1).T
        hit = (sim.argmax(-1) == gold_index).float().mean().item()
        cos = F.cosine_similarity(read, values[gold_index], dim=-1).mean().item()
        return hit, cos

    
    def prep_keys(raw, center, nu):
        k = raw - raw.mean(0, keepdim=True) if center else raw
        k = F.normalize(k, dim=-1)
        if nu:
            k = F.normalize(dpfp(k, nu), dim=-1)
        return k

    
    def synthetic(device, seed):
        g = torch.Generator(device="cpu").manual_seed(seed)
        rows = []
        for n in SIZES:
            values = torch.randn(n, 128, generator=g).to(device)
            iid = torch.randn(n, 128, generator=g).to(device)
            shared = torch.randn(1, 128, generator=g).to(device)
            corr = iid + 1.4 * shared * iid.norm(dim=-1, keepdim=True) / shared.norm()  # mean cos ~0.5
            variants = {"iid": (iid, False, 0), "correlated": (corr, False, 0),
                        "correlated+centred": (corr, True, 0), "correlated+centred+dpfp16": (corr, True, 16)}
            for name, (raw, center, nu) in variants.items():
                k = prep_keys(raw, center, nu)
                gram = k @ k.T
                mean_cos = ((gram.sum() - n) / (n * (n - 1))).item()
                for rule in ("delta", "hebbian"):
                    state = store_and_read(k, values, rule)
                    hit, cos = top1(delta_rule.read(state, k), values, torch.arange(n, device=device))
                    rows.append({"part": "synthetic", "keys": name, "D": k.shape[-1], "N": n, "rule": rule,
                                 "mean_key_cos": round(mean_cos, 3), "top1": round(hit, 3), "cos": round(cos, 3)})
                    print(json.dumps(rows[-1]), flush=True)
        return rows

    
    @torch.no_grad()
    def hidden_means(model, tokenizer, texts, layer, device, batch=64):
        out = []
        for i in range(0, len(texts), batch):
            enc = tokenizer(texts[i:i + batch], return_tensors="pt", padding=True).to(device)
            hs = model(**enc, output_hidden_states=True).hidden_states[layer].float()
            m = enc["attention_mask"].unsqueeze(-1).float().clone()
            m[:, 0] = 0  # first token = attention sink with a massive activation; its 1/length weight swamps the mean
            out.append((hs * m).sum(1) / m.sum(1))
        return torch.cat(out)

    
    @torch.no_grad()
    def embed_means(model, tokenizer, texts, device):
        emb = model.get_input_embeddings()
        out = []
        for t in texts:
            ids = tokenizer(t, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            out.append(emb(ids)[0].float().mean(0))
        return torch.stack(out)

    
    def facts(args):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, local_files_only=True)
        tokenizer.padding_side = "right"
        model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16,
                                                     local_files_only=True).to(args.device).eval()
        pool = [q for q in read_jsonl(args.data / "questions.jsonl") if q["split"] == "train" and q.get("passage")]
        gen = torch.Generator().manual_seed(args.seed)
        pool = [pool[i] for i in torch.randperm(len(pool), generator=gen).tolist()][: max(SIZES)]
        q_hid = hidden_means(model, tokenizer, [r["question"] for r in pool], args.layer, args.device)
        p_hid = hidden_means(model, tokenizer, [r["passage"] for r in pool], args.layer, args.device)
        answers = [r["answer_surface"] for r in pool]
        a_emb = embed_means(model, tokenizer, answers, args.device)
        rows = []
        for n in SIZES:
            if n > len(pool):
                break
            values = a_emb[:n]
            # gold = any stored row with the same answer string (duplicates count as correct)
            same = torch.tensor([[answers[i] == answers[j] for j in range(n)] for i in range(n)], device=args.device)
            for written, raw_w in (("question", q_hid[:n]), ("passage", p_hid[:n])):
                mean, std = raw_w.mean(0, keepdim=True), raw_w.std(0, keepdim=True) + 1e-6
                for nu in (0, 2):
                    def prep(x):
                        k = F.normalize((x - mean) / std, dim=-1)  # standardise with the written bank's statistics
                        return F.normalize(dpfp(k, nu), dim=-1) if nu else k
                    k_write, k_read = prep(raw_w), prep(q_hid[:n])
                    for rule in ("delta", "hebbian"):
                        state = store_and_read(k_write, values, rule)
                        read = delta_rule.read(state, k_read)
                        sim = F.normalize(read, dim=-1) @ F.normalize(values, dim=-1).T
                        hit = same[torch.arange(n), sim.argmax(-1)].float().mean().item()
                        # addressing alone, no memory: is the question key nearest to its own written key?
                        addr = same[torch.arange(n), (k_read @ k_write.T).argmax(-1)].float().mean().item()
                        rows.append({"part": "facts", "written_key": written, "read_key": "question",
                                     "D": k_write.shape[-1], "N": n, "rule": rule, "layer": args.layer,
                                     "top1": round(hit, 3), "nearest_key_top1": round(addr, 3), "chance": round(1 / n, 4)})
                        print(json.dumps(rows[-1]), flush=True)
        return rows

    
    def main() -> None:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("--part", choices=("synthetic", "facts", "both"), default="both")
        p.add_argument("--data", type=Path, default=Path("runs/delta-rule/global-v1"))
        p.add_argument("--model", default="Qwen/Qwen3-1.7B")
        p.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
        p.add_argument("--layer", type=int, default=14)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--device", default="cuda")
        p.add_argument("--output", type=Path, required=True)
        args = p.parse_args()
        torch.backends.cuda.matmul.allow_tf32 = False
        rows = []
        if args.part in ("synthetic", "both"):
            rows += synthetic(args.device, args.seed)
        if args.part in ("facts", "both"):
            rows += facts(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=1) + "\n")
    if run:
        main()
    return locals()


def tool_inject(run: bool = False) -> dict:
    """Former ``sanity_inject.py`` (code unchanged; run=True runs its main)."""
    __doc__ = DOCS['inject']  # noqa: F841 (the script's own docstring, used by its argparse)
    import argparse
    import json
    import sys
    import time
    from pathlib import Path

    import torch
    from torch.nn import functional as F

    HERE = Path(__file__).resolve().parent
    sys.path.insert(0, str(HERE))
    from run_banks import INSTRUCTION, read_jsonl, render_closed, score_prediction  # noqa: E402
    hidden_means = tool_kv()["hidden_means"]  # was: from sanity_kv import hidden_means

    from memwmlm.memory import delta_rule
    from memwmlm.models.delta_qwen import dpfp
    from memwmlm.models.qwen import QwenChatPromptFormatter

    MARK = "@@MEM@@"

    
    def memory_prompt(question: str) -> str:
        return f"{INSTRUCTION}\n\nMemory:{MARK}\n\nQuestion: {question}\nAnswer:"

    
    @torch.no_grad()
    def generate(model, tokenizer, formatter, questions, soft, device, batch=32, max_new=16):
        """soft: per question None (closed-book), str (text after Memory:) or Tensor [m, d] (soft tokens)."""

        emb = model.get_input_embeddings()
        preds = []
        for i in range(0, len(questions), batch):
            seqs = []
            for q, s in zip(questions[i:i + batch], soft[i:i + batch], strict=True):
                if s is None:
                    ids = tokenizer(formatter(render_closed(q)), add_special_tokens=False)["input_ids"]
                    seqs.append(emb(torch.tensor(ids, device=device)))
                    continue
                text = formatter(memory_prompt(q))
                pre, post = text.split(MARK)
                if isinstance(s, str):
                    ids = tokenizer(pre + s + post, add_special_tokens=False)["input_ids"]
                    seqs.append(emb(torch.tensor(ids, device=device)))
                    continue
                a = emb(torch.tensor(tokenizer(pre, add_special_tokens=False)["input_ids"], device=device))
                b = emb(torch.tensor(tokenizer(post, add_special_tokens=False)["input_ids"], device=device))
                seqs.append(torch.cat([a, s.to(a.dtype), b]))
            width = max(x.shape[0] for x in seqs)
            pad = emb(torch.tensor([tokenizer.pad_token_id], device=device))[0]
            embeds = torch.stack([torch.cat([pad.expand(width - x.shape[0], -1), x]) for x in seqs])
            mask = torch.tensor([[0] * (width - x.shape[0]) + [1] * x.shape[0] for x in seqs], device=device)
            out = model.generate(inputs_embeds=embeds, attention_mask=mask, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id)
            preds += [tokenizer.decode(g, skip_special_tokens=True).strip() for g in out]
        return preds

    
    def main() -> None:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("--data", type=Path, default=Path("runs/delta-rule/global-v1"))
        p.add_argument("--model", default="Qwen/Qwen3-1.7B")
        p.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
        p.add_argument("--layer", type=int, default=27)
        p.add_argument("--nu", type=int, default=2)
        p.add_argument("--sizes", default="256,2048")
        p.add_argument("--eval", type=int, default=256)
        p.add_argument("--slots", type=int, default=8)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--device", default="cuda")
        p.add_argument("--output", type=Path, required=True)
        args = p.parse_args()
        torch.backends.cuda.matmul.allow_tf32 = False
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16,
                                                     local_files_only=True).to(args.device).eval()
        formatter = QwenChatPromptFormatter(tokenizer)
        emb_w = model.get_input_embeddings().weight.float()
        emb_norm = emb_w.norm(dim=-1).mean()

        sizes = [int(x) for x in args.sizes.split(",")]
        pool = [q for q in read_jsonl(args.data / "questions.jsonl") if q["split"] == "train" and q.get("passage")]
        gen = torch.Generator().manual_seed(args.seed)
        pool = [pool[i] for i in torch.randperm(len(pool), generator=gen).tolist()][: max(sizes)]
        tokenizer.padding_side = "right"
        q_hid = hidden_means(model, tokenizer, [r["question"] for r in pool], args.layer, args.device)
        p_hid = hidden_means(model, tokenizer, [r["passage"] for r in pool], args.layer, args.device)
        tokenizer.padding_side = "left"

        d = emb_w.shape[1]
        values = torch.zeros(len(pool), args.slots, d, device=args.device)
        lengths = []
        for i, r in enumerate(pool):
            ids = tokenizer(" " + r["answer_surface"], add_special_tokens=False)["input_ids"][: args.slots]
            values[i, : len(ids)] = emb_w[ids]
            lengths.append(len(ids))

        def keys(raw, bank):
            mean, std = bank.mean(0, keepdim=True), bank.std(0, keepdim=True) + 1e-6
            k = F.normalize((raw - mean) / std, dim=-1)
            return F.normalize(dpfp(k, args.nu), dim=-1) if args.nu else k

        def read_soft(k_write, k_read, vals):
            state = delta_rule.empty_state((), k_write.shape[-1], vals[0].numel(), device=args.device)
            state = delta_rule.write_chunked(state, k_write, vals.flatten(1), torch.ones(len(k_write), device=args.device), 256)
            out = delta_rule.read(state, k_read).view(len(k_read), args.slots, d)
            soft, snap = [], []
            for slots in out:
                kept = slots[: max(1, int((slots.norm(dim=-1) > 0.5 * emb_norm).sum()))]
                soft.append(kept)
                ids = (F.normalize(kept, dim=-1) @ F.normalize(emb_w, dim=-1).T).argmax(-1)
                snap.append(tokenizer.decode(ids))
            return soft, snap

        rows = []
        for n in sizes:
            bank = pool[:n]
            ev = bank[: args.eval]
            qs = [r["question"] for r in ev]
            conds = {"closed_book": [None] * len(ev),
                     "text_hint": [" " + r["answer_surface"] for r in ev],
                     "oracle_soft": [values[i, : lengths[i]] for i in range(len(ev))]}
            k_read = keys(q_hid[:n], q_hid[:n])[: len(ev)]
            soft, snap = read_soft(keys(q_hid[:n], q_hid[:n]), k_read, values[:n])
            conds["mem_soft_q"], conds["mem_snap_q"] = soft, snap
            k_read_p = keys(q_hid[:n], p_hid[:n])[: len(ev)]  # question read with the passage-bank statistics
            soft, snap = read_soft(keys(p_hid[:n], p_hid[:n]), k_read_p, values[:n])
            conds["mem_soft_p"], conds["mem_snap_p"] = soft, snap
            perm = torch.roll(torch.arange(n), 1)  # fact i stores the answer of fact i-1
            soft, _ = read_soft(keys(q_hid[:n], q_hid[:n]), k_read, values[perm])
            conds["shuffled_soft_q"] = soft
            for name, s in conds.items():
                t0 = time.time()
                preds = generate(model, tokenizer, formatter, qs, s, args.device)
                em = [score_prediction(pr, r["aliases"])[0] for pr, r in zip(preds, ev, strict=True)]
                row = {"N": n, "condition": name, "n": len(ev), "em": round(100 * sum(em) / len(em), 1),
                       "seconds": round(time.time() - t0, 1)}
                if name == "shuffled_soft_q":
                    src = [pool[int(perm[i])] for i in range(len(ev))]
                    row["follow"] = round(100 * sum(score_prediction(pr, r["aliases"])[0]
                                                    for pr, r in zip(preds, src, strict=True)) / len(ev), 1)
                if name.startswith("mem_snap"):
                    row["snap_exact"] = round(100 * sum(sn.strip() == r["answer_surface"].strip()
                                                        for sn, r in zip(s, ev, strict=True)) / len(ev), 1)
                row["examples"] = [{"q": r["question"], "gold": r["answer_surface"], "pred": pr,
                                    **({"snap": s[i]} if isinstance(s[i], str) and name.startswith("mem_snap") else {})}
                                   for i, (r, pr) in enumerate(zip(ev[:4], preds[:4]))]
                print(json.dumps({k: v for k, v in row.items() if k != "examples"}), flush=True)
                rows.append(row)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n")
    if run:
        main()
    return locals()


def tool_cloze(run: bool = False) -> dict:
    """Former ``sanity_cloze.py`` (code unchanged; run=True runs its main)."""
    __doc__ = DOCS['cloze']  # noqa: F841 (the script's own docstring, used by its argparse)
    import argparse
    import json
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    import torch

    HERE = Path(__file__).resolve().parent
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parent / "issue-5-qwen3-factual-knowledge"))
    from run_banks import answer_surface, build_state, read_jsonl  # noqa: E402
    from triviaqa import normalize_answer  # noqa: E402

    from memwmlm.models.delta_qwen import DeltaMemoryConfig, DeltaMemoryQwen, load_feature_maps

    CONFIGS = {
        "A": {"center_keys": True},
        "B": {"center_keys": True, "center_queries": True, "key_expand": 16},
        "WB": {"center_keys": True, "center_queries": True, "key_expand": 16, "whiten": True},
        "K": {"read": "knn", "knn_top_k": 4},
        "T": {},  # trained feature maps (--feature-map), gate fixed at 1
    }
    GATES = (0.05, 0.1, 0.2, 0.5, 1.0)

    
    def starts_with(prediction: str, answers: list[str]) -> bool:
        p = normalize_answer(prediction)
        return any(a and (p == a or p.startswith(a + " ")) for a in answers)

    
    def items_of(rows):
        out = []
        for i, r in enumerate(rows):
            prefix = r["passage"][: r["answer_span"][0]].rstrip()
            if len(prefix.split()) >= 3:
                out.append((i, prefix))
        return out

    
    @torch.no_grad()
    def generate(model, tokenizer, texts, sink, device, max_new=12):
        seqs = [[sink] + tokenizer(t, add_special_tokens=False)["input_ids"] for t in texts]
        width = max(map(len, seqs))
        ids = torch.tensor([[tokenizer.pad_token_id] * (width - len(s)) + s for s in seqs], device=device)
        mask = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in seqs], device=device)
        out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id, top_p=None, top_k=None, temperature=None)
        return [tokenizer.decode(g, skip_special_tokens=True) for g in out[:, width:]]

    
    def run(cond, n, rows, shuffle_rows, model, tokenizer, memory, gates, args, sink):
        """Return {gate: [record per item]} for one condition and bank size."""

        items = items_of(rows)
        results = {g: [] for g in gates}
        cache: dict[int, dict] = {}

        def bank_passages(b):
            bank = rows[b * n:(b + 1) * n]
            if cond == "memory":
                return [r["passage"] for r in bank]
            if cond == "counterfactual":
                return [r["counterfactual"]["passage"] for r in bank]
            offset = (b * n) % max(len(shuffle_rows) - n + 1, 1)
            return [r["passage"] for r in shuffle_rows[offset:offset + n]]

        def state_of(b):
            if b not in cache:
                cache[b] = build_state(memory, tokenizer, bank_passages(b), args)
            return cache[b]

        knn = memory is not None and memory.config.read == "knn"
        batch = 1 if knn else (args.batch // 2 if memory is not None and memory.config.key_expand else args.batch)
        for start in range(0, len(items), batch):
            chunk = items[start:start + batch]
            texts = [p if cond != "oracle" else rows[i]["passage"] + "\n\n" + p for i, p in chunk]
            if cond in ("none", "oracle"):
                preds = {g: generate(model, tokenizer, texts, sink, args.device) for g in gates}
            else:
                needed = {i // n for i, _ in chunk}
                for b in [b for b in cache if b not in needed]:
                    del cache[b]  # keep only the banks of this batch (expanded states are ~0.5 GB each)
                states = [state_of(i // n) for i, _ in chunk]
                state = states[0] if knn else {l: torch.stack([s[l] for s in states]) for l in states[0]}
                preds = {}
                for g in gates:
                    memory.config.gate = g
                    with memory.reading(state):
                        preds[g] = generate(model, tokenizer, texts, sink, args.device)
            for g in gates:
                for (i, prefix), pred in zip(chunk, preds[g], strict=True):
                    r = rows[i]
                    rec = {"question_id": r["question_id"], "prediction": pred,
                           "hit": float(starts_with(pred, r["aliases"] + [normalize_answer(answer_surface(r))]))}
                    if cond == "counterfactual":
                        cf = answer_surface(r, counterfactual=True)
                        rec["follow"] = float(starts_with(pred, r["counterfactual"]["aliases"] + [normalize_answer(cf)]))
                    results[g].append(rec)
        return results

    
    def save(path: Path, records):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))

    
    def rate(records, key="hit"):
        return round(100 * sum(r[key] for r in records) / max(len(records), 1), 2)

    
    def main() -> None:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("--banks-dir", type=Path, default=Path("runs/delta-rule/banks-v2"))
        p.add_argument("--model", default="Qwen/Qwen3-1.7B")
        p.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
        p.add_argument("--configs", default="A,B,WB,K")
        p.add_argument("--ladder", default="1,4,16,64")
        p.add_argument("--calib-limit", type=int, default=512)
        p.add_argument("--batch", type=int, default=16)
        p.add_argument("--feature-map", type=Path, default=None, help="checkpoint for config T")
        p.add_argument("--device", default="cuda")
        p.add_argument("--output-dir", type=Path, required=True)
        args = p.parse_args()
        args.write_batch_size, args.sink_prefix = 64, True
        torch.backends.cuda.matmul.allow_tf32 = False
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16,
                                                     local_files_only=True).to(args.device).eval()
        sink = tokenizer.convert_tokens_to_ids("<|endoftext|>")
        eval_rows = read_jsonl(args.banks_dir / "eval.jsonl")
        calib = read_jsonl(args.banks_dir / "calibration.jsonl")
        calib_eval, calib_shuffle = calib[: args.calib_limit], calib[args.calib_limit:]
        ladder = [int(x) for x in args.ladder.split(",")]
        out = args.output_dir
        print(json.dumps({"eval_items": len(items_of(eval_rows)), "calib_items": len(items_of(calib_eval))}), flush=True)

        for cond in ("none", "oracle"):
            if (out / f"eval/{cond}.jsonl").exists():
                continue  # memory-free references, identical across runs
            recs = run(cond, 1, eval_rows, calib, model, tokenizer, None, [None], args, sink)[None]
            save(out / f"eval/{cond}.jsonl", recs)
            print(json.dumps({"config": "-", "cond": cond, "hit": rate(recs)}), flush=True)

        for name in args.configs.split(","):
            memory = DeltaMemoryQwen(model, DeltaMemoryConfig(beta=1.0, alpha=1.0, **CONFIGS[name]))
            if CONFIGS[name].get("center_keys"):
                enc = SimpleNamespace(write_batch_size=64, device=args.device, sink_prefix=True)
                from run_banks import encode_passages
                k, _, m = encode_passages(memory, tokenizer, [r["passage"] for r in calib[:256]], enc)
                memory.calibrate_key_mean(k, m)
                del k
            knn = CONFIGS[name].get("read") == "knn"
            if name == "T":
                load_feature_maps(memory, args.feature_map)
            for n in ladder:
                gate = 1.0 if name == "T" else None
                if not knn and name != "T":
                    scores = []
                    cal = {c: run(c, n, calib_eval, calib_shuffle, model, tokenizer, memory, GATES, args, sink)
                           for c in ("memory", "shuffled")}
                    for g in GATES:
                        m_, s_ = rate(cal["memory"][g]), rate(cal["shuffled"][g])
                        collapsed = m_ < 1 and s_ < 1
                        print(json.dumps({"config": name, "N": n, "calib_gate": g, "memory": m_, "shuffled": s_,
                                          "collapsed": collapsed}), flush=True)
                        if not collapsed:
                            scores.append((m_ - s_, -g, g))
                    gate = max(scores)[2]
                gates = [gate]
                for cond in ("memory", "shuffled", "counterfactual"):
                    recs = run(cond, n, eval_rows, calib, model, tokenizer, memory, gates, args, sink)[gate]
                    save(out / f"eval/{name}-{cond}-N{n}.jsonl", recs)
                    row = {"config": name, "N": n, "gate": gate, "cond": cond, "hit": rate(recs)}
                    if cond == "counterfactual":
                        row["follow"] = rate(recs, "follow")
                    print(json.dumps(row), flush=True)
                torch.cuda.empty_cache()
            memory.close()
        print("CLOZE DONE", flush=True)
    if run:
        main()
    return locals()


def tool_selfread(run: bool = False) -> dict:
    """Former ``sanity_selfread.py`` (code unchanged; run=True runs its main)."""
    __doc__ = DOCS['selfread']  # noqa: F841 (the script's own docstring, used by its argparse)
    import argparse
    import json
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    import torch
    from torch.nn import functional as F

    HERE = Path(__file__).resolve().parent
    sys.path.insert(0, str(HERE))
    from run_banks import encode_passages, read_jsonl  # noqa: E402

    from memwmlm.models.delta_qwen import DeltaMemoryConfig, DeltaMemoryQwen

    CONFIGS = {
        "A": {},  # centred, D 128 (capacity test A)
        "B": {"key_expand": 16},  # + DPFP, D 4,096
        "W": {"whiten": True},  # + whitening, D 128
        "WB": {"whiten": True, "key_expand": 16},
    }

    
    @torch.no_grad()
    def read_with(memory: DeltaMemoryQwen, layer: int, keys: torch.Tensor) -> torch.Tensor:
        """keys [Hkv, T, D] used as queries -> read-out [Hkv, T, D] (gate 1)."""

        q = keys.repeat_interleave(memory.groups, dim=0)[None]  # [1, H, T, D]
        out = memory._read(layer, q)[0].transpose(0, 1)  # [H, T, D]
        return out[:: memory.groups]  # heads of one KV group read the same state with the same key

    
    def head_metrics(read, values, idx, centre):
        """read [Hkv, S, D] for stored tokens idx; values [Hkv, T, D] all stored."""

        r = read - centre
        v = values - centre
        cos = F.cosine_similarity(r, v[:, idx], dim=-1).mean(dim=1)  # [Hkv]
        top1 = []
        vn = F.normalize(v, dim=-1)
        for h in range(r.shape[0]):
            best = (F.normalize(r[h], dim=-1) @ vn[h].T).argmax(dim=-1)
            top1.append((best == idx).float().mean())
        return cos, torch.stack(top1)

    
    def main() -> None:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("--banks-dir", type=Path, default=Path("runs/delta-rule/banks-v2"))
        p.add_argument("--model", default="Qwen/Qwen3-1.7B")
        p.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
        p.add_argument("--configs", default="A,B,W,WB")
        p.add_argument("--ladder", default="1,4,16,64,256,1024")
        p.add_argument("--passages-per-rung", type=int, default=64, help="small N: average over banks up to this many passages")
        p.add_argument("--sample-tokens", type=int, default=1024)
        p.add_argument("--rule", choices=("delta", "hebbian"), default="delta")
        p.add_argument("--device", default="cuda")
        p.add_argument("--output", type=Path, required=True)
        args = p.parse_args()
        torch.backends.cuda.matmul.allow_tf32 = False
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16,
                                                     local_files_only=True).to(args.device).eval()
        eval_rows = read_jsonl(args.banks_dir / "eval.jsonl")
        calib = read_jsonl(args.banks_dir / "calibration.jsonl")
        enc_args = SimpleNamespace(write_batch_size=64, device=args.device, sink_prefix=True)
        gen = torch.Generator().manual_seed(0)
        rows = []
        for name in args.configs.split(","):
            memory = DeltaMemoryQwen(model, DeltaMemoryConfig(
                rule=args.rule, beta=1.0, alpha=1.0, gate=1.0, center_keys=True, center_queries=True,
                skip_first_token=True, **CONFIGS[name]))
            k, _, m = encode_passages(memory, tokenizer, [r["passage"] for r in calib[:256]], enc_args)
            memory.calibrate_key_mean(k, m)
            del k
            for n in [int(x) for x in args.ladder.split(",")]:
                n_banks = max(1, args.passages_per_rung // n)
                acc = {"cos": [], "top1": [], "cos_unwritten": []}
                tokens = 0
                for b in range(n_banks):
                    bank = [r["passage"] for r in eval_rows[b * n:(b + 1) * n]]
                    other = [r["passage"] for r in calib[256 + b * min(n, 64):256 + (b + 1) * min(n, 64)]]
                    keys, values, mask = encode_passages(memory, tokenizer, bank, enc_args)
                    ukeys, uvalues, _ = encode_passages(memory, tokenizer, other, enc_args)
                    t = keys.shape[2]
                    tokens += t
                    idx = torch.randperm(t, generator=gen)[: args.sample_tokens].to(args.device)
                    uidx = torch.randperm(ukeys.shape[2], generator=gen)[: args.sample_tokens].to(args.device)
                    cos_l, top_l, ucos_l = [], [], []
                    all_layers = memory.layer_indices
                    for li, layer in enumerate(all_layers):
                        memory.layer_indices = (layer,)  # write one layer at a time (N 1024 does not fit at once)
                        memory.state = memory.build_state(keys[li:li + 1], values[li:li + 1], mask)
                        memory.layer_indices = all_layers
                        vals = values[li].float()
                        centre = vals.mean(dim=1, keepdim=True)
                        read = read_with(memory, layer, keys[li][:, idx])
                        c, t1 = head_metrics(read, vals, idx, centre)
                        uread = read_with(memory, layer, ukeys[li][:, uidx])
                        uc = F.cosine_similarity(uread - centre, uvalues[li][:, uidx].float() - centre, dim=-1).mean(1)
                        cos_l.append(c), top_l.append(t1), ucos_l.append(uc)
                    acc["cos"].append(torch.stack(cos_l))
                    acc["top1"].append(torch.stack(top_l))
                    acc["cos_unwritten"].append(torch.stack(ucos_l))
                    memory.state = None
                    del keys, values, ukeys, uvalues
                    torch.cuda.empty_cache()
                cos = torch.stack(acc["cos"]).mean(0)  # [L, Hkv]
                top1 = torch.stack(acc["top1"]).mean(0)
                ucos = torch.stack(acc["cos_unwritten"]).mean(0)
                row = {"config": name, "rule": args.rule, "N": n, "banks": n_banks,
                       "tokens_per_bank": round(tokens / n_banks), "chance_top1": round(n_banks / tokens, 5),
                       "cos": round(cos.mean().item(), 3), "cos_unwritten": round(ucos.mean().item(), 3),
                       "top1_mean": round(top1.mean().item(), 3), "top1_median_head": round(top1.median().item(), 3),
                       "top1_best_head": round(top1.max().item(), 3),
                       "top1_by_layer": [round(x, 3) for x in top1.mean(1).tolist()]}
                print(json.dumps({k: v for k, v in row.items() if k != "top1_by_layer"}), flush=True)
                rows.append(row)
            memory.close()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=1) + "\n")
    if run:
        main()
    return locals()

COMMANDS = {"kv": tool_kv, "inject": tool_inject, "cloze": tool_cloze, "selfread": tool_selfread}


def dispatch() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(__doc__)
    sub = sys.argv[1]
    sys.argv = [f"sanity.py {sub}"] + sys.argv[2:]
    COMMANDS[sub](run=True)


if __name__ == "__main__":
    dispatch()
