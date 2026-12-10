#!/usr/bin/env python3
"""Qwen representations of mentions (issue #19): hidden state at the last token of every mention.

Every text of ``texts.jsonl`` is encoded alone (sink token ``<|endoftext|>`` first, no chat template,
plain frozen Qwen), and the hidden states of the sweep layers are taken at the last token of each
mention and at the last token of the text (the fallback key of passages without mentions).
``hidden_states[l]`` is the output of block ``l - 1`` (``l`` = 0 is the embedding).

Output ``keys.pt``: layers, text ids, per-mention (text index, mention index) and fp16 tensors
``mention_keys [M, n_layers, hidden]`` (in context), ``text_end [n_texts, n_layers, hidden]`` and, as a
diagnostic arm, ``isolated_keys [S, n_layers, hidden]`` (each distinct mention surface encoded alone;
``mention_surface [M]`` maps mentions to surfaces).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--texts", type=Path, default=Path("runs/concept-sharded/texts.jsonl"))
    p.add_argument("--output", type=Path, default=Path("runs/concept-sharded/keys.pt"))
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    p.add_argument("--layers", default="6,9,12,15,18,21")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    layers = [int(x) for x in args.layers.split(",")]

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16,
                                                 local_files_only=True).to(args.device).eval()
    sink = tok.convert_tokens_to_ids("<|endoftext|>")
    texts = [json.loads(l) for l in args.texts.read_text(encoding="utf-8").split("\n") if l]
    enc = [tok(t["text"], add_special_tokens=False, return_offsets_mapping=True) for t in texts]

    mention_rows = []  # (text index, mention index, last token position incl. sink)
    for ti, (t, e) in enumerate(zip(texts, enc)):
        offsets = e["offset_mapping"]
        for mi, m in enumerate(t["mentions"]):
            last = max((j for j, (s, _) in enumerate(offsets) if s < m["end"]), default=len(offsets) - 1)
            mention_rows.append((ti, mi, last + 1))
    by_text: dict[int, list[tuple[int, int]]] = {}
    for row, (ti, _, pos) in enumerate(mention_rows):
        by_text.setdefault(ti, []).append((row, pos))

    hidden = model.config.hidden_size
    mention_keys = torch.zeros(len(mention_rows), len(layers), hidden, dtype=torch.float16)
    text_end = torch.zeros(len(texts), len(layers), hidden, dtype=torch.float16)
    order = sorted(range(len(texts)), key=lambda i: len(enc[i]["input_ids"]))
    with torch.no_grad():
        for start in range(0, len(order), args.batch_size):
            idx = order[start : start + args.batch_size]
            seqs = [[sink] + enc[i]["input_ids"] for i in idx]
            width = max(map(len, seqs))
            ids = torch.tensor([s + [sink] * (width - len(s)) for s in seqs], device=args.device)
            mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs], device=args.device)
            out = model.model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
            stack = torch.stack([out[l] for l in layers], dim=2)  # [B, T, nL, hidden]
            for b, i in enumerate(idx):
                text_end[i] = stack[b, len(seqs[b]) - 1].cpu().half()
                for row, pos in by_text.get(i, []):
                    mention_keys[row] = stack[b, pos].cpu().half()
            if (start // args.batch_size) % 20 == 0:
                print(f"{start}/{len(order)}", flush=True)
    # isolated keys: each distinct mention surface encoded alone (sink + surface), last token
    import re

    def surface(text: str) -> str:
        return re.sub(r"^(the|a|an)\s+", "", text.strip().lower())

    surface_index: dict[str, int] = {}
    first_text: list[str] = []
    mention_surface = []
    for t in texts:
        for m in t["mentions"]:
            sf = surface(m["text"])
            if sf not in surface_index:
                surface_index[sf] = len(first_text)
                first_text.append(re.sub(r"^(the|a|an)\s+", "", m["text"].strip(), flags=re.I))
            mention_surface.append(surface_index[sf])
    isolated = torch.zeros(len(first_text), len(layers), hidden, dtype=torch.float16)
    sorder = sorted(range(len(first_text)), key=lambda i: len(first_text[i]))
    with torch.no_grad():
        for start in range(0, len(sorder), args.batch_size):
            idx = sorder[start : start + args.batch_size]
            seqs = [[sink] + tok(first_text[i], add_special_tokens=False)["input_ids"] for i in idx]
            width = max(map(len, seqs))
            ids = torch.tensor([s + [sink] * (width - len(s)) for s in seqs], device=args.device)
            mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs], device=args.device)
            out = model.model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
            stack = torch.stack([out[l] for l in layers], dim=2)
            for b, i in enumerate(idx):
                isolated[i] = stack[b, len(seqs[b]) - 1].cpu().half()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "layers": layers, "text_ids": [t["id"] for t in texts], "model": args.model, "revision": args.revision,
        "mention_text": torch.tensor([r[0] for r in mention_rows]), "mention_index": torch.tensor([r[1] for r in mention_rows]),
        "mention_keys": mention_keys, "text_end": text_end,
        "isolated_keys": isolated, "mention_surface": torch.tensor(mention_surface), "surfaces": first_text,
    }, args.output)
    print(json.dumps({"texts": len(texts), "mentions": len(mention_rows), "layers": layers}))


if __name__ == "__main__":
    main()
