#!/usr/bin/env python3
"""Issue #16 stage 2: do the per-session records differ between sessions, and what does the writer pool?

For a checkpoint directory (config.json + best.pt; stage-1 sidecar or stage-2 copy runs), on the first
N validation sessions:
  1. pairwise cosine similarity of the written records (keys, values) across sessions, and the per-cell
     spread relative to the mean record: a record that carries the session has cos well below 1;
  2. the writer's attention over the source tokens: entropy relative to uniform, and the cosine between
     each pooled cell and the plain mean of the source states (1.0 = the writer is mean pooling);
  3. the same with the writer's attention logits scaled (what sharper attention would give, at init).
Both the untrained (random-init) writer and the trained one are measured. Writes <checkpoint>/record-diagnosis.json.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage1_common import ROOT, QwenChatPromptFormatter, build_model  # noqa: E402
from stage2_common import load_partition, session_source, unique_sessions  # noqa: E402
from train_stage2 import set_source_layer  # noqa: E402


def pair_cos(x: torch.Tensor) -> tuple[float, float]:
    xn = F.normalize(x.flatten(1), dim=-1)
    c = xn @ xn.T
    off = c[~torch.eye(len(x), dtype=torch.bool, device=c.device)]
    return round(off.mean().item(), 4), round(off.min().item(), 4)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--sessions", type=int, default=40)
    p.add_argument("--partition", default="validation")
    p.add_argument("--scales", type=float, nargs="+", default=[1.0, 16.0, 64.0])
    args = p.parse_args()
    config = json.loads((args.checkpoint / "config.json").read_text())
    layer = config.get("source_layer", -1)
    tok = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"], local_files_only=True)
    qwen = AutoModelForCausalLM.from_pretrained(config["model"], revision=config["revision"], dtype=torch.bfloat16,
                                                local_files_only=True).to("cuda")
    fmt = QwenChatPromptFormatter(tok)
    model = build_model(qwen, config["cells"], config["memory_width"], config["injection_layers"], config["lora_rank"])
    set_source_layer(model, layer)
    model.eval()
    sessions = unique_sessions(load_partition(args.partition))[: args.sessions]
    states = []
    with torch.inference_mode():
        for s in sessions:
            ids, mask = session_source(tok, fmt, s, config["max_session_tokens"])
            with model.read_memory(None), model.lora_mode("source"):
                out = model.qwen.model(input_ids=ids.cuda(), attention_mask=mask.cuda(), output_hidden_states=True,
                                       use_cache=False, return_dict=True)
            states.append((out.hidden_states[layer][0], mask.cuda(), s["ordinal"]))
    w = model.writer
    E, H = w.attention.embed_dim, w.attention.num_heads
    d = E // H

    def measure(label: str) -> dict:
        res = {"label": label}
        keys, vals = [], []
        with torch.inference_mode():
            for h, mask, ordinal in states:
                w._ordinal = torch.tensor([ordinal], device="cuda")
                mem = w(h.unsqueeze(0), mask)
                keys.append(mem.keys[0].float())
                vals.append(mem.values[0].float())
        K, V = torch.stack(keys), torch.stack(vals)
        res["records"] = {"keys_cos_mean_min": pair_cos(K), "values_cos_mean_min": pair_cos(V),
                          "keys_cell_std_over_mean_norm": round((K.std(0).mean() / K.mean(0).norm(dim=-1).mean()).item(), 4),
                          "values_cell_std_over_mean_norm": round((V.std(0).mean() / V.mean(0).norm(dim=-1).mean()).item(), 4)}
        Wq, Wk, Wv = w.attention.in_proj_weight.chunk(3)
        bq, bk, bv = w.attention.in_proj_bias.chunk(3)
        res["pooling"] = {}
        for scale in args.scales:
            ents, cos_mean, pooled = [], [], []
            with torch.inference_mode():
                for h, mask, ordinal in states:
                    src = w.source_projection(h.unsqueeze(0))
                    q = w.queries.expand(1, -1, -1) + w.position(torch.tensor([ordinal], device="cuda")).unsqueeze(1)
                    Q = (q @ Wq.T + bq).view(1, -1, H, d).transpose(1, 2)
                    Kh = (src @ Wk.T + bk).view(1, -1, H, d).transpose(1, 2)
                    Vh = (src @ Wv.T + bv).view(1, -1, H, d).transpose(1, 2)
                    logits = scale * (Q @ Kh.transpose(-1, -2)).float() / math.sqrt(d)
                    logits = logits.masked_fill(~mask.bool()[:, None, None, :], float("-inf"))  # [1, 1, 1, T]
                    att = torch.softmax(logits, dim=-1)
                    ent = -(att * (att + 1e-12).log()).sum(-1).mean().item()
                    ents.append(ent / math.log(int(mask.sum())))
                    pv = (att.to(Vh.dtype) @ Vh).transpose(1, 2).reshape(1, -1, E) @ w.attention.out_proj.weight.T + w.attention.out_proj.bias
                    pooled.append(pv[0].float().flatten())
                    mean_state = ((src[0][mask[0].bool()].float().mean(0) @ Wv.T.float() + bv.float())
                                  @ w.attention.out_proj.weight.T.float() + w.attention.out_proj.bias.float())
                    cos_mean.append(F.cosine_similarity(pv[0].float(), mean_state.unsqueeze(0).expand(pv.shape[1], -1), dim=-1).mean().item())
            res["pooling"][f"logit_scale_x{scale:g}"] = {
                "attention_entropy_over_uniform": round(sum(ents) / len(ents), 4),
                "cos_pooled_vs_mean_state": round(sum(cos_mean) / len(cos_mean), 4),
                "pooled_cos_across_sessions_mean_min": pair_cos(torch.stack(pooled))}
        print(json.dumps(res), flush=True)
        return res

    results = {"checkpoint": str(args.checkpoint), "partition": args.partition, "sessions": len(sessions),
               "source_layer": layer, "cells": config["cells"]}
    results["untrained_writer"] = measure("untrained writer (random init)")
    model.load_trainable_state_dict(torch.load(args.checkpoint / "best.pt", map_location="cuda"))
    results["trained_writer"] = measure(f"trained {args.checkpoint.name} best.pt")
    (args.checkpoint / "record-diagnosis.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
