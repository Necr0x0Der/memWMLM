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

For a turn-writer checkpoint (stage 7, diagnostic D in README) it instead asks whether a turn's content is in
its cell: per turn of all train and validation sessions, the turn-mean state, the turn-end state, the
untrained and the trained cell ([key; value]); a ridge probe from each to the IDF-weighted mean input
embedding of the turn's tokens, scored by retrieval among the validation turns; and same-session nearest
neighbours.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, QwenChatPromptFormatter, build_model, rel  # noqa: E402
from common import load_partition, session_source, unique_sessions  # noqa: E402
from session_memory import TURN_MARKER, turn_end_positions  # noqa: E402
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
    p.add_argument("--smoke", action="store_true", help="turn writer: 40 train / 15 validation sessions, nothing written")
    args = p.parse_args()
    config = json.loads((args.checkpoint / "config.json").read_text())
    if config.get("writer") == "turn":
        turn_content(args.checkpoint, config, args.smoke)
        return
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


def turn_spans(tokenizer, ids: list[int]) -> list[tuple[int, int, str]]:
    """(first content token, last token, role) per turn; the last token is the one the turn writer reads."""
    text = tokenizer.decode(ids)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    starts = [a for a, _ in enc["offset_mapping"]]
    ends = turn_end_positions(tokenizer, ids)
    markers = list(TURN_MARKER.finditer(text))
    assert len(markers) == len(ends), (len(markers), len(ends))
    out = []
    for m, e in zip(markers, ends, strict=True):
        first = min(bisect.bisect_right(starts, m.end()) - 1, e)  # the token holding the first content character
        out.append((first, e, m.group(0).strip().rstrip(":")))
    return out


def retrieval(pred: torch.Tensor, target: torch.Tensor, session: torch.Tensor) -> dict:
    """Rank of each row's own target among all targets (cosine); top-1 also among its own session's turns."""
    sim = F.normalize(pred, dim=-1) @ F.normalize(target, dim=-1).T
    own = sim.diagonal().unsqueeze(1)
    rank = (sim > own).sum(1)  # 0 = top-1
    same = session.unsqueeze(0) == session.unsqueeze(1)
    rank_in = ((sim > own) & same).sum(1)
    n_in = same.sum(1).float()
    return {"top1": rank.eq(0).float().mean().item(), "top10": rank.lt(10).float().mean().item(),
            "median_rank": rank.float().median().item() + 1, "top1_within_session": rank_in.eq(0).float().mean().item(),
            "chance_top1": 1 / len(pred), "chance_within_session": (1 / n_in).mean().item(), "_rank": rank}


def ridge(x: torch.Tensor, y: torch.Tensor, lam: float) -> torch.Tensor:
    x = x.double()
    a = x.T @ x + lam * torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
    return torch.linalg.solve(a, x.T @ y.double()).float()


def turn_content(checkpoint: Path, config: dict, smoke: bool = False) -> None:
    layer = config.get("source_layer", -1)
    tok = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"], local_files_only=True)
    qwen = AutoModelForCausalLM.from_pretrained(config["model"], revision=config["revision"], dtype=torch.bfloat16,
                                                local_files_only=True).to("cuda")
    fmt = QwenChatPromptFormatter(tok)
    torch.manual_seed(0)
    model = build_model(qwen, config["cells"], config["memory_width"], config["injection_layers"], config["lora_rank"],
                        writer="turn", tokenizer=tok)
    model.eval()
    untrained = {k: v.detach().clone() for k, v in model.writer.state_dict().items() if not isinstance(v, type(None))}
    trained_state = torch.load(checkpoint / "best.pt", map_location="cuda")
    emb = qwen.get_input_embeddings().weight.float()
    parts = {"train": unique_sessions(load_partition("train")), "validation": unique_sessions(load_partition("validation"))}
    if smoke:
        parts = {"train": parts["train"][:40], "validation": parts["validation"][:15]}
    else:
        assert len(parts["train"]) == 558 and len(parts["validation"]) == 178, {k: len(v) for k, v in parts.items()}
    data = {}
    for name, sessions in parts.items():
        rows = {"mean": [], "end": [], "cell_untrained": [], "cell_trained": [], "tokens": [], "session": [], "role": []}
        for si, s in enumerate(sessions):
            ids, mask = session_source(tok, fmt, s, config["max_session_tokens"])
            spans = turn_spans(tok, ids[0].tolist())
            with torch.inference_mode(), model.read_memory(None), model.lora_mode("source"):
                h = model.qwen.model(input_ids=ids.cuda(), attention_mask=mask.cuda(), output_hidden_states=True,
                                     use_cache=False, return_dict=True).hidden_states[layer][0]
                w = model.writer
                w._ordinal = torch.tensor([s["ordinal"]], device="cuda")
                w._turn_ends = [[e for _, e, _ in spans]]
                for label, state in (("cell_untrained", untrained), ("cell_trained", None)):
                    if state is not None:
                        w.load_state_dict(state)
                    else:
                        model.load_trainable_state_dict(trained_state)
                    mem = w(h.unsqueeze(0), mask.cuda())
                    rows[label].append(torch.cat([mem.keys[0], mem.values[0]], -1).float().cpu())
                w._ordinal, w._turn_ends = None, None
                rows["end"].append(h[[e for _, e, _ in spans]].float().cpu())
                rows["mean"].append(torch.stack([h[a : e + 1].float().mean(0) for a, e, _ in spans]).cpu())
            for a, e, role in spans:
                rows["tokens"].append(ids[0, a : e + 1].tolist())
                rows["session"].append(si)
                rows["role"].append(role)
        data[name] = {k: (torch.cat(v) if k in ("mean", "end", "cell_untrained", "cell_trained") else v) for k, v in rows.items()}
        print(name, len(sessions), "sessions", len(rows["tokens"]), "turns", flush=True)
    # targets: IDF-weighted mean input embedding of the turn's content tokens (IDF over train turns)
    n_train = len(data["train"]["tokens"])
    df = torch.zeros(emb.shape[0])
    for t in data["train"]["tokens"]:
        df[torch.tensor(sorted(set(t)))] += 1
    idf = torch.log(n_train / (1 + df)).clamp(min=0).cuda()
    for d in data.values():
        ys = []
        for t in d["tokens"]:
            t = torch.tensor(t, device="cuda")
            wt = idf[t]
            ys.append((wt.unsqueeze(1) * emb[t]).sum(0) / wt.sum().clamp(min=1e-6))
        d["target"] = torch.stack(ys)
        d["session"] = torch.tensor(d["session"], device="cuda")
    y_mean = data["train"]["target"].mean(0)
    results = {"checkpoint": rel(checkpoint), "source_layer": layer,
               "turns": {k: len(v["tokens"]) for k, v in data.items()}, "measures": {}}
    tr_sessions = data["train"]["session"]
    hold = tr_sessions >= int(0.8 * len(parts["train"]))  # last 20% of train sessions for choosing lambda
    for key in ("mean", "end", "cell_untrained", "cell_trained"):
        xtr, xva = data["train"][key].cuda(), data["validation"][key].cuda()
        mu, sd = xtr.mean(0), xtr.std(0).clamp(min=1e-6)  # standardised features, so one lambda grid fits all
        xtr, xva = (xtr - mu) / sd, (xva - mu) / sd
        ytr, yva = data["train"]["target"] - y_mean, data["validation"]["target"] - y_mean
        choose = {}
        for lam in (1.0, 10.0, 1e2, 1e3, 1e4):
            wmap = ridge(xtr[~hold], ytr[~hold], lam)
            choose[lam] = retrieval(xtr[hold] @ wmap, ytr[hold], tr_sessions[hold])["top1"]
        lam = max(choose, key=choose.get)
        r = retrieval(xva @ ridge(xtr, ytr, lam), yva, data["validation"]["session"])
        rank = r.pop("_rank")
        roles = data["validation"]["role"]
        r["top1_by_role"] = {ro: rank[torch.tensor([x == ro for x in roles], device="cuda")].eq(0).float().mean().item()
                             for ro in ("user", "assistant")}
        r["lambda"], r["lambda_holdout_top1"] = lam, choose
        # same-session nearest neighbour and plain cosine (validation)
        xn = F.normalize(xva, dim=-1)
        sim = xn @ xn.T
        sim.fill_diagonal_(-2)
        ses = data["validation"]["session"]
        same = ses.unsqueeze(0) == ses.unsqueeze(1)
        r["nn_same_session"] = same.gather(1, sim.argmax(1, keepdim=True)).float().mean().item()
        r["nn_chance"] = ((same.sum(1) - 1).float() / (len(ses) - 1)).mean().item()
        raw = F.normalize(data["validation"][key].cuda(), dim=-1)
        c = raw @ raw.T
        eye = torch.eye(len(c), dtype=torch.bool, device="cuda")
        r["cos_within_session"] = c[same & ~eye].mean().item()
        r["cos_across_sessions"] = c[~same].mean().item()
        results["measures"][key] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
        print(key, json.dumps(results["measures"][key]), flush=True)
    if not smoke:
        (checkpoint / "record-diagnosis.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
