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

Post-stop diagnostics (README "Post-stop diagnostics E and F", 2026-12-16; no training):
  --values      E: does a turn cell keep the exact value of a number? Sensitivity of the four vectors to one
                changed digit, a ridge readout of the number's last digit, and paired discrimination
                (turn writers only). Writes <checkpoint>/record-diagnosis-values.json.
  --conditions  F: gate G's own / null / shuffled on the validation sessions from best.pt, plus the readers
                switched off with and without the application LoRA. Writes record-diagnosis-conditions.json.
"""

from __future__ import annotations

import argparse
import bisect
import copy
import json
import math
import random
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, QwenChatPromptFormatter, build_model, rel  # noqa: E402
from common import copy_loss, copy_target, last_hidden, load_partition, session_source, unique_sessions  # noqa: E402
from session_memory import TURN_MARKER, null_memory, turn_end_positions, write_session  # noqa: E402
from train_stage2 import derangement, set_source_layer  # noqa: E402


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
    p.add_argument("--values", action="store_true", help="diagnostic E (value probe; turn writers)")
    p.add_argument("--conditions", action="store_true", help="diagnostic F (gate conditions with the readers off)")
    args = p.parse_args()
    config = json.loads((args.checkpoint / "config.json").read_text())
    if args.conditions:
        gate_conditions(args.checkpoint, config, args.smoke)
        return
    if args.values:
        assert config.get("writer") == "turn", "--values needs a turn-writer checkpoint"
        value_probe(args.checkpoint, config, args.smoke)
        return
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
                        writer="turn", tokenizer=tok, reader_layers=config.get("reader_layers"))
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


# ---------------------------------------------------------------- post-stop diagnostics E and F (README)
NUMBER = re.compile(r"(?<!\d)\d{1,4}(?!\d)")
KINDS = ("mean", "end", "cell_untrained", "cell_trained")
LAMBDAS = (1.0, 10.0, 1e2, 1e3, 1e4)


def load_frozen(config: dict):
    tok = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"], local_files_only=True)
    qwen = AutoModelForCausalLM.from_pretrained(config["model"], revision=config["revision"], dtype=torch.bfloat16,
                                                local_files_only=True).to("cuda")
    return tok, qwen, QwenChatPromptFormatter(tok)


def single_number(content: str) -> re.Match | None:
    """The one 1-4 digit number of a turn's content, or None when the turn has none or several."""
    ms = list(NUMBER.finditer(content))
    return ms[0] if len(ms) == 1 else None


def turn_vectors(model, tok, fmt, session: dict, layer: int, max_tokens: int, writers: dict) -> tuple[list, bool, dict]:
    """Per-turn vectors of one session: the turn mean and the turn end of Qwen's states at ``layer``, and the
    [key; value] cell of every writer in ``writers`` (name -> TurnWriter). Returns (spans, truncated, vectors)."""
    ids, mask = session_source(tok, fmt, session, max_tokens)
    spans = turn_spans(tok, ids[0].tolist())
    truncated = ids.shape[1] >= max_tokens
    ends = [e for _, e, _ in spans]
    out = {}
    with torch.inference_mode(), model.read_memory(None), model.lora_mode("source"):
        h = model.qwen.model(input_ids=ids.cuda(), attention_mask=mask.cuda(), output_hidden_states=True,
                             use_cache=False, return_dict=True).hidden_states[layer][0]
        for name, w in writers.items():
            w._ordinal = torch.tensor([session["ordinal"]], device="cuda")
            w._turn_ends = [ends]
            mem = w(h.unsqueeze(0), mask.cuda())
            w._ordinal, w._turn_ends = None, None
            out[name] = torch.cat([mem.keys[0], mem.values[0]], -1).float().cpu()
        out["end"] = h[ends].float().cpu()
        out["mean"] = torch.stack([h[a : e + 1].float().mean(0) for a, e, _ in spans]).cpu()
    return spans, truncated, out


def eligible_turns(session: dict, spans: list, truncated: bool) -> list[tuple[int, re.Match]]:
    """(turn index, number match) of the turns with exactly one number; a turn cut by the token cap is excluded."""
    out = []
    for j, t in enumerate(session["turns"]):
        if j >= len(spans) or (truncated and j == len(spans) - 1):
            continue
        m = single_number(t["content"].strip())
        if m is not None:
            out.append((j, m))
    return out


def value_probe(checkpoint: Path, config: dict, smoke: bool = False) -> None:
    """Diagnostic E: does a turn cell keep the exact value of a number in the turn? (README, post-stop diagnostics)"""
    layer = config.get("source_layer", -1)
    max_tokens = config["max_session_tokens"]
    tok, qwen, fmt = load_frozen(config)
    torch.manual_seed(0)
    model = build_model(qwen, config["cells"], config["memory_width"], config["injection_layers"], config["lora_rank"],
                        writer="turn", tokenizer=tok, reader_layers=config.get("reader_layers"))
    model.eval()
    writers = {"cell_untrained": copy.deepcopy(model.writer)}  # random init, seed 0 (as in diagnostic D)
    model.load_trainable_state_dict(torch.load(checkpoint / "best.pt", map_location="cuda"))
    writers["cell_trained"] = model.writer
    parts = {"train": unique_sessions(load_partition("train")), "validation": unique_sessions(load_partition("validation"))}
    if smoke:
        parts = {"train": parts["train"][:40], "validation": parts["validation"][:15]}
    else:
        assert len(parts["train"]) == 558 and len(parts["validation"]) == 178, {k: len(v) for k, v in parts.items()}
    # 1. original sessions: the four vectors of every turn with exactly one number, and its last digit
    data, originals = {}, {}
    for name, sessions in parts.items():
        rows = {k: [] for k in KINDS}
        digit, role, sess_idx = [], [], []
        for si, s in enumerate(sessions):
            spans, truncated, vec = turn_vectors(model, tok, fmt, s, layer, max_tokens, writers)
            if name == "validation":
                originals[si] = (spans, truncated, vec)
            for j, m in eligible_turns(s, spans, truncated):
                for k in KINDS:
                    rows[k].append(vec[k][j])
                digit.append(int(m.group(0)[-1]))
                role.append(s["turns"][j]["role"])
                sess_idx.append(si)
        data[name] = {k: torch.stack(rows[k]) for k in KINDS}
        data[name].update({"digit": torch.tensor(digit), "role": role, "session": torch.tensor(sess_idx)})
        print(name, len(sessions), "sessions,", len(digit), "turns with one number", flush=True)
    # 2. modified validation sessions: up to three such turns per session (user turns first), last digit changed
    rng = random.Random(20261216)
    pairs = {k: [] for k in KINDS}  # per pair: (original vector, modified vector, the session's other original turns)
    meta = []
    for si, s in enumerate(parts["validation"]):
        spans, truncated, vec = originals[si]
        cand = sorted(eligible_turns(s, spans, truncated), key=lambda jm: (s["turns"][jm[0]]["role"] != "user", jm[0]))
        for j, m in cand[:3]:
            content = s["turns"][j]["content"].strip()
            old = m.group(0)[-1]
            new = rng.choice([d for d in "0123456789" if d != old])
            modified = dict(s, turns=[dict(t) for t in s["turns"]])
            modified["turns"][j]["content"] = content[: m.end() - 1] + new + content[m.end() :]
            spans_b, _, vec_b = turn_vectors(model, tok, fmt, modified, layer, max_tokens, writers)
            assert len(spans_b) == len(spans), (si, j, len(spans_b), len(spans))
            for k in KINDS:
                pairs[k].append((vec[k][j], vec_b[k][j], torch.cat([vec[k][:j], vec[k][j + 1 :]])))
            meta.append({"session": si, "turn": j, "role": s["turns"][j]["role"], "number": m.group(0),
                         "digit_a": int(old), "digit_b": int(new)})
    print("pairs:", len(meta), flush=True)
    # 3. readout of the last digit (E2), paired discrimination (E3) and sensitivity (E1) per vector kind
    yva = data["validation"]["digit"]
    counts = torch.bincount(yva, minlength=10)
    results = {"checkpoint": rel(checkpoint), "source_layer": layer, "pairs": len(meta),
               "turns_with_one_number": {n: {"total": len(d["digit"]), "user": d["role"].count("user"),
                                             "assistant": d["role"].count("assistant")} for n, d in data.items()},
               "chance": {"majority_digit": round((counts.max() / max(1, len(yva))).item(), 4), "uniform": 0.1,
                          "validation_digit_counts": counts.tolist()}, "measures": {}}
    tr_sessions = data["train"]["session"].cuda()
    hold = tr_sessions >= int(0.8 * len(parts["train"]))
    ytr_digit = data["train"]["digit"].cuda()
    ytr = F.one_hot(ytr_digit, 10).float()
    ytr = ytr - ytr.mean(0)
    da = torch.tensor([m["digit_a"] for m in meta], device="cuda")
    db = torch.tensor([m["digit_b"] for m in meta], device="cuda")
    pair_role = [m["role"] for m in meta]
    idx = torch.arange(len(meta), device="cuda")
    for key in KINDS:
        xtr = data["train"][key].cuda()
        mu, sd = xtr.mean(0), xtr.std(0).clamp(min=1e-6)
        xtr = (xtr - mu) / sd
        choose = {}
        for lam in LAMBDAS:
            wmap = ridge(xtr[~hold], ytr[~hold], lam)
            choose[lam] = ((xtr[hold] @ wmap).argmax(1) == ytr_digit[hold]).float().mean().item()
        lam = max(choose, key=choose.get)
        wmap = ridge(xtr, ytr, lam)
        pred = (((data["validation"][key].cuda() - mu) / sd) @ wmap).argmax(1).cpu()
        r = {"lambda": lam, "lambda_holdout_top1": choose, "readout_top1": (pred == yva).float().mean().item()}
        for ro in ("user", "assistant"):
            sel = torch.tensor([x == ro for x in data["validation"]["role"]])
            if sel.any():
                r[f"readout_top1_{ro}"] = (pred[sel] == yva[sel]).float().mean().item()
        A = torch.stack([a for a, _, _ in pairs[key]]).cuda()
        B = torch.stack([b for _, b, _ in pairs[key]]).cuda()
        sa, sb = ((A - mu) / sd) @ wmap, ((B - mu) / sd) @ wmap
        ok_a, ok_b = sa[idx, da] > sa[idx, db], sb[idx, db] > sb[idx, da]
        r["paired_vectors_correct"] = ((ok_a.float().sum() + ok_b.float().sum()) / (2 * len(meta))).item()
        r["paired_both_correct"] = (ok_a & ok_b).float().mean().item()
        # E3b (amendment after the smoke test): the direction of the score change, original -> modified. The two
        # vectors score almost alike (cos > 0.999), so E3 only sees a change larger than the context's share; E3b
        # asks whether the small change favours the new digit over the old one (chance 50%).
        delta_ok = (sb[idx, db] - sa[idx, db]) > (sb[idx, da] - sa[idx, da])
        r["paired_delta_correct"] = delta_ok.float().mean().item()
        for ro in ("user", "assistant"):
            sel = torch.tensor([x == ro for x in pair_role], device="cuda")
            if sel.any():
                r[f"paired_vectors_correct_{ro}"] = ((ok_a[sel].float().sum() + ok_b[sel].float().sum()) / (2 * sel.sum())).item()
                r[f"paired_delta_correct_{ro}"] = delta_ok[sel].float().mean().item()
        # Robustness, post hoc (added after the first full run, README amendment of 2026-12-16): E3b for every lambda
        # of the grid, each map fitted on all train turns (the pre-registered lambda was chosen by the E2 readout,
        # which scored below the majority digit); and, for Qwen's own states, a readout-free check: is the
        # displacement original -> modified aligned with the input-embedding difference of the two digits?
        by_lam = {}
        for lam2 in LAMBDAS:
            w2 = ridge(xtr, ytr, lam2)
            s_a, s_b = ((A - mu) / sd) @ w2, ((B - mu) / sd) @ w2
            by_lam[lam2] = ((s_b[idx, db] - s_a[idx, db]) > (s_b[idx, da] - s_a[idx, da])).float().mean().item()
        r["paired_delta_correct_by_lambda"] = by_lam
        r["paired_delta_correct_best_lambda"] = max(by_lam.values())
        if key in ("mean", "end"):
            emb = model.qwen.get_input_embeddings().weight.float()
            ids_a = torch.tensor([tok.convert_tokens_to_ids(str(m["digit_a"])) for m in meta], device="cuda")
            ids_b = torch.tensor([tok.convert_tokens_to_ids(str(m["digit_b"])) for m in meta], device="cuda")
            align = F.cosine_similarity(B - A, emb[ids_b] - emb[ids_a], dim=-1)
            r["delta_embedding_cos_positive"] = (align > 0).float().mean().item()
            r["delta_embedding_cos_mean"] = align.mean().item()
        cos_ab = F.cosine_similarity(A, B, dim=-1)
        dist_ab = (A - B).norm(dim=-1)
        cos_other, dist_other = [], []
        for a, _, others in pairs[key]:
            if len(others):
                cos_other.append(F.cosine_similarity(a.unsqueeze(0), others, dim=-1).mean().item())
                dist_other.append((others - a).norm(dim=-1).mean().item())
        r["cos_original_modified"] = cos_ab.mean().item()
        r["cos_original_other_turns"] = sum(cos_other) / max(1, len(cos_other))
        r["displacement_ratio"] = dist_ab.mean().item() / max(1e-9, sum(dist_other) / max(1, len(dist_other)))
        r["pairs_with_other_turns"] = len(cos_other)
        results["measures"][key] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
        print(key, json.dumps(results["measures"][key]), flush=True)
    if not smoke:
        (checkpoint / "record-diagnosis-values.json").write_text(json.dumps(results, indent=2) + "\n")


def hidden_without_readers(model, input_ids: torch.Tensor, lora: bool) -> torch.Tensor:
    """Last-layer states with no memory read at all (the readers' residual add removed), LoRA on or off."""
    ids = input_ids.to(model.device)
    with model.read_memory(None), model.lora_mode("application" if lora else "none"):
        out = model.qwen.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, return_dict=True)
    return out.last_hidden_state


def gate_conditions(checkpoint: Path, config: dict, smoke: bool = False) -> None:
    """Diagnostic F: gate G's conditions on the validation sessions from best.pt, plus the readers switched off."""
    layer = config.get("source_layer", -1)
    max_tokens, user_weight = config["max_session_tokens"], config["user_weight"]
    tok, qwen, fmt = load_frozen(config)
    model = build_model(qwen, config["cells"], config["memory_width"], config["injection_layers"], config["lora_rank"],
                        writer=config.get("writer", "pool"), tokenizer=tok, reader_layers=config.get("reader_layers"))
    set_source_layer(model, layer)
    model.load_trainable_state_dict(torch.load(checkpoint / "best.pt", map_location="cuda"))
    model.eval()
    sessions = unique_sessions(load_partition("validation"))
    if smoke:
        sessions = sessions[:15]
    else:
        assert len(sessions) == 178, len(sessions)
    prepared = [(*session_source(tok, fmt, s, max_tokens), *copy_target(tok, fmt, s, max_tokens, user_weight)) for s in sessions]
    perm = derangement(sessions, random.Random(20261207))  # the training script's validation derangement
    conditions = ("own", "null", "shuffled", "readers_off_lora_on", "readers_off_lora_off")
    sums = {c: torch.zeros(3, dtype=torch.float64) for c in conditions}
    with torch.inference_mode():
        records = [write_session(model, src.cuda(), msk.cuda(), s["ordinal"])
                   for s, (src, msk, _, _, _) in zip(sessions, prepared, strict=True)]
        for i, (_, _, tgt, labels, weights) in enumerate(prepared):
            for cond in conditions:
                if cond == "own":
                    hidden = last_hidden(model, tgt, records[i])
                elif cond == "null":
                    hidden = last_hidden(model, tgt, null_memory(records[i]))
                elif cond == "shuffled":
                    hidden = last_hidden(model, tgt, records[perm[i]])
                else:
                    hidden = hidden_without_readers(model, tgt, lora=cond.endswith("lora_on"))
                d = copy_loss(model, hidden, labels, weights, grad=False)
                n = d["user_tokens"].item()
                sums[cond] += torch.tensor([d["user_loss"].item() * n, d["user_accuracy"].item() * n, n], dtype=torch.float64)
            if (i + 1) % 20 == 0:
                print(f"{i + 1}/{len(sessions)} sessions", flush=True)
    out = {c: {"user_loss": round((v[0] / v[2]).item(), 4), "user_accuracy": round((v[1] / v[2]).item(), 4)}
           for c, v in sums.items()}
    best = json.loads((checkpoint / "best.json").read_text())["val"]
    acc = {c: out[c]["user_accuracy"] for c in conditions}
    results = {"checkpoint": rel(checkpoint), "sessions": len(sessions), "user_tokens": int(sums["own"][2].item()),
               "conditions": out, "best_json_val": {c: best[c] for c in ("own", "null", "shuffled")},
               "recomputed_minus_best_json": {c: round(acc[c] - best[c]["user_accuracy"], 4) for c in ("own", "null", "shuffled")},
               "bias_path": round(acc["null"] - acc["readers_off_lora_on"], 4),
               "lora_gain": round(acc["readers_off_lora_on"] - acc["readers_off_lora_off"], 4),
               "gain_over_readers_off_lora_on": {c: round(acc[c] - acc["readers_off_lora_on"], 4) for c in ("own", "null", "shuffled")},
               "own_minus_shuffled": round(acc["own"] - acc["shuffled"], 4)}
    print(json.dumps(results, indent=1), flush=True)
    if not smoke:
        (checkpoint / "record-diagnosis-conditions.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
