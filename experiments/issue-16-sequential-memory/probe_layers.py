#!/usr/bin/env python3
"""Issue #16 stage 4, step 0: is the input text still readable in Qwen's middle layers?

Linear probes from the hidden state at a position (layers 0, 7, 10, 14, 21) to the
input token at that position and at the previous position, on the validation
histories with the stage-0 prompt. Train on 80 histories, score on the other 20.
See README "Stage 4, step 0".

  probe_layers.py                       # collect features, train, score
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
from memwmlm.models.qwen import QwenChatPromptFormatter  # noqa: E402
from spotlight import MODEL, build  # noqa: E402
from stage2_common import load_partition  # noqa: E402
from run_generation import RUNS  # noqa: E402

LAYERS = [0, 7, 10, 14, 21]
SEED = 20261209


def collect(model, tokenizer, records, per_history: int, device: str) -> dict:
    formatter = QwenChatPromptFormatter(tokenizer)
    rng = random.Random(SEED)
    feats = {k: [] for k in LAYERS}
    cur, prev, hist = [], [], []
    for h, r in enumerate(records):
        b = build(r, tokenizer, formatter)
        pos = sorted({i for t in b["turns"] for i in t["tokens"] if i > 0})
        pos = sorted(rng.sample(pos, min(per_history, len(pos))))
        ids = b["ids"]
        with torch.inference_mode():
            out = model(input_ids=ids[None].to(device), output_hidden_states=True, use_cache=False, logits_to_keep=1)
        idx = torch.tensor(pos, device=device)
        for k in LAYERS:
            feats[k].append(out.hidden_states[k][0, idx].float().cpu().half())
        cur.append(ids[pos])
        prev.append(ids[[p - 1 for p in pos]])
        hist.extend([h] * len(pos))
        del out
        if (h + 1) % 20 == 0:
            print(f"  collected {h + 1}/{len(records)}", flush=True)
    return {"feats": {k: torch.cat(v) for k, v in feats.items()}, "cur": torch.cat(cur), "prev": torch.cat(prev),
            "hist": torch.tensor(hist)}


def train_probe(x_tr, y_tr, x_te, n_cls, device, epochs=30, bs=1024, lr=1e-3, wd=1e-4):
    torch.manual_seed(SEED)
    mu, sd = x_tr.mean(0, keepdim=True), x_tr.std(0, keepdim=True) + 1e-6
    x_tr, x_te = ((x_tr - mu) / sd).to(device), ((x_te - mu) / sd).to(device)
    y_tr = y_tr.to(device)
    lin = torch.nn.Linear(x_tr.shape[1], n_cls).to(device)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=wd)
    n = x_tr.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(n, device=device)
        tot = 0.0
        for i in range(0, n, bs):
            j = perm[i:i + bs]
            loss = torch.nn.functional.cross_entropy(lin(x_tr[j]), y_tr[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(j)
    with torch.no_grad():
        tr_acc = (lin(x_tr).argmax(1) == y_tr).float().mean().item()
        pred = lin(x_te).argmax(1).cpu()
    return pred, tr_acc, tot / n


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per-history", type=int, default=600)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, default=RUNS / "probe-layers")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    records = load_partition("validation")
    order = sorted(r["question_id"] for r in records)
    random.Random(SEED).shuffle(order)
    test_ids = set(order[:20])
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(args.device).eval()
    data = collect(model, tokenizer, records, args.per_history, args.device)
    del model
    torch.cuda.empty_cache()

    is_test = torch.tensor([records[h]["question_id"] in test_ids for h in data["hist"].tolist()])
    tr, te = ~is_test, is_test
    digit = torch.tensor([any(c.isdigit() for c in tokenizer.decode([t])) for t in data["cur"].tolist()])
    print(f"positions: train {int(tr.sum())}, test {int(te.sum())}, test digit tokens {int((te & digit).sum())}", flush=True)

    results = {"layers": LAYERS, "n_train": int(tr.sum()), "n_test": int(te.sum()), "n_test_digit": int((te & digit).sum())}
    for target in ("cur", "prev"):
        y = data[target]
        vocab = sorted(set(y[tr].tolist()))
        to_cls = {t: i for i, t in enumerate(vocab)}
        y_tr = torch.tensor([to_cls[t] for t in y[tr].tolist()])
        y_te = torch.tensor([to_cls.get(t, -1) for t in y[te].tolist()])
        oov = (y_te == -1).float().mean().item()
        majority = torch.bincount(y_tr).argmax().item()
        floor = (y_te == majority).float().mean().item()
        res = {"classes": len(vocab), "oov_share": round(oov, 4), "majority_floor": round(floor, 4)}
        # post-hoc (added after the first run): accuracy by how often the target token occurs in the 80 train histories
        cnt = torch.bincount(y_tr, minlength=len(vocab))
        te_cnt = torch.tensor([int(cnt[c]) if c >= 0 else 0 for c in y_te.tolist()])
        buckets = {"oov": te_cnt == 0, "1-4": (te_cnt >= 1) & (te_cnt <= 4), "5-19": (te_cnt >= 5) & (te_cnt <= 19),
                   "20+": te_cnt >= 20}
        res["bucket_share"] = {b: round(m.float().mean().item(), 4) for b, m in buckets.items()}
        for k in LAYERS:
            pred, tr_acc, tr_loss = train_probe(data["feats"][k][tr].float(), y_tr, data["feats"][k][te].float(),
                                                len(vocab), args.device)
            ok = pred == y_te
            res[f"L{k}"] = {"acc": round(ok.float().mean().item(), 4),
                            "acc_digit": round(ok[digit[te]].float().mean().item(), 4),
                            "train_acc": round(tr_acc, 4), "train_loss": round(tr_loss, 4),
                            "acc_by_train_count": {b: round(ok[m].float().mean().item(), 4) for b, m in buckets.items() if b != "oov"}}
            print(f"  {target} L{k}: test {res[f'L{k}']['acc']:.4f}  digits {res[f'L{k}']['acc_digit']:.4f}  "
                  f"train {tr_acc:.4f}  by count {res[f'L{k}']['acc_by_train_count']}", flush=True)
        results[target] = res
    results["elapsed_s"] = round(time.time() - t0)
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
