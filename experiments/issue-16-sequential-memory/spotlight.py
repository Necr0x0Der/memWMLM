#!/usr/bin/env python3
"""Issue #16 stage 3, step 0: the oracle spotlight (README "Stage 3").

The frozen Qwen3-1.7B answers LongMemEval questions with the full history in context,
with the official stage-0 ``plain`` prompt byte for byte. A constant ``b`` is added to
the attention logits from the query positions Q (``Current Date:`` to the end of the
prompt, plus every generated token) to the key positions E (the tokens of the turns
whose ``has_answer`` flag is set, or of random non-evidence turns for the control),
in a chosen set of decoder layers. ``b = 0`` is exactly stage 0 (checked).

Usage (one jsonl per setting, resumable; a summary.json per partition):

  spotlight.py --partition validation --bias 1 2 4 8 --layers all 0-6 7-13 14-20 21-27
  spotlight.py --partition test --bias 4 --layers 14-20 --targets evidence random none
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
from memwmlm.models.qwen import QwenChatPromptFormatter  # noqa: E402
from run_generation import RUNS, TEMPLATES, render_history  # noqa: E402
from stage2_common import auto_correct, load_partition  # noqa: E402

MODEL = "Qwen/Qwen3-1.7B"
MAX_NEW_TOKENS = 256
TEMPLATE = TEMPLATES["plain"]
TEMPLATE_PREFIX = TEMPLATE.split("{}")[0]
OUT = RUNS / "spotlight"


def render_with_spans(sessions: list[tuple[str, str, list[dict]]]) -> tuple[str, list[dict]]:
    """Stage 0's ``render_history`` with the character span of every turn (asserted equal)."""
    history = ""
    turns_out = []
    for i, (date, _sid, turns) in enumerate(sessions):
        history += "\n### Session {}:\nSession Date: {}\nSession Content:\n".format(i + 1, date)
        for j, turn in enumerate(turns):
            piece = "\n\n{}: {}".format(turn["role"], turn["content"].strip())
            start = len(history)
            history += piece
            turns_out.append({"session": i, "turn": j, "start": start, "end": len(history),
                              "evidence": bool(turn.get("has_answer")), "role": turn["role"]})
        history += "\n"
    assert history == render_history(sessions)
    return history, turns_out


def build(record: dict, tokenizer, formatter) -> dict:
    sessions = list(zip(record["haystack_dates"], record["haystack_session_ids"], record["haystack_sessions"], strict=True))
    history, turns = render_with_spans(sessions)
    task = TEMPLATE.format(history, record["question_date"], record["question"])
    prompt = formatter(task)
    assert prompt.count(task) == 1
    task_offset = prompt.index(task)
    history_offset = task_offset + len(TEMPLATE_PREFIX)
    query_start = history_offset + len(history)  # "\n\nCurrent Date: ..." onwards
    enc = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc["offset_mapping"]
    ids = torch.tensor(enc["input_ids"])
    starts = torch.tensor([s for s, _ in offsets])
    ends = torch.tensor([e for _, e in offsets])
    token_sets = []
    for t in turns:
        a, b = history_offset + t["start"], history_offset + t["end"]
        t["tokens"] = ((starts < b) & (ends > a)).nonzero().flatten().tolist()
    query_tokens = (starts >= query_start).nonzero().flatten().tolist()
    assert query_tokens and ids.shape[0] == len(offsets)
    return {"ids": ids, "turns": turns, "query_tokens": query_tokens, "prompt_tokens": int(ids.shape[0])}


def target_turns(built: dict, targets: str, question_id: str) -> list[dict]:
    evidence = [t for t in built["turns"] if t["evidence"]]
    if targets == "evidence":
        return evidence
    if targets == "random":
        others = [t for t in built["turns"] if not t["evidence"]]
        rng = random.Random(question_id)
        return rng.sample(others, min(len(evidence), len(others)))
    return []


def parse_layers(spec: str, n_layers: int) -> list[int]:
    if spec == "all":
        return list(range(n_layers))
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    assert all(0 <= i < n_layers for i in out), spec
    return out


class Spotlight:
    """Swaps the attention mask of the chosen decoder layers for the biased one."""

    def __init__(self, model, layers: list[int]) -> None:
        self.biased = None
        self.handles = [model.model.layers[i].register_forward_pre_hook(self._hook, with_kwargs=True) for i in layers]

    def _hook(self, module, args, kwargs):
        if self.biased is not None:
            kwargs["attention_mask"] = self.biased
            return args, kwargs
        return None

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


@torch.inference_mode()
def generate(model, ids: torch.Tensor, query_tokens: list[int], key_tokens: list[int], bias: float,
             spot: Spotlight, eos_ids: set[int], max_new: int) -> list[int]:
    device, dtype = model.device, model.dtype
    n = ids.shape[0]
    neg = torch.finfo(dtype).min
    base = torch.zeros(n, n, dtype=dtype, device=device)
    base.masked_fill_(torch.ones(n, n, dtype=torch.bool, device=device).triu(1), neg)
    keys = torch.tensor(key_tokens, device=device, dtype=torch.long)
    queries = torch.tensor(query_tokens, device=device, dtype=torch.long)
    biased = base.clone()
    if bias and len(keys):
        biased[queries.unsqueeze(1), keys.unsqueeze(0)] += bias
    cache = DynamicCache(config=model.config)
    spot.biased = biased[None, None]
    out = model(input_ids=ids[None].to(device), attention_mask={"full_attention": base[None, None]},
                past_key_values=cache, use_cache=True, logits_to_keep=1)
    generated: list[int] = []
    next_id = int(out.logits[0, -1].argmax())
    for _ in range(max_new):
        generated.append(next_id)
        if next_id in eos_ids:
            break
        total = n + len(generated)
        step = torch.zeros(1, 1, 1, total, dtype=dtype, device=device)
        step_biased = step.clone()
        if bias and len(keys):
            step_biased[..., keys] += bias
        spot.biased = step_biased
        out = model(input_ids=torch.tensor([[next_id]], device=device), attention_mask={"full_attention": step},
                    past_key_values=cache, use_cache=True, logits_to_keep=1)
        next_id = int(out.logits[0, -1].argmax())
    spot.biased = None
    return generated


def read_done(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {json.loads(l)["question_id"]: json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}


def summarize(path: Path) -> dict:
    rows = list(read_done(path).values())
    by_type: dict[str, list[bool]] = {}
    for r in rows:
        by_type.setdefault(r["question_type"], []).append(r["auto_correct"])
    return {"n": len(rows), "auto_accuracy": round(sum(r["auto_correct"] for r in rows) / max(1, len(rows)), 4),
            "by_type": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_type.items())},
            "mean_output_tokens": round(sum(r["output_tokens"] for r in rows) / max(1, len(rows)), 1),
            "hit_limit": sum(1 for r in rows if not r["finished"])}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--partition", default="validation", choices=["train", "validation", "test"])
    p.add_argument("--bias", type=float, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--layers", nargs="+", default=["all", "0-6", "7-13", "14-20", "21-27"])
    p.add_argument("--targets", nargs="+", default=["evidence"], choices=["evidence", "random", "none"])
    p.add_argument("--limit", type=int, default=0, help="first N questions only (smoke test)")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    records = load_partition(args.partition)
    if args.limit:
        records = records[: args.limit]
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    formatter = QwenChatPromptFormatter(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(args.device).eval()
    n_layers = model.config.num_hidden_layers
    eos_ids = {tokenizer.eos_token_id, tokenizer.pad_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}
    eos_ids.discard(None)
    built = {r["question_id"]: build(r, tokenizer, formatter) for r in records}
    out_dir = args.out / args.partition
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    settings = []
    for targets in args.targets:
        if targets == "none":
            settings.append((targets, 0.0, "all"))
            continue
        for bias in args.bias:
            for layers in args.layers:
                settings.append((targets, bias, layers))
    for targets, bias, layers in settings:
        name = f"gen-{targets}-b{bias:g}-L{layers}"
        path = out_dir / f"{name}.jsonl"
        done = read_done(path)
        pending = [r for r in records if r["question_id"] not in done]
        print(f"{name}: {len(done)} done, {len(pending)} pending", flush=True)
        spot = Spotlight(model, parse_layers(layers, n_layers))
        t_start = time.time()
        with path.open("a", encoding="utf-8") as f:
            for n, r in enumerate(pending, 1):
                b = built[r["question_id"]]
                turns = target_turns(b, targets, r["question_id"])
                key_tokens = sorted({i for t in turns for i in t["tokens"]})
                t0 = time.perf_counter()
                new_ids = generate(model, b["ids"], b["query_tokens"], key_tokens, bias, spot, eos_ids, MAX_NEW_TOKENS)
                finished = len(new_ids) < MAX_NEW_TOKENS or new_ids[-1] in eos_ids
                hypothesis = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
                rec = {"question_id": r["question_id"], "question_type": r["question_type"], "question": r["question"],
                       "answer": r["answer"], "hypothesis": hypothesis, "targets": targets, "bias": bias, "layers": layers,
                       "n_target_turns": len(turns), "n_evidence_turns": sum(t["evidence"] for t in b["turns"]),
                       "target_tokens": len(key_tokens), "query_tokens": len(b["query_tokens"]),
                       "prompt_tokens": b["prompt_tokens"], "output_tokens": len(new_ids), "finished": finished,
                       "auto_correct": auto_correct(hypothesis, r["answer"], r["question_type"]),
                       "seconds": round(time.perf_counter() - t0, 2)}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                if n % 25 == 0 or n == len(pending):
                    print(f"  {n}/{len(pending)} {r['question_id']} {b['prompt_tokens']}+{len(new_ids)} {rec['seconds']}s", flush=True)
        spot.remove()
        summary[name] = {**summarize(path), "targets": targets, "bias": bias, "layers": layers,
                         "elapsed_s": round(time.time() - t_start), "finished_at": datetime.now().isoformat(timespec="seconds")}
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"  {name}: auto {summary[name]['auto_accuracy']} by_type {summary[name]['by_type']}", flush=True)


if __name__ == "__main__":
    main()
