"""Supervised text-to-facts LoRA training and evaluation with SQLite memory.

No future question, gold entity list or gold record address is model input.
The legacy vector writer/projector is not used.
"""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time

from extraction_schema import (PROMPT_VERSION, messages, parse_prediction, score,
                               aggregate_scores, create_memory, store_prediction)
from prepare_extraction import load_split, sha, write_json

MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
LORA_PATH = Path(__file__).resolve().parents[1] / "issue-22-record-fidelity" / "record_model.py"


def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)


def prompt_ids(tokenizer, doc, manifest):
    ids = tokenizer.apply_chat_template(messages(doc, manifest["relations"], manifest["entity_types"]),
                                        tokenize=True, add_generation_prompt=True, enable_thinking=False)
    if isinstance(ids, dict) or hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return ids


def training_sequence(tokenizer, doc, manifest):
    prefix = prompt_ids(tokenizer, doc, manifest)
    response = tokenizer(json.dumps(doc["target"], ensure_ascii=False, separators=(",", ":")),
                         add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    return {"input_ids": prefix + response, "response_start": len(prefix),
            "labels": [-100] * len(prefix) + response, "id": doc["id"]}


def preflight(tokenizer, rows, manifest, max_length):
    encoded = [training_sequence(tokenizer, doc, manifest) for doc in rows]
    lengths = [len(e["input_ids"]) for e in encoded]
    over = [{"id": e["id"], "tokens": len(e["input_ids"])} for e in encoded if len(e["input_ids"]) > max_length]
    return encoded, {"documents": len(rows), "max_tokens": max(lengths, default=0),
                     "max_prompt_tokens": max((e["response_start"] for e in encoded), default=0),
                     "max_response_tokens": max((len(e["input_ids"])-e["response_start"] for e in encoded), default=0),
                     "mean_tokens": sum(lengths) / len(lengths) if lengths else 0,
                     "over_limit": over}


def install_adapters(model, rank, alpha):
    # Reuse only the tested low-rank linear wrapper. No RecordMemory instance.
    spec = importlib.util.spec_from_file_location("extraction_lora", LORA_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    model.requires_grad_(False)
    adapters = module.install_writer_lora(model, module.RecordConfig(lora_rank=rank, lora_alpha=alpha))
    for adapter in adapters:
        adapter.active = True  # Active during extraction training AND inference.
    return adapters


def adapter_state(adapters):
    return {f"{i}.{name}": getattr(adapter, name.split(".")[0]).weight.detach().cpu().clone()
            for i, adapter in enumerate(adapters) for name in ("down.weight", "up.weight")}


def restore_adapters(adapters, state):
    import torch
    if set(state) != set(adapter_state(adapters)):
        raise ValueError("adapter checkpoint keys do not match")
    with torch.no_grad():
        for i, adapter in enumerate(adapters):
            for name in ("down", "up"):
                parameter = getattr(adapter, name).weight
                tensor = state[f"{i}.{name}.weight"]
                if parameter.shape != tensor.shape:
                    raise ValueError("adapter shape mismatch")
                parameter.copy_(tensor.to(parameter.device))


def load_model(device):
    import torch
    from transformers import AutoModelForCausalLM
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --dry-run for preparation without model execution")
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION,
        local_files_only=True, torch_dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
        attn_implementation="sdpa")
    return model.to(device)


def response_loss(model, example, device, head_chunk=128):
    """Response-only CE, with a checkpointed output head to limit logit memory."""
    import torch
    from torch.nn import functional as F
    from torch.utils.checkpoint import checkpoint
    inputs = torch.tensor([example["input_ids"]], dtype=torch.long, device=device)
    hidden = model.model(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                         use_cache=False, return_dict=True).last_hidden_state[0]
    start = example["response_start"]
    states = hidden[start-1:-1]
    targets = inputs[0, start:]
    if start < 1 or not targets.numel():
        raise ValueError("empty prompt/response")
    def chunk_loss(h, y):
        return F.cross_entropy(model.get_output_embeddings()(h).float(), y, reduction="sum")
    loss = states.new_zeros((), dtype=torch.float32)
    for offset in range(0, len(targets), head_chunk):
        h, y = states[offset:offset+head_chunk], targets[offset:offset+head_chunk]
        loss = loss + (checkpoint(chunk_loss, h, y, use_reentrant=False)
                       if torch.is_grad_enabled() else chunk_loss(h, y))
    return loss / len(targets)


def metadata(args, manifest):
    import torch, transformers
    return {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "model": MODEL, "revision": REVISION, "prompt_version": PROMPT_VERSION,
            "torch": str(torch.__version__), "transformers": str(transformers.__version__),
            "manifest": manifest, "lora_wrapper_sha256": sha(LORA_PATH),
            "code_sha256": {name: sha(Path(__file__).parent / name) for name in
                            ("extract.py", "prepare_extraction.py", "extraction_schema.py")},
            "git": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}


def train(args):
    import torch
    train_docs, manifest = load_split(args.data, "train")
    val_docs, _ = load_split(args.data, "validation")
    rng = random.Random(args.seed)
    if args.train_documents:
        train_docs = rng.sample(train_docs, min(args.train_documents, len(train_docs)))
    val_docs = rng.sample(val_docs, min(args.val_documents, len(val_docs)))
    tokenizer = load_tokenizer()
    training, train_info = preflight(tokenizer, train_docs, manifest, args.max_length)
    validation, val_info = preflight(tokenizer, val_docs, manifest, args.max_length)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "preflight.json", {"train": train_info, "validation": val_info,
                                               "train_ids": [d["id"] for d in train_docs],
                                               "validation_ids": [d["id"] for d in val_docs]})
    meta = metadata(args, manifest)
    write_json(args.output / "run.json", meta)
    print(json.dumps({"train_documents": len(training), "train_max_tokens": train_info["max_tokens"],
                      "validation_max_tokens": val_info["max_tokens"],
                      "over_limit": len(train_info["over_limit"]) + len(val_info["over_limit"])}), flush=True)
    if train_info["over_limit"] or val_info["over_limit"]:
        raise ValueError("sequence exceeds --max-length; see preflight.json. No truncation or training occurred.")
    if args.dry_run:
        return  # Tokenizer and shape checks only: no model load or optimizer.
    if not training or not validation:
        raise ValueError("nonempty train and validation required")
    torch.manual_seed(args.seed)
    model = load_model(args.device)
    if args.max_length > model.config.max_position_embeddings:
        raise ValueError("max-length exceeds the model context window")
    adapters = install_adapters(model, args.rank, args.alpha)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    meta["trainable_parameters"] = sum(p.numel() for p in params)
    write_json(args.output / "run.json", meta)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.)
    best = math.inf
    with (args.output / "loss.jsonl").open("w") as log:
        for step in range(args.steps + 1):
            if step:
                model.train()
                optimizer.zero_grad(set_to_none=True)
                total = 0.
                for _ in range(args.accumulation):
                    loss = response_loss(model, rng.choice(training), args.device, args.head_chunk)
                    if not torch.isfinite(loss):
                        raise RuntimeError("nonfinite training loss")
                    (loss / args.accumulation).backward()
                    total += loss.item() / args.accumulation
                norm = torch.nn.utils.clip_grad_norm_(params, 1.)
                if not torch.isfinite(norm):
                    raise RuntimeError("nonfinite gradient norm")
                optimizer.step()
                log.write(json.dumps({"step": step, "train_ce": total, "grad_norm": norm.item()}) + "\n")
                log.flush()
            if step % args.val_every == 0 or step == args.steps:
                model.eval()
                with torch.no_grad():
                    val = sum(response_loss(model, e, args.device, args.head_chunk).item()
                              for e in validation) / len(validation)
                if not math.isfinite(val):
                    raise RuntimeError("nonfinite validation loss")
                improved = val < best
                record = {"step": step, "validation_ce": val, "selected": improved}
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(json.dumps(record), flush=True)
                if improved:
                    best = val
                    checkpoint = {"format": "extraction-lora-v1", "model": MODEL, "revision": REVISION,
                                  "prompt_version": PROMPT_VERSION, "rank": args.rank, "alpha": args.alpha,
                                  "state": adapter_state(adapters), "step": step,
                                  "validation_ce": val, "metadata": meta}
                    temporary = args.output / "best.tmp.pt"
                    torch.save(checkpoint, temporary)
                    temporary.replace(args.output / "best.pt")
                    write_json(args.output / "checkpoint.json", {"step": step, "validation_ce": val,
                                                                "sha256": sha(args.output / "best.pt")})
    write_json(args.output / "completed.json", {"optimizer_steps": args.steps, "best_validation_ce": best})


def evaluate(args):
    import torch
    docs, manifest = load_split(args.data, args.split)
    if args.limit:
        docs = docs[:args.limit]
    if not docs:
        raise ValueError("empty evaluation set")
    args.output.mkdir(parents=True, exist_ok=False)
    tokenizer, model = load_tokenizer(), load_model(args.device)
    model.requires_grad_(False)
    cp = None
    if args.checkpoint:
        cp = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if (cp.get("format"), cp.get("model"), cp.get("revision"), cp.get("prompt_version")) != (
                "extraction-lora-v1", MODEL, REVISION, PROMPT_VERSION):
            raise ValueError("not a compatible extraction checkpoint; legacy vector checkpoints are unsupported")
        for field in ("schema", "relations", "entity_types"):
            if cp["metadata"]["manifest"][field] != manifest[field]:
                raise ValueError("checkpoint and evaluation schemas differ")
        adapters = install_adapters(model, cp["rank"], cp["alpha"])
        restore_adapters(adapters, cp["state"])
        model.requires_grad_(False)
    model.eval()
    meta = metadata(args, manifest)
    meta["checkpoint_sha256"] = sha(args.checkpoint) if args.checkpoint else None
    meta["checkpoint_step"] = cp["step"] if cp else None
    write_json(args.output / "run.json", meta)
    db = create_memory(args.output / "memory.sqlite")
    rows = []
    try:
        with (args.output / "predictions.jsonl").open("w") as log, torch.no_grad():
            for doc in docs:
                started = time.perf_counter()
                prefix = prompt_ids(tokenizer, doc, manifest)
                available = min(args.max_length, model.config.max_position_embeddings) - len(prefix)
                raw, prediction, error, generated_count = "", None, None, 0
                if available < 1:
                    error = "input_exceeds_context_limit"
                else:
                    cap = min(args.max_new_tokens, available)
                    inputs = torch.tensor([prefix], dtype=torch.long, device=args.device)
                    output = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                        do_sample=False, temperature=None, top_p=None, top_k=None, max_new_tokens=cap,
                        pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id,
                        use_cache=True)
                    generated = output[0, len(prefix):].tolist()
                    generated_count = len(generated)
                    raw = tokenizer.decode(generated, skip_special_tokens=True).strip()
                    if not generated or generated[-1] != tokenizer.eos_token_id:
                        error = "output_token_limit"
                    else:
                        try:
                            prediction = parse_prediction(raw, doc["text"], manifest["relations"], manifest["entity_types"], doc["sentences"])
                        except (ValueError, KeyError, TypeError) as exc:
                            error = str(exc)
                # Persist only predictions and source text, before accessing targets.
                store_prediction(db, doc, prediction, manifest["relations"], manifest["entity_types"], error)
                row = {"id": doc["id"], "prediction": prediction, "raw": raw, "error": error,
                       "input_tokens": len(prefix), "output_tokens": generated_count,
                       "seconds": time.perf_counter() - started, "scores": score(prediction, doc["target"])}
                rows.append(row)
                log.write(json.dumps(row, ensure_ascii=False) + "\n")
                log.flush()
                print(json.dumps({"documents": len(rows), "id": doc["id"], "error": error}), flush=True)
    finally:
        db.close()
    summary = aggregate_scores(rows)
    summary["scoring"] = "Custom end-to-end typed-mention/entity/relation metrics, not official gold-entity DocRED F1."
    summary["memory_bytes"] = (args.output / "memory.sqlite").stat().st_size
    write_json(args.output / "summary.json", summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("train", "evaluate"))
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-length", type=int, default=8192)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32.)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--accumulation", type=int, default=4)
    p.add_argument("--head-chunk", type=int, default=128)
    p.add_argument("--val-every", type=int, default=100)
    p.add_argument("--val-documents", type=int, default=32)
    p.add_argument("--train-documents", type=int, default=0, help="smoke subset only; 0 means all train documents")
    p.add_argument("--dry-run", action="store_true", help="tokenization/length checks without loading model or training")
    p.add_argument("--checkpoint", type=Path, help="extraction adapter for evaluation; omit for frozen-base control")
    p.add_argument("--split", choices=("validation", "test"), default="validation")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=8192)
    args = p.parse_args()
    if min(args.max_length, args.rank, args.steps, args.accumulation, args.head_chunk,
           args.val_every, args.val_documents, args.max_new_tokens) < 1:
        p.error("lengths, counts and rank must be positive")
    if min(args.limit, args.train_documents) < 0 or not (args.lr > 0 and args.alpha > 0):
        p.error("invalid subset size or optimizer/adapter settings")
    if args.command == "train" and args.checkpoint:
        p.error("resume is not implemented; --checkpoint is evaluation-only")
    if args.command == "evaluate" and args.dry_run:
        p.error("--dry-run is a train preflight; it must not run evaluation")
    (train if args.command == "train" else evaluate)(args)


if __name__ == "__main__":
    main()
