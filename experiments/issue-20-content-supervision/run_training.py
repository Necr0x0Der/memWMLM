#!/usr/bin/env python3
"""Train matched Qwen3-4B LoRA-only or auxiliary variants for issue #20."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from transformers import AutoModelForCausalLM, AutoTokenizer

from content_decoder import ContentDecoder
from data import StoryDataset, collate_story_batch
from state_layers import primary_layer
from train import attach_content_lora, compute_batch_loss

MODEL = "Qwen/Qwen3-4B"
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=("lora_only", "aux"), required=True)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lora-lr", type=float, default=1e-4)
    parser.add_argument("--decoder-lr", type=float, default=1e-3)
    parser.add_argument("--lambda-state", type=float, default=1.0)
    parser.add_argument("--lambda-explicit-event", type=float, default=1.0)
    parser.add_argument("--lambda-context-event", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.grad_accum < 1 or args.log_every < 1:
        parser.error("Steps, batch size, accumulation and log interval must be positive")
    if min(args.lora_lr, args.decoder_lr) <= 0:
        parser.error("Learning rates must be positive")
    if min(args.lambda_state, args.lambda_explicit_event, args.lambda_context_event) < 0:
        parser.error("Loss weights must be nonnegative")
    return args


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Training requires a CUDA GPU")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit("Output directory is not empty")
    manifest_path = args.dataset_dir / "manifest.json"
    data_path = args.dataset_dir / "adapter_train.jsonl"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["schema_version"] != "content-supervision-v2":
        raise SystemExit("Unexpected dataset schema")
    if hashlib.sha256((Path(__file__).parent / "generate_dataset.py").read_bytes()).hexdigest() != manifest["generator_sha256"]:
        raise SystemExit("Generator differs from dataset manifest; regenerate into a fresh directory")
    if sha256(data_path) != manifest["splits"]["adapter_train"]["sha256"]:
        raise SystemExit("Dataset hash mismatch")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    source = str(Path(args.model).expanduser()) if Path(args.model).expanduser().is_dir() else args.model
    model_kwargs = {"local_files_only": not args.allow_download}
    if source == MODEL:
        model_kwargs["revision"] = args.revision
    tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True, **model_kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataset = StoryDataset(data_path, tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        source, dtype=torch.bfloat16, **model_kwargs,
    ).to("cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    adapters = attach_content_lora(model)
    decoder_layer_index = primary_layer(len(model.model.layers))
    model.train()

    decoder = None
    param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lora_lr}]
    if args.variant == "aux":
        decoder = ContentDecoder(model.config.hidden_size).to("cuda")
        decoder.train()
        param_groups.append({"params": list(decoder.parameters()), "lr": args.decoder_lr})
    optimizer = torch.optim.AdamW(param_groups)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config["dataset_dir"] = str(args.dataset_dir)
    config["output_dir"] = str(args.output_dir)
    config.update({"data_sha256": sha256(data_path), "manifest_sha256": sha256(manifest_path),
                   "decoder_layer_index": decoder_layer_index if args.variant == "aux" else None,
                   "tokenizer_class": type(tokenizer).__name__, "torch_version": torch.__version__,
                   "trainable_lora_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                   "adapter_projections": len(adapters), "checkpoint_selection": "fixed_final_step"})
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    order_rng = torch.Generator().manual_seed(args.seed + 202620)
    order = []
    cursor = 0
    start = time.monotonic()
    totals: dict[str, float] = {}
    texts_seen = 0
    tokens_seen = 0
    log_path = args.output_dir / "train.jsonl"
    with log_path.open("w", encoding="utf-8") as log:
        for step in range(1, args.steps + 1):
            optimizer.zero_grad(set_to_none=True)
            totals.clear()
            for _ in range(args.grad_accum):
                indices = []
                for _ in range(args.batch_size):
                    if cursor >= len(order):
                        order = torch.randperm(len(dataset), generator=order_rng).tolist()
                        cursor = 0
                    indices.append(order[cursor])
                    cursor += 1
                loader = DataLoader(Subset(dataset, indices), batch_size=len(indices), num_workers=0,
                                    collate_fn=partial(collate_story_batch, pad_token_id=tokenizer.pad_token_id))
                batch = next(iter(loader))
                losses = compute_batch_loss(
                    model, decoder, batch, args.lambda_state,
                    args.lambda_explicit_event, args.lambda_context_event,
                    decoder_layer_index=decoder_layer_index if decoder is not None else None,
                )
                (losses["total"] / args.grad_accum).backward()
                for name, value in losses.items():
                    totals[name] = totals.get(name, 0.0) + float(value.detach()) / args.grad_accum
                texts_seen += len(indices)
                tokens_seen += int(batch["attention_mask"].sum())
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for group in param_groups for p in group["params"]], 1.0,
            )
            optimizer.step()
            if step == 1 or step % args.log_every == 0 or step == args.steps:
                row = {"step": step, **totals, "grad_norm": float(grad_norm),
                       "stories_seen": texts_seen, "tokens_seen": tokens_seen,
                       "elapsed_seconds": round(time.monotonic() - start, 2)}
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(json.dumps(row), flush=True)

    checkpoint = {"config": config, "step": args.steps,
                  "lora_state": {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad},
                  "decoder_state": decoder.state_dict() if decoder is not None else None,
                  "optimizer_state": optimizer.state_dict(), "order_rng_state": order_rng.get_state(),
                  "stories_seen": texts_seen, "tokens_seen": tokens_seen}
    torch.save(checkpoint, args.output_dir / "checkpoint.pt")


if __name__ == "__main__":
    main()
