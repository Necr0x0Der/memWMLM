#!/usr/bin/env python3
"""Evaluate token-weighted NLL on a fixed, external general-text JSONL corpus."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_training import MODEL, REVISION
from train import attach_content_lora


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True, help="JSONL with a nonempty text field per row")
    parser.add_argument("--variant", choices=("base", "lora_only", "aux"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=2048)
    args = parser.parse_args()
    if not args.corpus.is_file():
        parser.error(
            f"Corpus not found: {args.corpus}. --corpus must point to an existing "
            "UTF-8 JSONL file with one nonempty text field per row; the repository "
            "does not provide this general-text corpus."
        )
    if not torch.cuda.is_available():
        parser.error("CUDA GPU required")
    if args.output.exists():
        parser.error("Output already exists")
    if (args.variant == "base") != (args.checkpoint is None):
        parser.error("Base needs no checkpoint; adapted variants require one")
    source = str(Path(args.model).expanduser()) if Path(args.model).expanduser().is_dir() else args.model
    kwargs = {"local_files_only": not args.allow_download}
    if source == MODEL:
        kwargs["revision"] = args.revision
    tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True, **kwargs)
    model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.bfloat16, **kwargs).to("cuda")
    checkpoint_hash = None
    checkpoint_seed = None
    if args.checkpoint:
        checkpoint_hash = sha256(args.checkpoint)
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if saved["config"]["variant"] != args.variant:
            parser.error("Checkpoint variant mismatch")
        if saved["config"]["model"] != args.model or saved["config"]["revision"] != args.revision:
            parser.error("Checkpoint model/revision mismatch")
        checkpoint_seed = saved["config"]["seed"]
        attach_content_lora(model)
        parameters = dict(model.named_parameters())
        if set(saved["lora_state"]) != {name for name, p in parameters.items() if p.requires_grad}:
            parser.error("LoRA checkpoint keys mismatch")
        with torch.no_grad():
            for name, value in saved["lora_state"].items():
                parameters[name].copy_(value.to(parameters[name].device))
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    documents = 0
    with torch.inference_mode(), args.corpus.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            record = json.loads(line)
            text = record["text"]
            if not isinstance(text, str) or not text.strip():
                parser.error(f"Empty text at line {number}")
            ids = tokenizer(text, add_special_tokens=True, truncation=False).input_ids
            if len(ids) < 2 or len(ids) > args.max_tokens:
                parser.error(f"Line {number} has {len(ids)} tokens; expected 2..{args.max_tokens}")
            inputs = torch.tensor([ids], device="cuda")
            hidden = model.model(input_ids=inputs, use_cache=False, return_dict=True).last_hidden_state
            logits = model.lm_head(hidden[:, :-1]).float()
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), inputs[:, 1:].reshape(-1),
                                   reduction="sum")
            total_nll += float(loss)
            total_tokens += len(ids) - 1
            documents += 1
    if total_tokens == 0:
        parser.error("Corpus is empty")
    result = {"variant": args.variant, "mean_nll_nats_per_token": total_nll / total_tokens,
              "scored_tokens": total_tokens, "documents": documents,
              "corpus_sha256": sha256(args.corpus), "checkpoint_sha256": checkpoint_hash,
              "checkpoint_seed": checkpoint_seed,
              "model": source, "revision": args.revision, "max_tokens": args.max_tokens}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
