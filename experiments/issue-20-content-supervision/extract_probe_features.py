#!/usr/bin/env python3
"""Extract question-free final-story states for fresh independent probes."""
from __future__ import annotations

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import StoryDataset, collate_story_batch, gather_sentence_hidden
from run_training import MODEL, REVISION
from train import attach_content_lora


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def targets_for_record(record: dict) -> list[dict]:
    """Produce probe queries; previous distinct room is never an auxiliary target."""
    rows = []
    roles = {}
    kind_counts = {"person": 0, "object": 0}
    for entity in record["entities"]:
        kind = entity["kind"]
        if kind in kind_counts:
            roles[entity["ref"]] = f"{kind}_{kind_counts[kind]}"
            kind_counts[kind] += 1
    previous_room: dict[int, int] = {}
    last_distinct: dict[int, int] = {}
    previous_holder: dict[int, int] = {}
    last_distinct_holder: dict[int, int] = {}
    last_room_change: dict[int, str] = {}
    for step_index, step in enumerate(record["steps"]):
        is_final = step_index == len(record["steps"]) - 1
        room_mentions = [entity["ref"] for entity in record["entities"] if entity["kind"] == "room"
                         and any(step["char_start"] <= mention["char_start"] < step["char_end"]
                                 for mention in entity["mentions"])]
        for slot in step["entity_slots"]:
            identity = slot["identity_ref"]
            room = slot["fields"]["room"]
            if room["status"] != "value":
                continue
            current = room["value_ref"]
            if identity not in previous_room or previous_room[identity] != current:
                last_room_change[identity] = room["provenance"]
            common = {"family_id": record["family_id"], "story_id": record["story_id"],
                      "step": step_index, "last_step": len(record["steps"]) - 1,
                      "entity_ref": identity, "sentence": step["sentence"],
                      "provenance": last_room_change[identity],
                      "room_mentions": room_mentions}
            role = roles[identity]
            if is_final:
                rows.append({**common, "field": f"{slot['kind']}_room",
                             "question": f"{role}_room", "target": current})
            if slot["kind"] == "object":
                if identity in previous_room and previous_room[identity] != current:
                    last_distinct[identity] = previous_room[identity]
                if is_final and identity in last_distinct:
                    rows.append({**common, "field": "previous_distinct_room",
                                 "question": f"{role}_previous_distinct_room",
                                 "target": last_distinct[identity]})
                holder = slot["fields"]["holder"]
                current_holder = holder["value_ref"] if holder["status"] == "value" else 10
                if identity in previous_holder and previous_holder[identity] != current_holder:
                    last_distinct_holder[identity] = previous_holder[identity]
                if is_final and identity in last_distinct_holder:
                    rows.append({**common, "field": "previous_distinct_holder",
                                 "question": f"{role}_previous_distinct_holder",
                                 "target": last_distinct_holder[identity]})
                previous_holder[identity] = current_holder
            previous_room[identity] = current
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--split", required=True, choices=(
        "probe_train", "validation", "test_names", "test_compositions",
        "test_combined", "test_combined_long"))
    parser.add_argument("--variant", choices=("base", "lora_only", "aux"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA GPU required")
    if args.output.exists():
        parser.error("Output already exists")
    if (args.variant == "base") != (args.checkpoint is None):
        parser.error("Base needs no checkpoint; adapted variants require one")
    manifest_path = args.dataset_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if hashlib.sha256((Path(__file__).parent / "generate_dataset.py").read_bytes()).hexdigest() != manifest["generator_sha256"]:
        parser.error("Generator differs from dataset manifest; regenerate the dataset")
    data_path = args.dataset_dir / f"{args.split}.jsonl"
    data_hash = sha256(data_path)
    if data_hash != manifest["splits"][args.split]["sha256"]:
        parser.error("Dataset hash mismatch")

    source = str(Path(args.model).expanduser()) if Path(args.model).expanduser().is_dir() else args.model
    model_kwargs = {"local_files_only": not args.allow_download}
    if source == MODEL:
        model_kwargs["revision"] = args.revision
    tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True, **model_kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.bfloat16, **model_kwargs).to("cuda")
    checkpoint_hash = None
    checkpoint_seed = None
    if args.checkpoint:
        checkpoint_hash = sha256(args.checkpoint)
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if checkpoint["config"]["variant"] != args.variant:
            parser.error("Checkpoint variant mismatch")
        if checkpoint["config"]["model"] != args.model or checkpoint["config"]["revision"] != args.revision:
            parser.error("Checkpoint model/revision mismatch")
        if checkpoint["config"]["data_sha256"] != manifest["splits"]["adapter_train"]["sha256"]:
            parser.error("Adapter dataset does not match checkpoint")
        checkpoint_seed = checkpoint["config"]["seed"]
        attach_content_lora(model)
        named = dict(model.named_parameters())
        if set(checkpoint["lora_state"]) != {name for name, p in named.items() if p.requires_grad}:
            parser.error("LoRA checkpoint keys mismatch")
        with torch.no_grad():
            for name, value in checkpoint["lora_state"].items():
                named[name].copy_(value.to(named[name].device))
        del checkpoint
    model.eval()
    dataset = StoryDataset(data_path, tokenizer)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0,
                        collate_fn=partial(collate_story_batch, pad_token_id=tokenizer.pad_token_id))
    vectors = []
    rows = []
    with torch.inference_mode():
        for batch in loader:
            hidden = model.model(input_ids=batch["input_ids"].to("cuda"),
                                 attention_mask=batch["attention_mask"].to("cuda"),
                                 use_cache=False, return_dict=True).last_hidden_state
            sentence_vectors = gather_sentence_hidden(hidden, batch["sentence_end_indices"],
                                                       batch["sentence_mask"])[0].float().cpu()
            record = {"family_id": batch["family_ids"][0], "story_id": batch["ids"][0],
                      "steps": batch["steps"][0], "entities": batch["entities"][0]}
            for target in targets_for_record(record):
                vectors.append(sentence_vectors[target["step"]].to(torch.float16))
                rows.append(target)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {"features": torch.stack(vectors), "rows": rows,
               "provenance": {"split": args.split, "variant": args.variant,
                              "dataset_sha256": data_hash, "manifest_sha256": sha256(manifest_path),
                              "checkpoint_sha256": checkpoint_hash, "model": source,
                              "checkpoint_seed": checkpoint_seed,
                              "revision": args.revision, "pooling": "final_layer_last_sentence_token",
                              "tokenizer_class": type(tokenizer).__name__}}
    torch.save(payload, args.output)
    print(json.dumps({"output": str(args.output), "samples": len(rows),
                      "families": len({row["family_id"] for row in rows})}))


if __name__ == "__main__":
    main()
