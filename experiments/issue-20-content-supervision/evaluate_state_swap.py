#!/usr/bin/env python3
"""Causal final-story state swaps, scored by the model's answer likelihoods."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_training import MODEL, REVISION, sha256
from state_layers import DEPTH_FRACTIONS, default_layers, primary_layer
from train import attach_content_lora


def room_for_object(record: dict, object_ref: int) -> int:
    slots = record["steps"][-1]["entity_slots"]
    slot = next(s for s in slots if s["kind"] == "object" and s["identity_ref"] == object_ref)
    field = slot["fields"]["room"]
    if field["status"] != "value":
        raise ValueError("Final object room is unknown")
    return field["value_ref"]


def make_pairs(records: list[dict]) -> list[dict]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for record in records:
        grouped[(record["family_id"], record["surface_variant"], record["paraphrase"])].append(record)
    pairs = []
    for key, members in sorted(grouped.items()):
        if len(members) != 2 or {m["family_member"] for m in members} != {"context_0", "context_1"}:
            raise ValueError(f"Expected exactly two counterfactual members for {key}")
        a, b = sorted(members, key=lambda m: m["family_member"])
        if a["steps"][-1]["sentence"] != b["steps"][-1]["sentence"]:
            raise ValueError(f"Counterfactual final sentences differ for {key}")
        a_entities = {(e["ref"], e["kind"]): e["surface"] for e in a["entities"]}
        b_entities = {(e["ref"], e["kind"]): e["surface"] for e in b["entities"]}
        # Refs follow first mention and may change order across stories. Match by surface.
        a_objects = {e["surface"]: e["ref"] for e in a["entities"] if e["kind"] == "object"}
        b_objects = {e["surface"]: e["ref"] for e in b["entities"] if e["kind"] == "object"}
        if set(a_objects) != set(b_objects):
            raise ValueError(f"Object names differ for {key}")
        a_rooms = {e["ref"]: e["surface"] for e in a["entities"] if e["kind"] == "room"}
        b_rooms = {e["ref"]: e["surface"] for e in b["entities"] if e["kind"] == "room"}
        candidates = []
        for name in sorted(a_objects):
            a_room = a_rooms[room_for_object(a, a_objects[name])]
            b_room = b_rooms[room_for_object(b, b_objects[name])]
            if a_room != b_room:
                candidates.append((name, a_room, b_room))
        if not candidates:
            raise ValueError(f"No object with different final rooms for {key}")
        # The final event's object is the most direct target when available.
        event_object = a["steps"][-1]["event_slot"]["fields"]["object"]
        event_name = a_entities.get((event_object.get("value_ref"), "object"))
        name, a_room, b_room = next((c for c in candidates if c[0] == event_name), candidates[0])
        pairs.append({"key": key, "a": a, "b": b, "object": name,
                      "a_room": a_room, "b_room": b_room})
    return pairs


def prompt_for(story: str, object_name: str) -> str:
    return f"{story}\nQuestion: Where is the {object_name}?\nAnswer:\n"


def encoded_with_boundary(tokenizer, text: str, boundary: int) -> tuple[list[int], int]:
    """Encode a story alone and return its last real token as the patch position."""
    encoded = tokenizer(text, add_special_tokens=True, return_offsets_mapping=True,
                        truncation=False)
    offsets = encoded["offset_mapping"]
    matches = [i for i, (start, end) in enumerate(offsets) if start < end and end == boundary]
    if not matches:
        raise ValueError(f"No token ends at character boundary {boundary}")
    position = matches[-1]
    # A tokenizer may append a special token; it is not part of the story text.
    return encoded["input_ids"][:position + 1], position


def answer_ids(tokenizer, prompt: str, answer: str,
               boundary: int) -> tuple[list[int], list[int], int]:
    """Concatenate tokenized story, question and answer without boundary retokenization."""
    story_ids, position = encoded_with_boundary(tokenizer, prompt[:boundary], boundary)
    question_ids = tokenizer(prompt[boundary:], add_special_tokens=False).input_ids
    candidate_ids = tokenizer(answer, add_special_tokens=False).input_ids
    if not question_ids or not candidate_ids:
        raise ValueError("Question and answer must each contain tokens")
    answer_start = len(story_ids) + len(question_ids)
    return (story_ids + question_ids + candidate_ids,
            list(range(answer_start, answer_start + len(candidate_ids))), position)


def capture_states(model, ids: list[int], position: int, layers: list[int], device: str):
    saved = {}
    handles = []
    for layer in layers:
        def capture(_module, _inputs, output, layer=layer):
            hidden = output[0] if isinstance(output, tuple) else output
            saved[layer] = hidden[0, position].detach().clone()
        handles.append(model.model.layers[layer].register_forward_hook(capture))
    try:
        with torch.inference_mode():
            model(input_ids=torch.tensor([ids], device=device), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    if set(saved) != set(layers):
        raise RuntimeError("Some source states were not captured")
    return saved


def score_answer(model, tokenizer, prompt: str, answer: str, boundary: int,
                 layer: int | None, vector: torch.Tensor | None, device: str) -> float:
    ids, answer_positions, position = answer_ids(tokenizer, prompt, answer, boundary)
    handle = None
    if layer is not None:
        if vector is None:
            raise ValueError("A swap layer requires a source vector")
        def patch(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            changed = hidden.clone()
            changed[0, position] = vector.to(device=hidden.device, dtype=hidden.dtype)
            return (changed, *output[1:]) if isinstance(output, tuple) else changed
        handle = model.model.layers[layer].register_forward_hook(patch)
    try:
        with torch.inference_mode():
            logits = model(input_ids=torch.tensor([ids], device=device), use_cache=False).logits[0].float()
            log_probs = logits.log_softmax(-1)
            values = [log_probs[index - 1, ids[index]] for index in answer_positions]
            return float(torch.stack(values).mean())
    finally:
        if handle is not None:
            handle.remove()


def score_margin(model, tokenizer, story: str, object_name: str, source_room: str,
                 target_room: str, boundary: int, layer: int | None,
                 vector: torch.Tensor | None, device: str) -> float:
    return score_pair(model, tokenizer, story, object_name, source_room,
                      target_room, boundary, layer, vector, device)["margin"]


def score_pair(model, tokenizer, story: str, object_name: str, source_room: str,
               target_room: str, boundary: int, layer: int | None,
               vector: torch.Tensor | None, device: str) -> dict[str, float]:
    prompt = prompt_for(story, object_name)
    source = score_answer(model, tokenizer, prompt, source_room, boundary, layer, vector, device)
    target = score_answer(model, tokenizer, prompt, target_room, boundary, layer, vector, device)
    return {"source_logprob": source, "target_logprob": target, "margin": source - target}


def load_model(args, manifest):
    source = str(Path(args.model).expanduser()) if Path(args.model).expanduser().is_dir() else args.model
    kwargs = {"local_files_only": not args.allow_download}
    if source == MODEL:
        kwargs["revision"] = args.revision
    tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True, **kwargs)
    if not tokenizer.is_fast:
        raise ValueError("Fast tokenizer with offsets is required")
    model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.bfloat16, **kwargs).to(args.device)
    checkpoint_hash = None
    checkpoint_seed = None
    if args.variant != "base":
        checkpoint_hash = sha256(args.checkpoint)
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        config = saved["config"]
        if (config["variant"] != args.variant or config["model"] != args.model
                or config["revision"] != args.revision
                or config["data_sha256"] != manifest["splits"]["adapter_train"]["sha256"]):
            raise ValueError("Checkpoint variant, model, revision, or dataset mismatch")
        if args.variant == "aux" and config.get("decoder_layer_index") != primary_layer(len(model.model.layers)):
            raise ValueError("Aux checkpoint was not trained at the pre-registered primary swap layer")
        checkpoint_seed = config["seed"]
        attach_content_lora(model)
        named = dict(model.named_parameters())
        if set(saved["lora_state"]) != {name for name, p in named.items() if p.requires_grad}:
            raise ValueError("LoRA checkpoint keys mismatch")
        with torch.no_grad():
            for name, value in saved["lora_state"].items():
                named[name].copy_(value.to(named[name].device))
    model.eval()
    return model, tokenizer, source, checkpoint_hash, checkpoint_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test_names", "test_compositions",
                                           "test_combined", "test_combined_long"), required=True)
    parser.add_argument("--variant", choices=("base", "lora_only", "aux"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-families", type=int, default=None,
                        help="Development smoke runs only; omit for final tests")
    args = parser.parse_args()
    if (args.variant == "base") != (args.checkpoint is None):
        parser.error("Base needs no checkpoint; adapted variants require one")
    summary_path = args.output.with_suffix(".summary.json")
    if args.output.exists():
        # Older versions opened the final path before the first score and could
        # leave an empty file after a tokenizer-boundary error.
        if args.output.stat().st_size == 0 and not summary_path.exists():
            args.output.unlink()
        else:
            parser.error("Output already exists")
    if summary_path.exists():
        parser.error("Summary already exists")
    temporary_output = args.output.with_name(args.output.name + ".partial")
    if temporary_output.exists():
        parser.error(f"Incomplete temporary output exists: {temporary_output}")
    if args.max_families is not None and args.max_families < 1:
        parser.error("--max-families must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA GPU required")
    manifest_path = args.dataset_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    data_path = args.dataset_dir / f"{args.split}.jsonl"
    if (hashlib.sha256((Path(__file__).parent / "generate_dataset.py").read_bytes()).hexdigest()
            != manifest["generator_sha256"] or sha256(data_path) != manifest["splits"][args.split]["sha256"]):
        parser.error("Dataset or generator hash mismatch")
    records = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines()]
    pairs = make_pairs(records)
    if args.max_families is not None:
        selected = {pair["key"][0] for pair in pairs[:args.max_families]}
        pairs = [pair for pair in pairs if pair["key"][0] in selected]
    model, tokenizer, source, checkpoint_hash, checkpoint_seed = load_model(args, manifest)
    layers = default_layers(len(model.model.layers))
    primary = primary_layer(len(model.model.layers))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with temporary_output.open("w", encoding="utf-8") as out:
        for pair in pairs:
            members = (("a_to_b", pair["a"], pair["b"], pair["a_room"], pair["b_room"]),
                       ("b_to_a", pair["b"], pair["a"], pair["b_room"], pair["a_room"]))
            for direction, donor, target, source_room, target_room in members:
                source_ids, source_pos = encoded_with_boundary(tokenizer, donor["text"], len(donor["text"]))
                source_vectors = capture_states(model, source_ids, source_pos, layers, args.device)
                target_ids, target_pos = encoded_with_boundary(tokenizer, target["text"], len(target["text"]))
                self_vectors = capture_states(model, target_ids, target_pos, layers, args.device)
                clean = score_pair(model, tokenizer, target["text"], pair["object"],
                                   source_room, target_room, len(target["text"]), None, None, args.device)
                for layer in layers:
                    swapped = score_pair(model, tokenizer, target["text"], pair["object"],
                                         source_room, target_room, len(target["text"]),
                                         layer, source_vectors[layer], args.device)
                    own = score_pair(model, tokenizer, target["text"], pair["object"],
                                     source_room, target_room, len(target["text"]),
                                     layer, self_vectors[layer], args.device)
                    row = {"family_id": pair["key"][0], "surface_variant": pair["key"][1],
                           "paraphrase": pair["key"][2], "direction": direction,
                           "object": pair["object"], "source_room": source_room,
                           "target_room": target_room, "layer": layer,
                           "clean_margin": clean["margin"], "swap_margin": swapped["margin"],
                           "self_margin": own["margin"],
                           "clean_source_logprob": clean["source_logprob"],
                           "clean_target_logprob": clean["target_logprob"],
                           "swap_source_logprob": swapped["source_logprob"],
                           "swap_target_logprob": swapped["target_logprob"],
                           "effect": swapped["margin"] - clean["margin"],
                           "self_effect": own["margin"] - clean["margin"],
                           "clean_correct": clean["margin"] < 0}
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out.flush()
                    rows.append(row)
    report = {"variant": args.variant, "split": args.split, "model": source,
              "revision": args.revision, "dataset_sha256": sha256(data_path),
              "manifest_sha256": sha256(manifest_path), "checkpoint_sha256": checkpoint_hash,
              "checkpoint_seed": checkpoint_seed, "layers_zero_based": layers,
              "primary_layer_zero_based": primary,
              "layer_selection": list(DEPTH_FRACTIONS), "prompt": "Question: Where is the {object}? / Answer:",
              "score": "mean answer-token log probability; source minus target room",
              "families": len({row["family_id"] for row in rows}), "rows": len(rows),
              "by_layer": {str(layer): {
                  "mean_effect": sum(r["effect"] for r in rows if r["layer"] == layer) / sum(r["layer"] == layer for r in rows),
                  "mean_self_effect": sum(r["self_effect"] for r in rows if r["layer"] == layer) / sum(r["layer"] == layer for r in rows),
                  "clean_accuracy": sum(r["clean_correct"] for r in rows if r["layer"] == layer) / sum(r["layer"] == layer for r in rows),
                  "by_direction": {direction: {
                      "mean_effect": sum(r["effect"] for r in rows if r["layer"] == layer and r["direction"] == direction)
                      / sum(r["layer"] == layer and r["direction"] == direction for r in rows),
                      "mean_source_logprob_change": sum(r["swap_source_logprob"] - r["clean_source_logprob"]
                      for r in rows if r["layer"] == layer and r["direction"] == direction)
                      / sum(r["layer"] == layer and r["direction"] == direction for r in rows),
                  } for direction in ("a_to_b", "b_to_a")},
              } for layer in layers}}
    temporary_summary = summary_path.with_name(summary_path.name + ".partial")
    temporary_summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary_output.replace(args.output)
    temporary_summary.replace(summary_path)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
