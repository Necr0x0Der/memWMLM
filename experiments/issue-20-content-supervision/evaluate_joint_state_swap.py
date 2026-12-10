#!/usr/bin/env python3
"""Exploratory two-layer state swap after the base single-layer evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from evaluate_state_swap import (answer_ids, capture_states, load_model, make_pairs,
                                 story_prefix_and_question)
from run_training import sha256


JOINT_LAYERS = (17, 26)  # Zero-based Qwen3-4B block indices.


def score_answer_joint(model, tokenizer, story: str, object_name: str,
                       answer: str, vectors: dict[int, torch.Tensor], device: str,
                       room_options: tuple[str, str]) -> float:
    ids, answer_positions, position = answer_ids(
        tokenizer, story, object_name, answer, "chat_choice", room_options)
    handles = []
    try:
        for layer in JOINT_LAYERS:
            def patch(_module, _inputs, output, layer=layer):
                hidden = output[0] if isinstance(output, tuple) else output
                changed = hidden.clone()
                changed[0, position] = vectors[layer].to(device=hidden.device,
                                                          dtype=hidden.dtype)
                return (changed, *output[1:]) if isinstance(output, tuple) else changed
            handles.append(model.model.layers[layer].register_forward_hook(patch))
        with torch.inference_mode():
            logits = model(input_ids=torch.tensor([ids], device=device),
                           use_cache=False).logits[0].float()
            log_probs = logits.log_softmax(-1)
            return float(torch.stack([log_probs[index - 1, ids[index]]
                                      for index in answer_positions]).mean())
    finally:
        for handle in handles:
            handle.remove()


def score_pair_joint(model, tokenizer, story: str, object_name: str,
                     source_room: str, target_room: str,
                     vectors: dict[int, torch.Tensor], device: str) -> dict[str, float]:
    options = tuple(sorted((source_room, target_room)))
    source_answer = "A" if source_room == options[0] else "B"
    target_answer = "A" if target_room == options[0] else "B"
    source = score_answer_joint(model, tokenizer, story, object_name, source_answer,
                                vectors, device, options)
    target = score_answer_joint(model, tokenizer, story, object_name, target_answer,
                                vectors, device, options)
    return {"source_logprob": source, "target_logprob": target,
            "margin": source - target}


def row_key(row: dict) -> tuple:
    return (row["family_id"], row["surface_variant"], row["paraphrase"],
            row["direction"])


def load_single_results(path: Path, dataset_hash: str, model_name: str,
                        revision: str) -> tuple[dict[tuple, dict[int, dict]], dict]:
    summary_path = path.with_suffix(".summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (summary["variant"] != "base" or summary["prompt_style"] != "chat_choice"
            or summary["dataset_sha256"] != dataset_hash
            or summary["revision"] != revision or summary["model"] != model_name):
        raise ValueError("Single-layer results use a different model, dataset or prompt")
    if not set(JOINT_LAYERS).issubset(summary["layers_zero_based"]):
        raise ValueError("Single-layer results lack a joint-swap comparison layer")
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["layer"] not in JOINT_LAYERS:
            continue
        by_layer = rows.setdefault(row_key(row), {})
        if row["layer"] in by_layer:
            raise ValueError("Duplicate single-layer result")
        by_layer[row["layer"]] = row
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test_names", "test_compositions",
                                           "test_combined", "test_combined_long"), required=True)
    parser.add_argument("--single-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-families", type=int, default=None)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA GPU required")
    if args.max_families is not None and args.max_families < 1:
        parser.error("--max-families must be positive")
    if args.output.exists() or args.output.with_suffix(".summary.json").exists():
        parser.error("Output already exists")
    temporary_output = args.output.with_name(args.output.name + ".partial")
    if temporary_output.exists():
        parser.error(f"Incomplete temporary output exists: {temporary_output}")
    dataset_path = args.dataset_dir / f"{args.split}.jsonl"
    dataset_hash = sha256(dataset_path)
    from run_training import MODEL, REVISION
    args.model = args.model or MODEL
    args.revision = args.revision or REVISION
    single, single_summary = load_single_results(
        args.single_results, dataset_hash, args.model, args.revision)
    manifest = json.loads((args.dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["splits"][args.split]["sha256"] != dataset_hash:
        parser.error("Dataset hash mismatch")
    records = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines()]
    pairs = make_pairs(records)
    if args.max_families is not None:
        selected = {pair["key"][0] for pair in pairs[:args.max_families]}
        pairs = [pair for pair in pairs if pair["key"][0] in selected]
    args.variant, args.checkpoint, args.allow_download = "base", None, False
    model, tokenizer, _, _, _ = load_model(args, manifest)
    if len(model.model.layers) <= max(JOINT_LAYERS):
        parser.error("Model has too few layers for the fixed 17+26 intervention")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with temporary_output.open("w", encoding="utf-8") as handle:
        for pair in pairs:
            members = (("a_to_b", pair["a"], pair["b"], pair["a_room"], pair["b_room"]),
                       ("b_to_a", pair["b"], pair["a"], pair["b_room"], pair["a_room"]))
            for direction, donor, target, source_room, target_room in members:
                key = (*pair["key"], direction)
                earlier = single.get(key)
                if earlier is None or set(earlier) != set(JOINT_LAYERS):
                    raise ValueError(f"Missing single-layer results for {key}")
                if any(row["source_room"] != source_room or row["target_room"] != target_room
                       or row["object"] != pair["object"] for row in earlier.values()):
                    raise ValueError(f"Single-layer pair differs for {key}")
                options = tuple(sorted((source_room, target_room)))
                donor_ids, donor_pos, _ = story_prefix_and_question(
                    tokenizer, donor["text"], pair["object"], "chat_choice", options)
                target_ids, target_pos, _ = story_prefix_and_question(
                    tokenizer, target["text"], pair["object"], "chat_choice", options)
                donor_vectors = capture_states(model, donor_ids, donor_pos,
                                               list(JOINT_LAYERS), args.device)
                own_vectors = capture_states(model, target_ids, target_pos,
                                             list(JOINT_LAYERS), args.device)
                swapped = score_pair_joint(model, tokenizer, target["text"], pair["object"],
                                           source_room, target_room, donor_vectors, args.device)
                own = score_pair_joint(model, tokenizer, target["text"], pair["object"],
                                       source_room, target_room, own_vectors, args.device)
                clean_margin = earlier[JOINT_LAYERS[0]]["clean_margin"]
                if abs(clean_margin - earlier[JOINT_LAYERS[1]]["clean_margin"]) > 1e-4:
                    raise ValueError(f"Single-layer clean margins differ for {key}")
                row = {"family_id": key[0], "surface_variant": key[1], "paraphrase": key[2],
                       "direction": direction, "object": pair["object"],
                       "source_room": source_room, "target_room": target_room,
                       "layers_zero_based": list(JOINT_LAYERS), "prompt_style": "chat_choice",
                       "clean_margin": clean_margin, "swap_margin": swapped["margin"],
                       "self_margin": own["margin"],
                       "swap_source_logprob": swapped["source_logprob"],
                       "swap_target_logprob": swapped["target_logprob"],
                       "effect": swapped["margin"] - clean_margin,
                       "self_effect": own["margin"] - clean_margin,
                       "single_17_effect": earlier[17]["effect"],
                       "single_26_effect": earlier[26]["effect"],
                       "clean_correct": clean_margin < 0}
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                rows.append(row)
    count = len(rows)
    summary = {"variant": "base", "split": args.split, "prompt_style": "chat_choice",
               "layers_zero_based": list(JOINT_LAYERS), "rows": count,
               "families": len({row["family_id"] for row in rows}),
               "dataset_sha256": dataset_hash,
               "single_results": str(args.single_results),
               "single_results_sha256": sha256(args.single_results),
               "single_summary_sha256": sha256(args.single_results.with_suffix(".summary.json")),
               "single_model": single_summary["model"], "revision": args.revision,
               "mean_joint_effect": sum(row["effect"] for row in rows) / count,
               "mean_single_17_effect": sum(row["single_17_effect"] for row in rows) / count,
               "mean_single_26_effect": sum(row["single_26_effect"] for row in rows) / count,
               "mean_joint_self_effect": sum(row["self_effect"] for row in rows) / count,
               "by_direction": {direction: {
                   "mean_joint_effect": sum(row["effect"] for row in rows
                                            if row["direction"] == direction) /
                                        sum(row["direction"] == direction for row in rows),
                   "joint_new_donor_flips": sum(
                       row["clean_margin"] < 0 < row["swap_margin"] for row in rows
                       if row["direction"] == direction),
               } for direction in ("a_to_b", "b_to_a")},
               "joint_new_donor_flips": sum(row["clean_margin"] < 0 < row["swap_margin"]
                                            for row in rows),
               "joint_self_new_donor_flips": sum(row["clean_margin"] < 0 < row["self_margin"]
                                                 for row in rows),
               "single_17_new_donor_flips": sum(
                   row["clean_margin"] < 0 < row["clean_margin"] + row["single_17_effect"]
                   for row in rows)}
    summary_path = args.output.with_suffix(".summary.json")
    temporary_summary = summary_path.with_name(summary_path.name + ".partial")
    temporary_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary_output.replace(args.output)
    temporary_summary.replace(summary_path)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
