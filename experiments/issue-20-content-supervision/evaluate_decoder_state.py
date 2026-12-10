#!/usr/bin/env python3
"""Evaluate the saved Aux decoder on final states of plain, unseen stories."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import torch

from content_decoder import ContentDecoder
from data import KIND_TO_ID, STATE_FIELD_NAMES, STATUS_TO_ID, StoryDataset
from evaluate_state_swap import load_model
from run_training import MODEL, REVISION, sha256


ID_TO_KIND = {value: key for key, value in KIND_TO_ID.items()}
ID_TO_STATUS = {value: key for key, value in STATUS_TO_ID.items()}


def decode_slots(predictions: dict[str, torch.Tensor]) -> list[dict]:
    """Decode one final sentence without using gold slots to assign identities."""
    result = []
    slot_count = predictions["slot_exists"].shape[2]
    for index in range(slot_count):
        if int(predictions["slot_exists"][0, 0, index].argmax()) != 1:
            continue
        fields = {}
        for field_index, name in enumerate(STATE_FIELD_NAMES):
            status = ID_TO_STATUS[int(predictions["state_status"][0, 0, index, field_index].argmax())]
            field = {"status": status}
            if status == "value":
                field["value_ref"] = int(predictions["state_value"][0, 0, index, field_index].argmax())
            fields[name] = field
        result.append({"kind": ID_TO_KIND[int(predictions["kind"][0, 0, index].argmax())],
                       "identity_ref": int(predictions["identity"][0, 0, index].argmax()),
                       "fields": fields})
    return result


def field_matches(predicted: dict | None, gold: dict, field_name: str) -> bool:
    if predicted is None:
        return False
    actual = predicted["fields"][field_name]
    expected = gold["fields"][field_name]
    return (actual["status"] == expected["status"] and
            (expected["status"] != "value" or actual.get("value_ref") == expected["value_ref"]))


def score_final_state(predicted: list[dict], record: dict) -> tuple[Counter, dict]:
    """Score entity identities and fields, counting missing/duplicate slots as errors."""
    gold = record["steps"][-1]["entity_slots"]
    by_key = defaultdict(list)
    for slot in predicted:
        by_key[(slot["kind"], slot["identity_ref"])].append(slot)
    counts = Counter(stories=1, entities=len(gold), object_rooms=0, person_rooms=0,
                     object_holders=0, object_containers=0, state_fields=0,
                     correct_entities=0, correct_object_rooms=0, correct_person_rooms=0,
                     correct_object_holders=0, correct_object_containers=0,
                     correct_state_fields=0)
    all_fields_correct = True
    all_object_rooms_correct = True
    entity_results = []
    surfaces = {entry["ref"]: entry["surface"] for entry in record["entities"]}
    for slot in gold:
        matches = by_key[(slot["kind"], slot["identity_ref"])]
        found = len(matches) == 1
        actual = matches[0] if found else None
        counts["correct_entities"] += found
        checks = {}
        for field_name in STATE_FIELD_NAMES:
            correct = field_matches(actual, slot, field_name)
            checks[field_name] = correct
            counts["state_fields"] += 1
            counts["correct_state_fields"] += correct
            all_fields_correct &= correct
            if field_name == "room":
                key = "object_rooms" if slot["kind"] == "object" else "person_rooms"
            elif slot["kind"] == "object":
                key = "object_holders" if field_name == "holder" else "object_containers"
            else:
                continue
            counts[key] += 1
            counts["correct_" + key] += correct
            if key == "object_rooms":
                all_object_rooms_correct &= correct
        entity_results.append({"kind": slot["kind"],
                               "identity_ref": slot["identity_ref"],
                               "identity_surface": surfaces[slot["identity_ref"]],
                               "field_correct": checks,
                               "gold_fields": slot["fields"],
                               "predicted_fields": actual["fields"] if actual else None})
    exact = (all_fields_correct and len(predicted) == len(gold)
             and all(len(by_key[(slot["kind"], slot["identity_ref"])]) == 1 for slot in gold))
    counts["exact_final_states"] += exact
    counts["all_object_rooms_correct"] += all_object_rooms_correct
    details = {"id": record["id"], "family_id": record["family_id"],
               "exact_final_state": exact, "all_object_rooms_correct": all_object_rooms_correct,
               "references": surfaces, "entities": entity_results,
               "predicted_slots": predicted}
    return counts, details


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("adapter_train", "validation", "test_names",
                                           "test_compositions", "test_combined",
                                           "test_combined_long"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="Summary JSON; per-story results use the same stem with .jsonl")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-examples", type=int, default=None)
    args = parser.parse_args()
    if args.max_examples is not None and args.max_examples < 1:
        parser.error("--max-examples must be positive")
    if args.output.suffix != ".json":
        parser.error("--output must end in .json")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA GPU required")
    details_path = args.output.with_suffix(".jsonl")
    temporary_details = details_path.with_name(details_path.name + ".partial")
    for path in (args.output, details_path, temporary_details):
        if path.exists():
            parser.error(f"Output already exists: {path}")
    manifest_path = args.dataset_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    data_path = args.dataset_dir / f"{args.split}.jsonl"
    if (hashlib.sha256((Path(__file__).parent / "generate_dataset.py").read_bytes()).hexdigest()
            != manifest["generator_sha256"] or
            sha256(data_path) != manifest["splits"][args.split]["sha256"]):
        parser.error("Dataset or generator hash mismatch")
    args.variant, args.allow_download = "aux", False
    model, tokenizer, source, checkpoint_hash, checkpoint_seed = load_model(args, manifest)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    if checkpoint["decoder_state"] is None:
        raise ValueError("Aux checkpoint has no decoder_state")
    layer = checkpoint["config"]["decoder_layer_index"]
    decoder = ContentDecoder(model.config.hidden_size).to(args.device)
    decoder.load_state_dict(checkpoint["decoder_state"], strict=True)
    decoder.eval()
    del checkpoint
    # The checkpoint's layer was already validated by load_model.
    dataset = StoryDataset(data_path, tokenizer)
    limit = min(len(dataset), args.max_examples or len(dataset))
    counts = Counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with temporary_details.open("w", encoding="utf-8") as handle:
        for index in range(limit):
            record = dataset[index]
            ids = torch.tensor([record["input_ids"]], device=args.device)
            with torch.inference_mode():
                outputs = model(input_ids=ids, output_hidden_states=True, use_cache=False)
                final_position = record["sentence_end_indices"][-1]
                hidden = outputs.hidden_states[layer + 1][:, final_position:final_position + 1]
                predictions = {name: values.cpu() for name, values in decoder(hidden).items()}
            predicted = decode_slots(predictions)
            update, details = score_final_state(predicted, record)
            counts.update(update)
            handle.write(json.dumps(details, ensure_ascii=False) + "\n")
            handle.flush()
    metric_names = ("entities", "object_rooms", "person_rooms", "object_holders",
                    "object_containers", "state_fields", "exact_final_states",
                    "all_object_rooms_correct")
    rates = {}
    for name in metric_names:
        story_level = name in ("exact_final_states", "all_object_rooms_correct")
        correct = counts[name] if story_level else counts["correct_" + name]
        total = counts["stories"] if story_level else counts[name]
        rates[name] = {"correct": correct, "total": total,
                       "accuracy": correct / total if total else None}
    report = {"variant": "aux", "split": args.split, "model": source,
              "revision": args.revision, "checkpoint_sha256": checkpoint_hash,
              "checkpoint_seed": checkpoint_seed, "dataset_sha256": sha256(data_path),
              "manifest_sha256": sha256(manifest_path), "decoder_layer_zero_based": layer,
              "input": "plain story; final sentence hidden state; no question or answer options",
              "stories": limit, "metrics": rates, "details": str(details_path)}
    temporary_summary = args.output.with_name(args.output.name + ".partial")
    temporary_summary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                 encoding="utf-8")
    temporary_details.replace(details_path)
    temporary_summary.replace(args.output)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
