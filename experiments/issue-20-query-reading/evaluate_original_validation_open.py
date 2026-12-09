#!/usr/bin/env python3
"""Greedy room-name answers on issue #20's original validation stories."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import torch

ISSUE20_DIR = Path(__file__).resolve().parents[1] / "issue-20-content-supervision"
sys.path.insert(0, str(ISSUE20_DIR))
from evaluate_state_swap import load_model, make_pairs, story_prefix_and_question
from run_training import MODEL, REVISION, sha256


def parse_answer(text: str, rooms: list[str]) -> dict:
    """Report a strict room-only answer and the first room mentioned anywhere."""
    choices = sorted(rooms, key=len, reverse=True)
    alternatives = "|".join(re.escape(room) for room in choices)
    room_pattern = re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE)
    matches = list(room_pattern.finditer(text))
    first_room = next((room for room in rooms
                       if matches and matches[0].group().casefold() == room.casefold()), None)
    strict_pattern = re.compile(
        rf"^\s*(?:the\s+)?(?P<room>{alternatives})\s*[.!?]?\s*$", re.IGNORECASE
    )
    strict_match = strict_pattern.fullmatch(text)
    strict_room = next((room for room in rooms
                        if strict_match and strict_match.group("room").casefold() == room.casefold()), None)
    return {"strict_room": strict_room, "first_mentioned_room": first_room,
            "room_mentions": [match.group() for match in matches]}


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def summarize(output_dir: Path, expected_families: int) -> dict:
    paths = sorted((output_dir / "pairs").glob("*.json"))
    if len(paths) != expected_families:
        raise ValueError(f"Expected {expected_families} pair results, found {len(paths)}")
    rows = [row for path in paths for row in json.loads(path.read_text(encoding="utf-8"))["rows"]]
    if len(rows) != expected_families * 2:
        raise ValueError("A pair result must contain exactly two answers")
    summary = {
        "families": expected_families, "questions": len(rows),
        "strict_correct": sum(row["strict_correct"] for row in rows),
        "first_mention_correct": sum(row["first_mention_correct"] for row in rows),
        "no_room_mentioned": sum(row["first_mentioned_room"] is None for row in rows),
        "multiple_room_mentions": sum(len(row["room_mentions"]) > 1 for row in rows),
    }
    atomic_json(output_dir / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("datasets/issue-20-v2"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("runs/issue-20/original-validation-open-room"))
    parser.add_argument("--max-families", type=int, default=None,
                        help="For a smoke run; omit for all 500 validation families")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()
    if args.max_families is not None and args.max_families < 1:
        parser.error("--max-families must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA GPU required")

    data_path = args.dataset_dir / "validation.jsonl"
    dataset_manifest = json.loads((args.dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    generator_path = ISSUE20_DIR / "generate_dataset.py"
    if (sha256(data_path) != dataset_manifest["splits"]["validation"]["sha256"] or
            sha256(generator_path) != dataset_manifest["generator_sha256"]):
        parser.error("Original validation dataset or generator hash mismatch")
    records = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines()]
    pairs = make_pairs(records)
    if args.max_families is not None:
        pairs = pairs[:args.max_families]
    if not pairs:
        parser.error("No validation pairs found")

    args.variant = "base"
    args.checkpoint = None
    model, tokenizer, source, _, _ = load_model(args, dataset_manifest)
    if not tokenizer.is_fast:
        parser.error("The original prompt builder requires a fast tokenizer")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_manifest = {
        "model": source, "revision": args.revision, "dataset_sha256": sha256(data_path),
        "dataset_manifest_sha256": sha256(args.dataset_dir / "manifest.json"),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "families": len(pairs), "family_ids": [pair["key"][0] for pair in pairs],
        "prompt_style": "chat_room", "decoding": "greedy", "max_new_tokens": 24,
        "scoring": "strict room-only and first room mentioned in generated text",
    }
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != output_manifest:
            parser.error("Existing output manifest differs; use another output directory")
    else:
        if any(args.output_dir.iterdir()):
            parser.error("Output directory is nonempty but has no manifest")
        atomic_json(manifest_path, output_manifest)
    pair_dir = args.output_dir / "pairs"
    pair_dir.mkdir(exist_ok=True)
    for pair_index, pair in enumerate(pairs):
        output_path = pair_dir / f"{pair_index:04d}-{pair['key'][0]}.json"
        if output_path.exists():
            continue
        rows = []
        for record, correct_room in ((pair["a"], pair["a_room"]),
                                     (pair["b"], pair["b_room"])):
            story_ids, _, question_ids = story_prefix_and_question(
                tokenizer, record["text"], pair["object"], "chat_room"
            )
            prompt_ids = story_ids + question_ids
            inputs = torch.tensor([prompt_ids], device=args.device)
            with torch.inference_mode():
                generated = model.generate(
                    input_ids=inputs, max_new_tokens=24, do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            answer = tokenizer.decode(generated[0, len(prompt_ids):], skip_special_tokens=True)
            rooms = [entity["surface"] for entity in record["entities"]
                     if entity["kind"] == "room"]
            parsed = parse_answer(answer, rooms)
            rows.append({
                "family_id": pair["key"][0], "member": record["family_member"],
                "story_id": record["story_id"], "object": pair["object"],
                "correct_room": correct_room, "rooms": rooms,
                "raw_answer": answer, **parsed,
                "strict_correct": parsed["strict_room"] == correct_room,
                "first_mention_correct": parsed["first_mentioned_room"] == correct_room,
            })
        atomic_json(output_path, {"pair_index": pair_index, "family_id": pair["key"][0],
                                  "rows": rows})
        print(f"[{pair_index + 1}/{len(pairs)}] complete", flush=True)
    summary = summarize(args.output_dir, len(pairs))
    print(f"Strict room-only: {summary['strict_correct']}/{summary['questions']}")
    print(f"First room mentioned: {summary['first_mention_correct']}/{summary['questions']}")


if __name__ == "__main__":
    main()
