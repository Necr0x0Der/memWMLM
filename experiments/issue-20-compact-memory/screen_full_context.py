#!/usr/bin/env python3
"""Screen candidate pairs using Qwen's answers with the full story in context."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "issue-20-content-supervision"))
sys.path.insert(0, str(HERE.parent / "issue-20-query-reading"))
from evaluate_state_swap import load_model
from evaluate_original_validation_open import parse_answer
from generate_candidates import SCHEMA, SOURCE_GENERATOR, sha256
from run_training import MODEL, REVISION


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def prompts(question: dict) -> tuple[str, str]:
    name = question["entity"]
    subject = name if question["kind"] == "person" else f"the {name}"
    return (question["question"], f"Where is {subject} now? Name the room.")


def answer(model, tokenizer, story: str, question: str, rooms: list[str],
           device: str) -> dict:
    task = (f"Story:\n{story}\n\nQuestion: {question}\n"
            "Answer with exactly one room name, not a person's name.")
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": task}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False,
        return_tensors="pt",
    )
    ids = encoded["input_ids"].to(device)
    with torch.inference_mode():
        result = model.generate(
            input_ids=ids, max_new_tokens=24, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            output_scores=True, return_dict_in_generate=True,
        )
    new_ids = result.sequences[0, ids.shape[1]:]
    response = tokenizer.decode(new_ids, skip_special_tokens=True)
    parsed = parse_answer(response, rooms)
    special_ids = set(tokenizer.all_special_ids)
    logprobs = [float(scores[0].float().log_softmax(-1)[int(token)])
                for token, scores in zip(new_ids, result.scores)
                if int(token) not in special_ids]
    mean_probability = math.exp(sum(logprobs) / len(logprobs)) if logprobs else 0.0
    return {"question": question, "raw_answer": response, **parsed,
            "mean_generated_token_probability": mean_probability}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path,
                        default=Path("datasets/issue-20-compact-memory-candidates"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("runs/issue-20-compact-memory/full-context-screen"))
    parser.add_argument("--max-pairs", type=int, default=None,
                        help="Smoke run; omit for all candidate pairs")
    parser.add_argument("--min-mean-token-prob", type=float, default=0.5)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()
    if args.max_pairs is not None and args.max_pairs < 1:
        parser.error("--max-pairs must be positive")
    if not 0 <= args.min_mean_token_prob <= 1:
        parser.error("--min-mean-token-prob must be between 0 and 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA GPU required")
    data_path = args.dataset_dir / "data.jsonl"
    data_manifest = json.loads((args.dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    if (data_manifest["schema_version"] != SCHEMA or
            data_manifest["data_sha256"] != sha256(data_path) or
            data_manifest["generator_sha256"] != sha256(HERE / "generate_candidates.py") or
            data_manifest["source_generator_sha256"] != sha256(SOURCE_GENERATOR)):
        parser.error("Candidate dataset or generator hash mismatch")
    records = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines()]
    if len(records) != 2 * data_manifest["pairs"]:
        parser.error("Candidate row count mismatch")
    pairs = [records[i:i + 2] for i in range(0, len(records), 2)]
    if args.max_pairs is not None:
        pairs = pairs[:args.max_pairs]
    args.variant = "base"
    args.checkpoint = None
    model, tokenizer, source, _, _ = load_model(args, data_manifest)
    run_manifest = {
        "model": source, "revision": args.revision,
        "dataset_sha256": sha256(data_path), "dataset_manifest_sha256": sha256(args.dataset_dir / "manifest.json"),
        "script_sha256": sha256(Path(__file__)), "pairs": len(pairs),
        "family_ids": [pair[0]["family_id"] for pair in pairs],
        "prompt_variants": 2, "question_role": "transferred_object",
        "decoding": "greedy", "max_new_tokens": 24,
        "min_mean_generated_token_probability": args.min_mean_token_prob,
        "selection_rule": "both members correct under both phrasings and above probability threshold",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != run_manifest:
            parser.error("Existing output manifest differs; choose another output directory")
    else:
        if any(args.output_dir.iterdir()):
            parser.error("Output directory is nonempty but has no manifest")
        atomic_json(manifest_path, run_manifest)
    pair_dir = args.output_dir / "pairs"
    pair_dir.mkdir(exist_ok=True)
    for pair_index, pair in enumerate(pairs):
        path = pair_dir / f"{pair_index:04d}-{pair[0]['family_id']}.json"
        if path.exists():
            continue
        rows = []
        for record in pair:
            question = next(q for q in record["questions"] if q["role"] == "transferred_object")
            rooms = [entity["surface"] for entity in record["entities"]
                     if entity["kind"] == "room"]
            for phrasing, text in enumerate(prompts(question)):
                result = answer(model, tokenizer, record["text"], text, rooms, args.device)
                rows.append({
                    "member": record["family_member"], "story_id": record["story_id"],
                    "phrasing": phrasing, "correct_room": question["answer"],
                    "correct": result["strict_room"] == question["answer"], **result,
                })
        selected = all(row["correct"] and row["mean_generated_token_probability"] >=
                       args.min_mean_token_prob for row in rows)
        atomic_json(path, {"pair_index": pair_index, "family_id": pair[0]["family_id"],
                           "selected": selected, "rows": rows})
        print(f"[{pair_index + 1}/{len(pairs)}] {'selected' if selected else 'rejected'}", flush=True)
    paths = sorted(pair_dir.glob("*.json"))
    if len(paths) != len(pairs):
        raise ValueError(f"Expected {len(pairs)} complete pairs, found {len(paths)}")
    results = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    selected_ids = [result["family_id"] for result in results if result["selected"]]
    summary = {"candidate_pairs": len(pairs), "selected_pairs": len(selected_ids),
               "selected_family_ids": selected_ids,
               "correct_answers": sum(row["correct"] for result in results for row in result["rows"]),
               "total_answers": 4 * len(pairs),
               "note": "Only transferred-object questions were screened; other questions are unscreened."}
    atomic_json(args.output_dir / "summary.json", summary)
    print(f"Selected {len(selected_ids)}/{len(pairs)} pairs")


if __name__ == "__main__":
    main()
