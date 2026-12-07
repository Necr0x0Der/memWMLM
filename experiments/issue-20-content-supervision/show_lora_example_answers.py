#!/usr/bin/env python3
"""Generate LoRA-only answers for the ten stories used in the manual notebook."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from evaluate_state_swap import load_model, make_pairs, story_prefix_and_question
from run_training import MODEL, REVISION, sha256


# family ID, member, object, correct room; copied from the original 10-story
# examples list in Untitled.ipynb. Stories themselves come from test_combined.
EXAMPLES = (
    ("fa0de60cc4661c58e3312c57", "context_1", "folder", "gallery"),
    ("25cb900d0011e3d09addb66f", "context_1", "compass", "observatory"),
    ("cee58ce8b7b1fdbdd6bc1580", "context_0", "glove", "gallery"),
    ("16dd6a275c42ff213303da91", "context_0", "folder", "observatory"),
    ("f47407006a3f65d10858bb07", "context_0", "compass", "gallery"),
    ("b8b363c0cc4faa82cb9a16f4", "context_1", "glove", "archive"),
    ("2341d8447fbaed8ed5b31279", "context_0", "folder", "archive"),
    ("2333aba09e0b077ed4018cba", "context_0", "compass", "observatory"),
    ("ab6d29be0033278af987c622", "context_0", "glove", "observatory"),
    ("56ca5369c2e093ed21a58c4a", "context_0", "compass", "archive"),
)


def select_examples(records: list[dict]) -> list[tuple[dict, str, str, tuple[str, str]]]:
    """Return the notebook stories with their counterfactual room options."""
    indexed = {(record["family_id"], record["family_member"]): record
               for record in records}
    pairs = {pair["key"][0]: pair for pair in make_pairs(records)}
    selected = []
    for family_id, member, object_name, expected_room in EXAMPLES:
        record = indexed[(family_id, member)]
        pair = pairs[family_id]
        if pair["object"] != object_name:
            raise ValueError(f"Question object changed for {family_id}")
        correct_room = pair["a_room"] if member == "context_0" else pair["b_room"]
        if correct_room != expected_room:
            raise ValueError(f"Expected room changed for {family_id}")
        options = tuple(sorted((pair["a_room"], pair["b_room"])))
        selected.append((record, object_name, correct_room, options))
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("datasets/issue-20-v2"))
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("runs/issue-20/lora_only-seed-0/checkpoint.pt"))
    parser.add_argument("--prompt-style", choices=("notebook_room", "chat_choice", "chat_room"),
                        default="notebook_room",
                        help="notebook_room reproduces the open room question; chat_choice matches the A/B evaluator")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA GPU required")
    if args.device == "cuda" and not torch.cuda.is_bf16_supported():
        parser.error("CUDA GPU with BF16 support required")
    manifest_path = args.dataset_dir / "manifest.json"
    data_path = args.dataset_dir / "test_combined.jsonl"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (hashlib.sha256((Path(__file__).parent / "generate_dataset.py").read_bytes()).hexdigest()
            != manifest["generator_sha256"] or
            sha256(data_path) != manifest["splits"]["test_combined"]["sha256"]):
        parser.error("Dataset or generator hash mismatch")
    records = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines()]
    examples = select_examples(records)
    args.variant = "lora_only"
    model, tokenizer, _, _, _ = load_model(args, manifest)
    if any(parameter.is_meta for parameter in model.parameters()):
        raise RuntimeError("Model contains meta-device parameters")
    print(f"Loaded LoRA-only checkpoint: {args.checkpoint}", flush=True)
    print(f"Prompt style: {args.prompt_style}; model dtype: {model.dtype}", flush=True)
    for number, (record, object_name, correct_room, options) in enumerate(examples, 1):
        if args.prompt_style == "notebook_room":
            question = f"Where is the {object_name}?"
            task = f"Story:\n{record['text']}\n\nQuestion: {question}"
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": task}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
            token_ids = tokenizer(rendered, add_special_tokens=False).input_ids
            correct_answer = correct_room
        else:
            room_options = options if args.prompt_style == "chat_choice" else None
            prefix_ids, _, question_ids = story_prefix_and_question(
                tokenizer, record["text"], object_name, args.prompt_style, room_options)
            token_ids = prefix_ids + question_ids
        if args.prompt_style == "chat_choice":
            question = (f"Which room is the {object_name} in now?\n"
                        f"A: {options[0]}\nB: {options[1]}\nAnswer with only A or B.")
            correct_answer = "A" if correct_room == options[0] else "B"
        elif args.prompt_style == "chat_room":
            question = (f"Which room is the {object_name} in now?\n"
                        "Answer with exactly one room name, not a person's name.")
            correct_answer = correct_room
        input_ids = torch.tensor([token_ids], device=args.device)
        with torch.inference_mode():
            output = model.generate(input_ids=input_ids,
                                    attention_mask=torch.ones_like(input_ids),
                                    max_new_tokens=args.max_new_tokens,
                                    do_sample=False,
                                    pad_token_id=tokenizer.eos_token_id)
        new_ids = output[0, input_ids.shape[1]:]
        answer = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        print(f"\n--- Example {number} ---")
        print(f"Story: {record['text']}")
        print(f"Question: {question}")
        print(f"Model answer: {answer!r}")
        print(f"Correct answer: {correct_answer} ({correct_room})", flush=True)


if __name__ == "__main__":
    main()
