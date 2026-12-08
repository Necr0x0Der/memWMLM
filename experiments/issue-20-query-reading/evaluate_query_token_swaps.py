#!/usr/bin/env python3
"""Locate causal query-position states with paired story activation swaps.

This is a frozen-base diagnostic. One query token at one Qwen block is patched
at a time; the story and all other query states remain those of the target.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

ISSUE20_DIR = Path(__file__).resolve().parents[1] / "issue-20-content-supervision"
sys.path.insert(0, str(ISSUE20_DIR))

from evaluate_state_swap import (load_model, make_pairs as source_make_pairs,
                                 room_for_object)
from run_training import MODEL, REVISION, sha256
from generate_letter_rooms import SCHEMA, ROOM_LABELS, ISSUE20_GENERATOR


QUESTION_TEMPLATE = "Which room is the {object} in now?"
PROMPT_STYLE = "open_room_letter"


def make_pairs(records: list[dict]) -> list[dict]:
    """Select the transferred object, even when unrelated moves follow it."""
    pairs = source_make_pairs(records)
    for pair in pairs:
        names = []
        rooms = []
        for record in (pair["a"], pair["b"]):
            transfer = next(step for step in reversed(record["steps"])
                            if step["event_slot"]["type"] == "give")
            object_ref = transfer["event_slot"]["fields"]["object"]["value_ref"]
            entity_by_ref = {entity["ref"]: entity for entity in record["entities"]}
            names.append(entity_by_ref[object_ref]["surface"])
            room_ref = room_for_object(record, object_ref)
            rooms.append(entity_by_ref[room_ref]["surface"])
        if names[0] != names[1] or rooms[0] == rooms[1]:
            raise ValueError(f"Invalid transferred-object pair {pair['key']}")
        pair.update(object=names[0], a_room=rooms[0], b_room=rooms[1])
    return pairs


@dataclass(frozen=True)
class QueryExample:
    ids: tuple[int, ...]
    positions: tuple[int, ...]  # Every token overlapping the semantic question.
    question_ids: tuple[int, ...]
    answer_position: int  # Last prompt token, immediately before generating the letter.


def build_example(tokenizer, story: str, object_name: str) -> QueryExample:
    """Ask for a room letter without listing candidate rooms in the question."""
    question = QUESTION_TEMPLATE.format(object=object_name)
    question_text = f"{question}\nAnswer with the room letter only."
    marker = "__MEMWMLM_STORY_MARKER__"
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"Story:\n{marker}\n\nQuestion: {question_text}"}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    if rendered.count(marker) != 1:
        raise ValueError("Story marker was not preserved by the chat template")
    before, after = rendered.split(marker)
    before_ids = tokenizer(before, add_special_tokens=False).input_ids
    story_ids = tokenizer(story, add_special_tokens=False).input_ids
    encoded_after = tokenizer(after, add_special_tokens=False,
                              return_offsets_mapping=True)
    after_ids = encoded_after["input_ids"]
    query_start = after.index(question)
    query_end = query_start + len(question)
    local_positions = [
        i for i, (start, end) in enumerate(encoded_after["offset_mapping"])
        if start < end and start < query_end and end > query_start
    ]
    if not local_positions:
        raise ValueError("No question tokens were identified")
    prefix_len = len(before_ids) + len(story_ids)
    positions = tuple(prefix_len + i for i in local_positions)
    ids = tuple(before_ids + story_ids + after_ids)
    return QueryExample(
        ids=ids, positions=positions,
        question_ids=tuple(after_ids[i] for i in local_positions),
        answer_position=len(ids) - 1,
    )


def candidate_ids(tokenizer) -> tuple[int, int, int]:
    choices = [tokenizer(letter, add_special_tokens=False).input_ids
               for letter in ("A", "B", "C")]
    if any(len(ids) != 1 for ids in choices) or len({ids[0] for ids in choices}) != 3:
        raise ValueError("A, B and C must be distinct single tokens")
    return tuple(ids[0] for ids in choices)


def capture(model, example: QueryExample, device: str) -> torch.Tensor:
    """Return [blocks, question tokens + answer position, hidden width] on CPU."""
    selected = (*example.positions, example.answer_position)
    saved: dict[int, torch.Tensor] = {}
    handles = []
    for layer_index, layer in enumerate(model.model.layers):
        def hook(_module, _inputs, output, index=layer_index):
            hidden = output[0] if isinstance(output, tuple) else output
            saved[index] = hidden[0, list(selected)].detach().clone()
        handles.append(layer.register_forward_hook(hook))
    try:
        with torch.inference_mode():
            model(input_ids=torch.tensor([example.ids], device=device), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    if len(saved) != len(model.model.layers):
        raise RuntimeError("Not all block outputs were captured")
    return torch.stack([saved[i].cpu() for i in range(len(saved))])


def score(model, ids: tuple[int, ...], answer_token_ids: tuple[int, int, int],
          device: str, layer: int | None = None,
          positions: list[int] | None = None,
          vectors: torch.Tensor | None = None) -> torch.Tensor:
    """Score next-token A/B/C in one pass per batch; return [batch, 3] logprobs."""
    if layer is None:
        positions = [0]
    elif positions is None or vectors is None or len(positions) != len(vectors):
        raise ValueError("A patch requires one vector per batch position")
    batch_size = len(positions)
    inputs = torch.tensor([ids], device=device).expand(batch_size, -1)
    handle = None
    if layer is not None:
        patch_vectors = vectors.to(device=device, dtype=next(model.parameters()).dtype)
        patch_positions = torch.tensor(positions, device=device)

        def patch(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            changed = hidden.clone()
            changed[torch.arange(batch_size, device=device), patch_positions] = patch_vectors
            return (changed, *output[1:]) if isinstance(output, tuple) else changed

        handle = model.model.layers[layer].register_forward_hook(patch)
    try:
        with torch.inference_mode():
            logits = model(input_ids=inputs, use_cache=False).logits[:, -1].float()
            return logits.log_softmax(-1)[:, list(answer_token_ids)].cpu()
    finally:
        if handle is not None:
            handle.remove()


def answer_margin(scores: torch.Tensor, target_letter: str, donor_letter: str) -> float:
    return float(scores[ord(target_letter) - 65] - scores[ord(donor_letter) - 65])


def evaluate_direction(model, target: QueryExample, target_states: torch.Tensor,
                       donor_states: torch.Tensor, target_letter: str, donor_letter: str,
                       answer_token_ids: tuple[int, int, int], device: str,
                       batch_size: int) -> dict:
    selected = (*target.positions, target.answer_position)
    labels = ["question"] * len(target.positions) + ["answer_position"]
    clean_scores = score(model, target.ids, answer_token_ids, device)[0]
    clean_margin = answer_margin(clean_scores, target_letter, donor_letter)
    rows = []
    for layer in range(target_states.shape[0]):
        conditions = [(i, source) for i in range(len(selected))
                      for source in ("donor", "self")]
        for offset in range(0, len(conditions), batch_size):
            chunk = conditions[offset:offset + batch_size]
            patch_positions = [selected[i] for i, _ in chunk]
            vectors = torch.stack([
                (donor_states if source == "donor" else target_states)[layer, i]
                for i, source in chunk
            ])
            patched_scores = score(model, target.ids, answer_token_ids, device,
                                   layer, patch_positions, vectors)
            for (i, source), candidate_scores in zip(chunk, patched_scores):
                margin = answer_margin(candidate_scores, target_letter, donor_letter)
                rows.append({
                    "layer": layer, "token_index": i,
                    "token_position": selected[i], "position_type": labels[i],
                    "question_position_from_end": (
                        len(target.positions) - 1 - i if i < len(target.positions) else None
                    ),
                    "source": source, "target_minus_donor": margin,
                    "effect": margin - clean_margin,
                    "donor_top": int(candidate_scores.argmax()) == ord(donor_letter) - 65,
                })
    return {"target_letter": target_letter, "donor_letter": donor_letter,
            "clean_target_minus_donor": clean_margin,
            "clean_correct": int(clean_scores.argmax()) == ord(target_letter) - 65,
            "rows": rows}


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def atomic_torch(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(value, temporary)
    os.replace(temporary, path)


def ensure_run_manifest(path: Path, expected: dict) -> None:
    """Accept a completed baseline from the old script, never mixed patch data."""
    if not path.exists():
        atomic_json(path, expected)
        return
    existing = json.loads(path.read_text(encoding="utf-8"))
    differing = {key for key in existing.keys() | expected.keys()
                 if existing.get(key) != expected.get(key)}
    if not differing:
        return
    # A previous baseline-only run may have created the manifest before this
    # tuple/list round-trip fix. The only remaining difference is the script
    # hash. Updating it is safe only when no intervention output exists.
    has_patches = any((path.parent / "pairs").glob("*.json")) or any(
        (path.parent / "states").glob("*.pt"))
    if differing == {"script_sha256"} and not has_patches:
        atomic_json(path, expected)
        return
    raise ValueError(f"Existing output manifest differs in {sorted(differing)}; "
                     "use a new output directory if this is another run")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("datasets/issue-20-query-reading"))
    parser.add_argument("--pairs", type=int, default=200)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/issue-20-query-reading/open-200"))
    parser.add_argument("--patch-batch-size", type=int, default=8)
    parser.add_argument("--baseline-only", action="store_true",
                        help="Score clean three-way room answers without capturing or patching states")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()
    if args.pairs < 1 or args.patch_batch_size < 1:
        parser.error("--pairs and --patch-batch-size must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA GPU is required for the default run")
    manifest_path = args.dataset_dir / "manifest.json"
    data_path = args.dataset_dir / "data.jsonl"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("schema_version") != SCHEMA or
            manifest.get("pairs") != args.pairs or
            sha256(ISSUE20_GENERATOR) != manifest["source_generator_sha256"] or
            sha256(Path(__file__).parent / "generate_letter_rooms.py") != manifest["generator_sha256"] or
            sha256(data_path) != manifest["data_sha256"]):
        parser.error("Dataset or generator hash mismatch")
    records = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines()]
    pairs = make_pairs(records)
    if len(pairs) != args.pairs:
        parser.error(f"Only {len(pairs)} pairs are available")
    args.variant = "base"
    args.checkpoint = None
    model, tokenizer, source, _, _ = load_model(args, manifest)
    if not tokenizer.is_fast:
        parser.error("A fast tokenizer with character offsets is required")
    choices = candidate_ids(tokenizer)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_manifest = {
        "model": source, "revision": args.revision, "dataset_schema": SCHEMA,
        "dataset_sha256": sha256(data_path), "dataset_manifest_sha256": sha256(manifest_path),
        "script_sha256": sha256(Path(__file__)), "pairs": args.pairs,
        "patch_batch_size": args.patch_batch_size,
        "torch_version": torch.__version__, "tokenizer_class": type(tokenizer).__name__,
        "family_ids": [p["key"][0] for p in pairs],
        "prompt_style": PROMPT_STYLE, "question_template": QUESTION_TEMPLATE,
        "room_labels": list(ROOM_LABELS),
        "blocks": len(model.model.layers), "answer_token_ids": list(choices),
        "positions": "all tokens overlapping question text, plus final prompt token",
        "interventions": "one position at one block per forward pass, donor and self, both directions",
    }
    manifest_out = args.output_dir / "manifest.json"
    try:
        ensure_run_manifest(manifest_out, run_manifest)
    except ValueError as error:
        parser.error(str(error))
    if args.baseline_only:
        rows = []
        for pair in pairs:
            for record, room in ((pair["a"], pair["a_room"]),
                                 (pair["b"], pair["b_room"])):
                example = build_example(tokenizer, record["text"], pair["object"])
                probabilities = score(model, example.ids, choices, args.device)[0]
                predicted = "ABC"[int(probabilities.argmax())]
                rows.append({"family_id": pair["key"][0],
                             "member": record["family_member"],
                             "correct_letter": room[-1], "predicted_letter": predicted,
                             "correct": predicted == room[-1]})
        atomic_json(args.output_dir / "baseline.json", {
            "correct": sum(row["correct"] for row in rows),
            "total": len(rows), "rows": rows,
        })
        print(f"Clean room-letter accuracy: {sum(row['correct'] for row in rows)}/{len(rows)}")
        return
    state_dir = args.output_dir / "states"
    result_dir = args.output_dir / "pairs"
    state_dir.mkdir(exist_ok=True)
    result_dir.mkdir(exist_ok=True)
    for pair_index, pair in enumerate(pairs):
        stem = f"{pair_index:04d}-{pair['key'][0]}"
        result_path = result_dir / f"{stem}.json"
        state_path = state_dir / f"{stem}.pt"
        if result_path.exists() and state_path.exists():
            print(f"[{pair_index + 1}/{len(pairs)}] already complete", flush=True)
            continue
        a = build_example(tokenizer, pair["a"]["text"], pair["object"])
        b = build_example(tokenizer, pair["b"]["text"], pair["object"])
        if a.question_ids != b.question_ids:
            raise ValueError(f"Paired question tokenization differs for {stem}")
        a_states = capture(model, a, args.device)
        b_states = capture(model, b, args.device)
        token_labels = tokenizer.convert_ids_to_tokens(list(a.question_ids))
        atomic_torch(state_path, {
            "family_id": pair["key"][0], "object": pair["object"],
            "question_token_ids": a.question_ids, "question_tokens": token_labels,
            "a_positions": a.positions, "b_positions": b.positions,
            "a_answer_position": a.answer_position, "b_answer_position": b.answer_position,
            "a_block_states": a_states, "b_block_states": b_states,
        })
        directions = {}
        for name, target, target_states, donor_states, target_room, donor_room in (
            ("b_to_a", a, a_states, b_states, pair["a_room"], pair["b_room"]),
            ("a_to_b", b, b_states, a_states, pair["b_room"], pair["a_room"]),
        ):
            target_letter = target_room[-1]
            donor_letter = donor_room[-1]
            directions[name] = evaluate_direction(
                model, target, target_states, donor_states, target_letter, donor_letter,
                choices, args.device, args.patch_batch_size,
            )
        atomic_json(result_path, {
            "family_id": pair["key"][0], "pair_index": pair_index,
            "object": pair["object"], "rooms": [pair["a_room"], pair["b_room"]],
            "question_token_ids": a.question_ids, "question_tokens": token_labels,
            "directions": directions,
        })
        print(f"[{pair_index + 1}/{len(pairs)}] {stem} complete", flush=True)


if __name__ == "__main__":
    main()
