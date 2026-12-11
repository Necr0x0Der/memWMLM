#!/usr/bin/env python3
"""Issue #24, plan step 1: answer categories for the same-type counterfactual swap.

Frozen Qwen3-4B (a labeller only, not the model under test) reads the question and the answer surface and picks one of 15 lettered categories; the label is
the argmax of the next-token logits over the category letters (one forward pass per question, no generation). Qwen only
labels the answer: the donor of a swap is drawn at random among answers with the same label
(prepare_counterfactual.py), so Qwen's notion of what is plausible does not choose the swapped fact.

Two labels per answer: with the question (``labels``, the answer's type) and from the answer surface alone
(``labels_answer_only``). prepare_counterfactual.py draws donors only among answers whose two labels agree.

Output: JSON {labels: {question_id: letter}, labels_answer_only: {...}} for every row of the given files.

Usage (repo root):
  python experiments/issue-24-sidecar-comparison/type_answers.py --output runs/counterfactual/answer_types.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

MODEL = "Qwen/Qwen3-4B"
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
CATEGORIES = {
    "A": "a person (real or fictional)",
    "B": "a place (country, city, region, river, mountain, island)",
    "C": "an organization, company, sports team, band, party or group of people",
    "D": "a year, date or time period",
    "E": "a number or quantity",
    "F": "an animal or plant",
    "G": "a substance, material, chemical element, food or drink",
    "H": "a physical object, vehicle, ship, musical instrument or building",
    "I": "a creative work (book, film, TV show, song, album, painting)",
    "J": "an event, war or battle",
    "K": "a profession, job, title or role",
    "L": "a sport or game",
    "M": "a disease, medical condition or body part",
    "N": "a language or nationality",
    "O": "another concept",
}
PROMPT = ('What kind of thing is "{answer}"? It is the answer to the trivia question below, which is given only '
          "to resolve ambiguity; classify the answer itself, not the topic of the question.\n\n"
          "Question: {question}\n\nCategories:\n{categories}\n\nReply with the letter of the category only.")
PROMPT_ANSWER_ONLY = ('What kind of thing is "{answer}"?\n\nCategories:\n{categories}\n\n'
                      "Reply with the letter of the category only.")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x]


def surface(row: dict) -> str:
    if "answer_surface" in row:
        return row["answer_surface"]
    s, e = row["answer_span"]
    return row["passage"][s:e]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inputs", type=Path, nargs="+", default=[
        Path("runs/record-fidelity-trivia/data/train.jsonl"), Path("runs/record-fidelity-trivia/data/val.jsonl"),
        Path("runs/delta-rule/banks-v2/eval.jsonl")])
    p.add_argument("--model", default=MODEL)
    p.add_argument("--revision", default=REVISION)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision, local_files_only=True)
    tok.padding_side = "left"
    qwen = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16,
                                                local_files_only=True).to("cuda").eval()
    letters = list(CATEGORIES)
    letter_ids = [tok.encode(c, add_special_tokens=False) for c in letters]
    assert all(len(x) == 1 for x in letter_ids), letter_ids
    letter_ids = torch.tensor([x[0] for x in letter_ids], device="cuda")
    categories = "\n".join(f"{k}. {v}" for k, v in CATEGORIES.items())

    rows = [r for path in args.inputs for r in read_jsonl(path)]
    out = {"labels": {}, "labels_answer_only": {}}
    with torch.inference_mode():
        for key, prompt in (("labels", PROMPT), ("labels_answer_only", PROMPT_ANSWER_ONLY)):
            for i in range(0, len(rows), args.batch_size):
                batch = rows[i:i + args.batch_size]
                texts = [tok.apply_chat_template(
                    [{"role": "user", "content": prompt.format(question=r["question"], answer=surface(r),
                                                               categories=categories)}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in batch]
                enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
                logits = qwen(**enc, logits_to_keep=1).logits[:, -1, letter_ids]
                for r, k in zip(batch, logits.argmax(-1).tolist()):
                    out[key][r["question_id"]] = letters[k]
                if i % (args.batch_size * 100) == 0:
                    print(key, f"{i}/{len(rows)}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"model": args.model, "revision": args.revision, "categories": CATEGORIES,
                                       "prompt": PROMPT, "prompt_answer_only": PROMPT_ANSWER_ONLY, **out}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
