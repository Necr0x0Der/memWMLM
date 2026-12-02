#!/usr/bin/env python3
"""SQuAD v1.1 fact rows for Variant R training (README amendment 2026-11-30). Never TriviaQA.

For each SQuAD question (first gold answer, <= 5 words), the passage is the context sentence that contains the
answer's character offset (6-64 words), or, if that sentence is shorter than 6 words, the previous sentence plus
it (<= 64 words). Questions whose normalised answer equals a normalised alias of any banks-v2 eval or calibration
question are dropped (answer-leakage control). Output rows match the trainer's format:
{question_id, question, passage, answer_surface, aliases}.

Usage (repo root): python experiments/issue-6-delta-rule-memory/prepare_squad.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prepare_banks import SENTENCE_SPLIT, normalize_answer  # noqa: E402

SRC = Path("runs/delta-rule/squad")
BANKS = Path("runs/delta-rule/banks-v2")
MIN_WORDS, MAX_WORDS, MAX_ANSWER_WORDS = 6, 64, 5


def sentence_spans(text: str):
    start = 0
    for m in SENTENCE_SPLIT.finditer(text):
        yield start, m.start()
        start = m.end()
    yield start, len(text)


def passage_for(context: str, offset: int) -> str | None:
    spans = list(sentence_spans(context))
    for i, (s, e) in enumerate(spans):
        if s <= offset < e:
            sentence = context[s:e].strip()
            n = len(sentence.split())
            if MIN_WORDS <= n <= MAX_WORDS:
                return sentence
            if n < MIN_WORDS and i:
                window = context[spans[i - 1][0]:e].strip()
                if len(window.split()) <= MAX_WORDS:
                    return window
            return None
    return None


def build(path: Path, banned: set[str]) -> tuple[list[dict], dict]:
    data = json.loads(path.read_text(encoding="utf-8"))["data"]
    rows, dropped = [], {"long_answer": 0, "leak": 0, "no_passage": 0, "answer_not_in_passage": 0}
    for article in data:
        for paragraph in article["paragraphs"]:
            context = paragraph["context"]
            for qa in paragraph["qas"]:
                answer = qa["answers"][0]
                text = answer["text"].strip()
                if len(text.split()) > MAX_ANSWER_WORDS:
                    dropped["long_answer"] += 1
                    continue
                aliases = sorted({a["text"].strip() for a in qa["answers"]})
                if any(normalize_answer(a) in banned for a in aliases):
                    dropped["leak"] += 1
                    continue
                passage = passage_for(context, answer["answer_start"])
                if passage is None:
                    dropped["no_passage"] += 1
                    continue
                if text not in passage:
                    dropped["answer_not_in_passage"] += 1
                    continue
                rows.append({"question_id": f"squad_{qa['id']}", "question": qa["question"].strip(),
                             "passage": passage, "answer_surface": text, "aliases": aliases})
    return rows, dropped


def main() -> None:
    banned = set()
    for split in ("eval", "calibration"):
        for line in (BANKS / f"{split}.jsonl").read_text(encoding="utf-8").split("\n"):
            if not line:
                continue
            banned.update(normalize_answer(a) for a in json.loads(line)["aliases"])
    banned.discard("")
    manifest = {"banned_aliases": len(banned), "rule": "squad_answer_sentence_or_window_v1"}
    for split, name in (("train", "train-v1.1.json"), ("val", "dev-v1.1.json")):
        src = SRC / name
        rows, dropped = build(src, banned)
        (SRC / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                            encoding="utf-8")
        manifest[split] = {"source": name, "sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
                           "rows": len(rows), "dropped": dropped}
    (SRC / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
