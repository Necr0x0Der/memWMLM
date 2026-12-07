#!/usr/bin/env python3
"""Issue #22 ablation (point 2): TriviaQA training rows for the record writer, disjoint from the banks-v2 eval.

Rows come from TriviaQA-rc ``wikipedia-train`` with the passage rule of issue #6 ``prepare_banks.py`` (same
``load_split``, same seed). Dropped: banks-v2 eval/calibration question ids, and every question sharing a
normalised alias with a banks-v2 eval question (the alias-leakage rule of #6). The eval questions are TriviaQA
dev, so train and test questions are disjoint by construction; the filter also removes shared answers.
Output (same format as issue #6 ``prepare_squad.py``): train.jsonl, val.jsonl (selection subset), manifest.json.

``--eval-as-train`` instead writes the banks-v2 eval rows themselves as train.jsonl = val.jsonl (point 1 of the
ablation: training and test on the same passages).

Usage (repo root):
  python experiments/issue-22-record-fidelity/prepare_trivia_train.py --output runs/record-fidelity-trivia/data
  python experiments/issue-22-record-fidelity/prepare_trivia_train.py --eval-as-train \
      --output runs/record-fidelity-trivia-overfit/data
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "issue-6-delta-rule-memory"))
from prepare_banks import load_split  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rc-dir", type=Path, default=Path("artifacts/triviaqa/triviaqa-rc"))
    p.add_argument("--banks-dir", type=Path, default=Path("runs/delta-rule/banks-v2"))
    p.add_argument("--val-size", type=int, default=1024)
    p.add_argument("--seed", type=int, default=20261111)  # prepare_banks default: same shuffle as banks-v2
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--eval-as-train", action="store_true", help="train = val = banks-v2 eval rows")
    args = p.parse_args()

    eval_rows = read_jsonl(args.banks_dir / "eval.jsonl")
    if args.eval_as_train:
        rows = [{"question_id": r["question_id"], "question": r["question"], "passage": r["passage"],
                 "answer_surface": r["passage"][r["answer_span"][0]:r["answer_span"][1]], "aliases": r["aliases"]}
                for r in eval_rows]
        args.output.mkdir(parents=True, exist_ok=True)
        for name in ("train.jsonl", "val.jsonl"):
            (args.output / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        (args.output / "manifest.json").write_text(json.dumps(
            {"source": "banks-v2 eval.jsonl (1024), train == val: capacity ablation, issue #22",
             "answer_surface": "passage[answer_span]"}) + "\n")
        return
    calibration = read_jsonl(args.banks_dir / "calibration.jsonl")
    held_ids = {r["question_id"] for r in eval_rows + calibration}
    eval_aliases = {a for r in eval_rows for a in r["aliases"]}

    rows, missing = load_split(args.rc_dir / "qa" / "wikipedia-train.json", args.rc_dir / "evidence" / "wikipedia",
                               6, 64, None, args.seed)
    kept, dropped_id, dropped_alias = [], 0, 0
    for r in rows:
        if r["question_id"] in held_ids:
            dropped_id += 1
        elif eval_aliases & set(r["aliases"]):
            dropped_alias += 1
        else:
            s, e = r["answer_span"]
            kept.append({"question_id": r["question_id"], "question": r["question"], "passage": r["passage"],
                         "answer_surface": r["passage"][s:e], "aliases": r["aliases"]})
    random.Random(args.seed).shuffle(kept)
    val, train = kept[: args.val_size], kept[args.val_size:]

    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in (("train.jsonl", train), ("val.jsonl", val)):
        (args.output / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data),
                                        encoding="utf-8")
    manifest = {"issue": 22, "source": "triviaqa-rc wikipedia-train, prepare_banks.load_split (overlap rule)",
                "seed": args.seed, "drawn": len(rows), "without_passage": missing,
                "dropped_banks_v2_ids": dropped_id, "dropped_eval_alias_leakage": dropped_alias,
                "train": len(train), "val": len(val),
                "outputs": {n: hashlib.sha256((args.output / n).read_bytes()).hexdigest()
                            for n in ("train.jsonl", "val.jsonl")}}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
