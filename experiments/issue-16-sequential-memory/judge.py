#!/usr/bin/env python3
"""Issue #16 stage 0: the LongMemEval judging rubric, batch printing and judgment validation.

The rubric texts are verbatim from LongMemEval ``src/evaluation/evaluate_qa.py``
(``get_anscheck_prompt``). Here they are applied by a reader (Claude in the Claude
Code session, see README) instead of GPT-4o; each judgment is one JSON line
``{"question_id": ..., "label": true|false, "reason": "..."}`` in
``runs/issue-16/judgments-<model>-<prompt>.jsonl``.

Usage:
  judge.py rubric <type> [--abstention]      print the rubric used for a question type
  judge.py batch <gen.jsonl> --start I --count N   print records I..I+N-1 for judging
  judge.py check <gen.jsonl> <judgments.jsonl>     validate coverage and labels
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RUBRIC = {
    "default": (  # single-session-user, single-session-assistant, multi-session
        "I will give you a question, a correct answer, and a response from a model. Please answer yes if the "
        "response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct "
        "answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If "
        "the response only contains a subset of the information required by the answer, answer no."
    ),
    "temporal-reasoning": (
        "I will give you a question, a correct answer, and a response from a model. Please answer yes if the "
        "response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct "
        "answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If "
        "the response only contains a subset of the information required by the answer, answer no. In addition, do "
        "not penalize off-by-one errors for the number of days. If the question asks for the number of "
        "days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer "
        "is 18), the model's response is still correct."
    ),
    "knowledge-update": (
        "I will give you a question, a correct answer, and a response from a model. Please answer yes if the "
        "response contains the correct answer. Otherwise, answer no. If the response contains some previous "
        "information along with an updated answer, the response should be considered as correct as long as the "
        "updated answer is the required answer."
    ),
    "single-session-preference": (
        "I will give you a question, a rubric for desired personalized response, and a response from a model. "
        "Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not "
        "need to reflect all the points in the rubric. The response is correct as long as it recalls and utilizes "
        "the user's personal information correctly."
    ),
    "abstention": (
        "I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes "
        "if the model correctly identifies the question as unanswerable. The model could say that the information "
        "is incomplete, or some other information is given but the asked information is not."
    ),
}


def rubric_for(question_type: str, question_id: str) -> str:
    if question_id.endswith("_abs"):
        return "abstention"
    return question_type if question_type in RUBRIC else "default"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def cmd_rubric(args: argparse.Namespace) -> None:
    print(RUBRIC["abstention" if args.abstention else (args.type if args.type in RUBRIC else "default")])


def cmd_batch(args: argparse.Namespace) -> None:
    records = load_jsonl(args.gen)
    for i, r in enumerate(records[args.start : args.start + args.count], args.start):
        rule = rubric_for(r["question_type"], r["question_id"])
        gold = r["answer"]
        print(f"=== [{i}] {r['question_id']} | {r['question_type']} | rubric={rule}"
              f"{'' if r['finished'] else ' | HIT max_new_tokens'}")
        print(f"Q: {r['question']}")
        print(f"{'EXPLANATION' if rule == 'abstention' else 'RUBRIC' if rule == 'single-session-preference' else 'GOLD'}: {gold}")
        print(f"MODEL: {r['hypothesis']}")
        print()


def cmd_check(args: argparse.Namespace) -> None:
    gen = {r["question_id"] for r in load_jsonl(args.gen)}
    judged = load_jsonl(args.judgments)
    ids = [j["question_id"] for j in judged]
    dup = {i for i in ids if ids.count(i) > 1}
    missing = sorted(gen - set(ids))
    extra = sorted(set(ids) - gen)
    bad = [j["question_id"] for j in judged if not isinstance(j.get("label"), bool)]
    print(f"{len(judged)} judgments for {len(gen)} records; missing {len(missing)}, extra {len(extra)}, "
          f"duplicates {len(dup)}, non-boolean labels {len(bad)}")
    for name, items in (("missing", missing), ("extra", extra), ("duplicates", sorted(dup)), ("bad", bad)):
        if items:
            print(f"  {name}: {items[:20]}{' ...' if len(items) > 20 else ''}")
    if missing or extra or dup or bad:
        sys.exit(1)
    print("ok")


def cmd_audit(args: argparse.Namespace) -> None:
    """Stratified sample for the human audit: args.count items per model, spread over question types, seed fixed."""
    import random

    rng = random.Random(args.seed)
    for gen_path, jud_path in zip(args.gen, args.judgments, strict=True):
        records = {r["question_id"]: r for r in load_jsonl(gen_path)}
        judged = {j["question_id"]: j for j in load_jsonl(jud_path)}
        by_type: dict[str, list[str]] = {}
        for qid, r in records.items():
            by_type.setdefault(r["question_type"], []).append(qid)
        types = sorted(by_type)
        picked: list[str] = []
        per_type = max(1, args.count // len(types))
        for t in types:
            picked += rng.sample(sorted(by_type[t]), min(per_type, len(by_type[t])))
        rest = sorted(set(records) - set(picked))
        picked += rng.sample(rest, max(0, args.count - len(picked)))
        print(f"##### {gen_path.name}: {len(picked)} items (seed {args.seed})")
        for qid in picked:
            r, j = records[qid], judged[qid]
            rule = rubric_for(r["question_type"], qid)
            print(f"=== {qid} | {r['question_type']} | rubric={rule} | CLAUDE: {'yes' if j['label'] else 'no'} ({j.get('reason', '')})")
            print(f"Q: {r['question']}")
            print(f"{'EXPLANATION' if rule == 'abstention' else 'RUBRIC' if rule == 'single-session-preference' else 'GOLD'}: {r['answer']}")
            print(f"MODEL: {r['hypothesis']}\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit", help="print a stratified audit sample with Claude's labels for a human to re-check")
    a.add_argument("--gen", type=Path, nargs="+", required=True); a.add_argument("--judgments", type=Path, nargs="+", required=True)
    a.add_argument("--count", type=int, default=25, help="items per model"); a.add_argument("--seed", type=int, default=20261111)
    a.set_defaults(fn=cmd_audit)
    r = sub.add_parser("rubric"); r.add_argument("type"); r.add_argument("--abstention", action="store_true")
    r.set_defaults(fn=cmd_rubric)
    b = sub.add_parser("batch"); b.add_argument("gen", type=Path)
    b.add_argument("--start", type=int, default=0); b.add_argument("--count", type=int, default=25)
    b.set_defaults(fn=cmd_batch)
    c = sub.add_parser("check"); c.add_argument("gen", type=Path); c.add_argument("judgments", type=Path)
    c.set_defaults(fn=cmd_check)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
