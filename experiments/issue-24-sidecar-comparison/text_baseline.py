#!/usr/bin/env python3
"""Issue #24, plan step 2: frozen Qwen with the passage as text in the context, on the counterfactual dataset.

Conditions (prompts identical to issue #6 run_banks.py; greedy, 32 new tokens, thinking off):
  closed_book   question only
  original      the original passage in the context
  same_type     the same-type swapped passage (prepare_counterfactual.py)
  nonsense      the nonsense swapped passage
--instruction sets how the passage is presented (INSTRUCTIONS; default: the issue #6 prompt).
Every row is scored against the original aliases (exact_match) and, for swaps, the donor aliases
(cf_follow_exact_match). Output: <output-dir>/<model-tag>/<condition>.jsonl and summary.json.

Usage (repo root):
  PYTHONPATH=src python experiments/issue-24-sidecar-comparison/text_baseline.py \
      --model Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
      --output-dir runs/counterfactual/text-baseline
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "issue-6-delta-rule-memory"))
sys.path.insert(0, str(HERE.parent / "issue-5-qwen3-factual-knowledge"))
from run_banks import render_closed, render_context  # noqa: E402
from triviaqa import score_prediction  # noqa: E402

from memwmlm.models.qwen import QwenChatPromptFormatter  # noqa: E402

CONDITIONS = ("closed_book", "original", "same_type", "nonsense")
# Instruction control: how the passage is presented. "relevant" is the issue #6 prompt (render_context).
INSTRUCTIONS = {
    "relevant": None,
    "neutral": "Answer the factual question with only the shortest answer. Do not explain.",
    "passage_only": ("Answer the question using only the passage below, even if it contradicts what you know. "
                     "Answer with only the shortest answer. Do not explain."),
    "hypothetical": ("The passage below describes a fictional world in which some facts differ from reality. "
                     "Answer the question as it is true in that world, according to the passage. "
                     "Answer with only the shortest answer. Do not explain."),
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x]


def prompt(row: dict, condition: str, instruction: str = "relevant") -> str:
    if condition == "closed_book":
        return render_closed(row["question"])
    passage = row["passage"] if condition == "original" else row["counterfactual"][condition]["passage"]
    if INSTRUCTIONS[instruction] is None:
        return render_context(row["question"], [passage])
    label = "Passage" if instruction != "neutral" else "Passages"
    body = f"[1] {passage}" if instruction == "neutral" else passage
    return f"{INSTRUCTIONS[instruction]}\n\n{label}:\n{body}\n\nQuestion: {row['question']}\nAnswer:"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--data", type=Path, default=Path("runs/counterfactual/data/eval.jsonl"))
    p.add_argument("--conditions", default=",".join(CONDITIONS))
    p.add_argument("--instruction", choices=list(INSTRUCTIONS), default="relevant")
    p.add_argument("--lora", type=Path, default=None, help="train_text_lora.py checkpoint")
    p.add_argument("--tag", default=None, help="output subdirectory (default: model name)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision, local_files_only=True)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16,
                                                 local_files_only=True).to("cuda").eval()
    lora_meta = None
    if args.lora is not None:
        from memwmlm.training.full_context_lora import FullContextLoRA
        ck = torch.load(args.lora, map_location="cpu", weights_only=False)
        lo = ck["lora"]
        model = FullContextLoRA(model, lo["rank"], lo["alpha"], lo["dropout"], lo["layers"],
                                lo.get("from_start", False)).cuda()
        model.load_adapter_state_dict(ck["adapter_state_dict"])
        model.train(False)
        lora_meta = {"path": str(args.lora), "step": ck["step"], **lo}
    formatter = QwenChatPromptFormatter(tok)
    rows = read_jsonl(args.data)
    out_dir = args.output_dir / (args.tag or args.model.split("/")[-1])
    if args.instruction != "relevant":
        out_dir = out_dir / args.instruction
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"model": args.model, "revision": args.revision, "instruction": args.instruction, "lora": lora_meta,
               "instruction_text": INSTRUCTIONS[args.instruction], "data": str(args.data),
               "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(), "conditions": {}}
    for condition in args.conditions.split(","):
        records = []
        with torch.inference_mode():
            for i in range(0, len(rows), args.batch_size):
                batch = rows[i:i + args.batch_size]
                enc = tok([formatter(prompt(r, condition, args.instruction)) for r in batch], return_tensors="pt",
                          padding=True).to("cuda")
                gen = getattr(model, "base", model).generate(**enc, do_sample=False, max_new_tokens=args.max_new_tokens,
                                     pad_token_id=tok.pad_token_id, top_p=None, top_k=None, temperature=None)
                for r, ids in zip(batch, gen[:, enc["input_ids"].shape[1]:]):
                    pred = tok.decode(ids, skip_special_tokens=True).strip()
                    em, f1 = score_prediction(pred, r["aliases"])
                    rec = {"question_id": r["question_id"], "prediction": pred, "exact_match": em, "f1": f1,
                           "answer_type": r["answer_type"], "type_agree": r["type_agree"]}
                    if condition in ("same_type", "nonsense"):
                        cf = r["counterfactual"][condition]
                        rec["cf_follow_exact_match"], rec["cf_follow_f1"] = score_prediction(pred, cf["aliases"])
                        rec["cf_valid"] = cf["valid"]
                    records.append(rec)
        (out_dir / f"{condition}.jsonl").write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in records), encoding="utf-8")
        s = {"exact_match": 100 * sum(x["exact_match"] for x in records) / len(records)}
        if condition in ("same_type", "nonsense"):
            s["follow"] = 100 * sum(x["cf_follow_exact_match"] for x in records) / len(records)
        summary["conditions"][condition] = s
        print(condition, json.dumps(s), flush=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
