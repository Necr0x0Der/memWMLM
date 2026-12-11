#!/usr/bin/env python3
"""Evaluate an issue #22 record checkpoint with oracle selection (every question reads its own passage's record).

Conditions (one resumable JSONL per condition, same per-question format as issue #6 ``run_banks.py``):
  record                 record of the question's own passage
  null_record            record of an empty passage (memory tokens only): same length and read path, no content
  shuffled_record        record of the calibration passage at the same index (as ``shuffled_memory`` at N = 1 in #6)
  counterfactual_record  record of the answer-swapped passage; also scores the swapped answer (follow rate)
  no_record              extra control: the record prompt with the passage slot left empty (no soft tokens)
  closed_book            plain frozen Qwen, issue #5/#6 closed-book prompt (in-harness baseline)
  text_passage           plain frozen Qwen, the passage text in the #6 context prompt (in-harness baseline)

The two in-harness baselines use the writer-free path (LoRA off, no soft tokens), so they do not depend on the
checkpoint. On TriviaQA they cross-check the ``run_banks.py`` baselines; on SQuAD they are the only baselines
(in-domain F, amendment 2026-12-05). Every prediction row records ``context_tokens`` (reader prompt length,
soft tokens included).

Records are cast to bf16 before reading, as they would be stored. Baselines (closed-book, passage in context) come
from issue #6 ``run_banks.py`` on the same split; see ``run.sh``.

``--data squad`` evaluates on the SQuAD validation rows instead (in-domain sanity; record / null_record only).
``--data counterfactual`` evaluates on the issue #24 counterfactual eval rows (the banks-v2 passages, original,
same-type and nonsense swap): conditions same_type_record / nonsense_record score the follow rate against the
swap's aliases; counterfactual_record is not available there.
``--reconstruct K`` also writes the reconstruction of the first K passages (qualitative check).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "issue-5-qwen3-factual-knowledge"))
from record_model import (  # noqa: E402
    RECONSTRUCT_PROMPT_VERSION, RECORD_PROMPT_VERSION, load_record_memory, render_closed, render_record_question,
    render_record_reconstruct, render_text_passage,
)
from triviaqa import score_prediction  # noqa: E402

CONDITIONS = ("record", "null_record", "shuffled_record", "counterfactual_record", "no_record", "closed_book",
              "text_passage")
TEXT_CONDITIONS = ("closed_book", "text_passage")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


def git(*cmd: str) -> str:
    return subprocess.run(["git", *cmd], capture_output=True, text=True, check=False).stdout.strip()


def source_passages(condition: str, rows: list[dict], indices: list[int], calibration: list[dict]) -> list[str] | None:
    if condition == "record":
        return [r["passage"] for r in rows]
    if condition == "null_record":
        return [""] * len(rows)
    if condition == "shuffled_record":
        return [calibration[i % len(calibration)]["passage"] for i in indices]
    if condition == "counterfactual_record":
        return [r["counterfactual"]["passage"] for r in rows]
    if condition in ("same_type_record", "nonsense_record"):
        return [r["counterfactual"][condition.removesuffix("_record")]["passage"] for r in rows]
    if condition in ("no_record",) + TEXT_CONDITIONS:
        return None
    raise ValueError(condition)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", choices=("banks", "squad", "counterfactual"), default="banks")
    p.add_argument("--cf-dir", type=Path, default=Path("runs/counterfactual/data"))
    p.add_argument("--banks-dir", type=Path, default=Path("runs/delta-rule/banks-v2"))
    p.add_argument("--squad-dir", type=Path, default=Path("runs/delta-rule/squad"))
    p.add_argument("--squad-rows", type=int, default=1024, help="SQuAD dev rows (after the training script's val subset)")
    p.add_argument("--conditions", default=",".join(CONDITIONS))
    p.add_argument("--limit", type=int, default=None, help="first K questions only (smoke tests)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--reconstruct", type=int, default=0)
    p.add_argument("--reconstruct-tokens", type=int, default=96)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_args = ckpt["args"]
    tokenizer = AutoTokenizer.from_pretrained(model_args["model"], revision=model_args["revision"], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_args["model"], revision=model_args["revision"],
                                                 dtype=torch.bfloat16, local_files_only=True).to(args.device).eval()
    memory = load_record_memory(model, tokenizer, ckpt)
    memory.eval()

    if args.data == "counterfactual":
        rows = read_jsonl(args.cf_dir / "eval.jsonl")
        calibration = read_jsonl(args.banks_dir / "calibration.jsonl")
        data_hash = hashlib.sha256((args.cf_dir / "manifest.json").read_bytes()).hexdigest()
        for r in rows:
            r["answers"] = r["aliases"]
    elif args.data == "banks":
        rows = read_jsonl(args.banks_dir / "eval.jsonl")
        calibration = read_jsonl(args.banks_dir / "calibration.jsonl")
        data_hash = hashlib.sha256((args.banks_dir / "manifest.json").read_bytes()).hexdigest()
        for r in rows:
            r.setdefault("answers", r["aliases"])
    else:
        val = read_jsonl(args.squad_dir / "val.jsonl")
        import random
        random.Random(1).shuffle(val)  # same order as train.py; skip its validation subset
        skip = int(model_args.get("val_rows", 512))
        rows = val[skip:skip + args.squad_rows]
        calibration = val[skip + args.squad_rows:]
        data_hash = hashlib.sha256((args.squad_dir / "manifest.json").read_bytes()).hexdigest()
        for r in rows:
            r["answers"] = r["aliases"]
    if args.limit:
        rows = rows[: args.limit]
    position = {r["question_id"]: i for i, r in enumerate(rows)}
    conditions = args.conditions.split(",")
    if args.data in ("squad", "counterfactual"):
        conditions = [c for c in conditions if not c.startswith("counterfactual")]
    passage_tokens = [len(tokenizer(r["passage"], add_special_tokens=False)["input_ids"]) for r in rows]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_meta = {"issue": 22, "checkpoint": str(args.checkpoint), "selected_step": ckpt.get("selected_step"),
                "config": ckpt["config"], "data": args.data, "data_manifest_sha256": data_hash,
                "record_bytes_bf16": memory.record_bytes(), "soft_tokens_per_record": memory.config.memory_tokens,
                "passage_tokens_mean": round(sum(passage_tokens) / len(passage_tokens), 2),
                "passage_bytes_mean": round(sum(len(r["passage"].encode()) for r in rows) / len(rows), 1),
                "writer_passes_per_passage": 1, "prompt_versions": {"qa": RECORD_PROMPT_VERSION,
                "reconstruct": RECONSTRUCT_PROMPT_VERSION, "closed_book": "triviaqa_short_answer_v1",
                "text_passage": "triviaqa_short_answer_context_v1"}, "max_new_tokens": args.max_new_tokens,
                "decoding": "greedy", "enable_thinking": False, "model": model_args["model"],
                "revision": model_args["revision"], "limit": args.limit, "repository_commit": git("rev-parse", "HEAD"),
                "working_tree_dirty": bool(git("status", "--porcelain")), "torch": torch.__version__}

    for condition in conditions:
        out = args.output_dir / f"{condition}.jsonl"
        meta_path = out.with_suffix(".meta.json")
        if not meta_path.exists():
            meta_path.write_text(json.dumps({**run_meta, "condition": condition}, indent=2, sort_keys=True) + "\n")
        done = {r["question_id"] for r in read_jsonl(out)} if out.exists() else set()
        started = time.perf_counter()
        with out.open("a", encoding="utf-8") as handle:
            for start in range(0, len(rows), args.batch_size):
                batch = [r for r in rows[start:start + args.batch_size] if r["question_id"] not in done]
                if not batch:
                    continue
                passages = source_passages(condition, batch, [position[r["question_id"]] for r in batch], calibration)
                if condition == "closed_book":
                    prompts = [render_closed(r["question"]) for r in batch]
                elif condition == "text_passage":
                    prompts = [render_text_passage(r["question"], r["passage"]) for r in batch]
                else:
                    prompts = [render_record_question(r["question"]) for r in batch]
                with torch.no_grad():
                    soft = None
                    if passages is not None:
                        records = memory.write(passages).to(torch.bfloat16).float()  # stored precision
                        soft = memory.projector(records)
                    predictions = memory.generate(prompts, soft, args.max_new_tokens)
                lengths = memory.context_tokens(prompts, 0 if soft is None else soft.shape[1])
                for row, prediction, length in zip(batch, predictions, lengths, strict=True):
                    exact, f1 = score_prediction(prediction, row["answers"])
                    record = {"question_id": row["question_id"], "prediction": prediction, "exact_match": exact,
                              "f1": f1, "context_tokens": length}
                    if condition == "counterfactual_record":
                        cf_exact, cf_f1 = score_prediction(prediction, row["counterfactual"]["aliases"])
                        record.update({"cf_follow_exact_match": cf_exact, "cf_follow_f1": cf_f1,
                                       "cf_valid": row["counterfactual"]["valid"]})
                    elif condition in ("same_type_record", "nonsense_record"):
                        cf = row["counterfactual"][condition.removesuffix("_record")]
                        cf_exact, cf_f1 = score_prediction(prediction, cf["aliases"])
                        record.update({"cf_follow_exact_match": cf_exact, "cf_follow_f1": cf_f1, "cf_valid": cf["valid"],
                                       "answer_type": row["answer_type"], "type_agree": row["type_agree"]})
                    handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                handle.flush()
        done_rows = read_jsonl(out)
        em = sum(r["exact_match"] for r in done_rows) / max(len(done_rows), 1)
        print(json.dumps({"condition": condition, "examples": len(done_rows), "exact_match": round(100 * em, 2),
                          "seconds": round(time.perf_counter() - started, 1)}), flush=True)

    if args.reconstruct:
        sample = rows[: args.reconstruct]
        out_rows = []
        for start in range(0, len(sample), args.batch_size):
            batch = sample[start:start + args.batch_size]
            with torch.no_grad():
                soft = memory.projector(memory.write([r["passage"] for r in batch]).to(torch.bfloat16).float())
                texts = memory.generate([render_record_reconstruct()] * len(batch), soft, args.reconstruct_tokens)
            out_rows += [{"question_id": r["question_id"], "passage": r["passage"], "reconstruction": t}
                         for r, t in zip(batch, texts, strict=True)]
        path = args.output_dir / "reconstructions.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows), encoding="utf-8")
        exact = sum(r["reconstruction"].strip() == r["passage"].strip() for r in out_rows) / len(out_rows)
        print(json.dumps({"reconstructions": len(out_rows), "exact_reconstruction": round(100 * exact, 2)}), flush=True)


if __name__ == "__main__":
    main()
