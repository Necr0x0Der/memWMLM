#!/usr/bin/env python3
"""Evaluate an issue #24 sidecar checkpoint on the #22 protocol (oracle selection, banks-v2 or SQuAD dev).

Conditions and output format as #22 ``eval.py`` (so #22 ``analyze.py`` reads the output directory):
  record                 memory of the question's own passage
  null_record            memory of an empty passage (the source prompt with nothing after "Passage:")
  shuffled_record        memory of the calibration passage at the same index
  counterfactual_record  memory of the answer-swapped passage; also scores the swapped answer (follow rate)
  no_record              the question prompt without memory (plain frozen Qwen, no application LoRA)
  same_type_record, nonsense_record  (--data counterfactual) memory of the same-type / nonsense swapped passage
                         of runs/counterfactual/data/eval.jsonl; also scores the swapped answer (follow rate)
The baselines (closed-book, passage in context, swapped passage in context) come from #6 ``run_banks.py``.
``record.meta.json`` carries ``record_bytes_bf16`` = mean bytes per passage of the stored cells (keys + values,
bf16) over the evaluated passages; ``cells_per_passage_mean`` = mean source tokens (prompt included).

Usage (repo root, PYTHONPATH=src):
  python experiments/issue-24-sidecar-comparison/eval.py --checkpoint runs/sidecar-comparison/repro-init/sidecar.pt \\
      --reconstruct 64 --output-dir runs/sidecar-comparison/repro-init/eval
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "issue-5-qwen3-factual-knowledge"))
from sidecar import QUESTION_PROMPT_VERSION, load_sidecar, render_question, render_reconstruct  # noqa: E402
from triviaqa import score_prediction  # noqa: E402

CONDITIONS = ("record", "null_record", "shuffled_record", "counterfactual_record", "no_record")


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
    if condition == "no_record":
        return None
    raise ValueError(condition)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", choices=("banks", "squad", "counterfactual"), default="banks")
    p.add_argument("--cf-dir", type=Path, default=Path("runs/counterfactual/data"))
    p.add_argument("--banks-dir", type=Path, default=Path("runs/delta-rule/banks-v2"))
    p.add_argument("--squad-dir", type=Path, default=Path("runs/delta-rule/squad"))
    p.add_argument("--squad-rows", type=int, default=1024)
    p.add_argument("--conditions", default=",".join(CONDITIONS))
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--reconstruct", type=int, default=0)
    p.add_argument("--reconstruct-tokens", type=int, default=96)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    margs = ckpt["args"]
    tokenizer = AutoTokenizer.from_pretrained(margs["model"], revision=margs["revision"], local_files_only=True)
    qwen = AutoModelForCausalLM.from_pretrained(margs["model"], revision=margs["revision"], dtype=torch.bfloat16,
                                                local_files_only=True).to(args.device).eval()
    memory = load_sidecar(qwen, tokenizer, ckpt)
    memory.model.train(False)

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
        random.Random(1).shuffle(val)
        skip = int(margs.get("val_rows", 512))
        rows, calibration = val[skip:skip + args.squad_rows], val[skip + args.squad_rows:]
        data_hash = hashlib.sha256((args.squad_dir / "manifest.json").read_bytes()).hexdigest()
        for r in rows:
            r["answers"] = r["aliases"]
    if args.limit:
        rows = rows[: args.limit]
    position = {r["question_id"]: i for i, r in enumerate(rows)}
    conditions = [c for c in args.conditions.split(",") if not (args.data == "squad" and c.startswith("counterfactual"))]
    if args.data == "counterfactual":
        conditions = [c for c in conditions if c != "counterfactual_record"]

    with torch.no_grad():  # memory size: cells per passage over the evaluated passages
        cells = []
        for start in range(0, len(rows), args.batch_size):
            cells += memory.memory_cells(memory.write([r["passage"] for r in rows[start:start + args.batch_size]]))
    width = memory.config.memory_width
    passage_tokens = [len(tokenizer(r["passage"], add_special_tokens=False)["input_ids"]) for r in rows]
    run_meta = {"issue": 24, "checkpoint": str(args.checkpoint), "selected_step": ckpt.get("selected_step"),
                "memory_config": ckpt["memory_config"], "data": args.data, "data_manifest_sha256": data_hash,
                "cells_per_passage_mean": round(sum(cells) / len(cells), 2),
                "record_bytes_bf16": round(sum(cells) / len(cells) * 2 * width * 2),
                "record_bytes_note": "mean over evaluated passages, keys + values, bf16 (cells alone: half)",
                "passage_tokens_mean": round(sum(passage_tokens) / len(passage_tokens), 2),
                "passage_bytes_mean": round(sum(len(r["passage"].encode()) for r in rows) / len(rows), 1),
                "writer_passes_per_passage": 1,
                "prompt_versions": {"question": QUESTION_PROMPT_VERSION, "source": "repro render_source_episode",
                                    "reconstruct": "repro render_application_episode"},
                "max_new_tokens": args.max_new_tokens, "decoding": "greedy", "enable_thinking": False,
                "model": margs["model"], "revision": margs["revision"], "limit": args.limit,
                "repository_commit": git("rev-parse", "HEAD"), "working_tree_dirty": bool(git("status", "--porcelain")),
                "torch": torch.__version__}

    args.output_dir.mkdir(parents=True, exist_ok=True)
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
                prompts = [render_question(r["question"]) for r in batch]
                with torch.no_grad():
                    state = memory.write(passages) if passages is not None else None
                    predictions = memory.generate(prompts, state, args.max_new_tokens)
                lengths = memory.context_tokens(prompts)
                for row, prediction, length in zip(batch, predictions, lengths, strict=True):
                    exact, f1 = score_prediction(prediction, row["answers"])
                    record = {"question_id": row["question_id"], "prediction": prediction, "exact_match": exact,
                              "f1": f1, "context_tokens": length}
                    cf = None
                    if condition == "counterfactual_record":
                        cf = row["counterfactual"]
                    elif condition in ("same_type_record", "nonsense_record"):
                        cf = row["counterfactual"][condition.removesuffix("_record")]
                    if cf is not None:
                        cf_exact, cf_f1 = score_prediction(prediction, cf["aliases"])
                        record.update({"cf_follow_exact_match": cf_exact, "cf_follow_f1": cf_f1,
                                       "cf_valid": cf["valid"]})
                    if "answer_type" in row:
                        record.update({"answer_type": row["answer_type"], "type_agree": row["type_agree"]})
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
                texts = memory.generate([render_reconstruct()] * len(batch), memory.write([r["passage"] for r in batch]),
                                        args.reconstruct_tokens)
            out_rows += [{"question_id": r["question_id"], "passage": r["passage"], "reconstruction": t}
                         for r, t in zip(batch, texts, strict=True)]
        path = args.output_dir / "reconstructions.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows), encoding="utf-8")
        exact = sum(r["reconstruction"].strip() == r["passage"].strip() for r in out_rows) / len(out_rows)
        print(json.dumps({"reconstructions": len(out_rows), "exact_reconstruction": round(100 * exact, 2)}), flush=True)


if __name__ == "__main__":
    main()
