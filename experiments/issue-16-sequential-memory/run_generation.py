#!/usr/bin/env python3
"""Issue #16 stage 0: answer LongMemEval oracle questions with the full history in context.

Builds the official LongMemEval prompt (``orig-session`` + ``nl`` rendering, sessions
sorted by date) for one frozen Qwen3 model and writes one record per question to
``runs/issue-16/gen-<model>-<prompt>.jsonl``. Resumable: completed ids are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from memwmlm.models.qwen import QwenChatPromptFormatter  # noqa: E402

RUNS = ROOT / "runs" / "issue-16"
DATA = RUNS / "longmemeval_oracle.json"
DATA_SHA256 = "821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c"
DATE_FORMAT = "%Y/%m/%d (%a) %H:%M"

# Verbatim from LongMemEval src/generation/run_generation.py (orig-session, nl, no notes).
TEMPLATES = {
    "plain": (
        "I will give you several history chats between you and a user. Please answer the "
        "question based on the relevant chat history.\n\n\nHistory Chats:\n\n{}\n\n"
        "Current Date: {}\nQuestion: {}\nAnswer:"
    ),
    "cot": (
        "I will give you several history chats between you and a user. Please answer the "
        "question based on the relevant chat history. Answer the question step by step: first "
        "extract all the relevant information, and then reason over the information to get the "
        "answer.\n\n\nHistory Chats:\n\n{}\n\nCurrent Date: {}\nQuestion: {}\nAnswer (step by step):"
    ),
}
MAX_NEW_TOKENS = {"plain": 256, "cot": 1024}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_revision() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def ordered_sessions(entry: dict) -> list[tuple[str, str, list[dict]]]:
    """(date, session_id, turns) sorted by parsed date; stable, original order on ties."""
    triples = list(zip(entry["haystack_dates"], entry["haystack_session_ids"], entry["haystack_sessions"], strict=True))
    return sorted(triples, key=lambda t: datetime.strptime(t[0], DATE_FORMAT))


def render_history(sessions: list[tuple[str, str, list[dict]]]) -> str:
    history = ""
    for i, (date, _sid, turns) in enumerate(sessions):
        sess = "".join("\n\n{}: {}".format(turn["role"], turn["content"].strip()) for turn in turns)
        history += "\n### Session {}:\nSession Date: {}\nSession Content:\n{}\n".format(i + 1, date, sess)
    return history


def build_task(entry: dict, prompt: str) -> tuple[str, list[str]]:
    sessions = ordered_sessions(entry)
    history = render_history(sessions)
    return TEMPLATES[prompt].format(history, entry["question_date"], entry["question"]), [s[1] for s in sessions]


def read_completed(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(line)["question_id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--prompt", choices=sorted(TEMPLATES), default="plain")
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--output", type=Path, default=None, help="default runs/issue-16/gen-<model>-<prompt>.jsonl")
    p.add_argument("--max-new-tokens", type=int, default=None, help="default 256 (plain) / 1024 (cot)")
    p.add_argument("--max-input-tokens", type=int, default=32768)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=None, help="first N questions only (smoke test)")
    p.add_argument("--dry-run", action="store_true", help="render prompts and count tokens; no model")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    max_new = args.max_new_tokens or MAX_NEW_TOKENS[args.prompt]
    tag = args.model.split("/")[-1]
    output = args.output or RUNS / f"gen-{tag}-{args.prompt}.jsonl"
    data_hash = sha256(args.data)
    if args.data == DATA and data_hash != DATA_SHA256:
        raise ValueError(f"{args.data} has SHA-256 {data_hash}, expected {DATA_SHA256}")
    entries = json.loads(args.data.read_text(encoding="utf-8"))
    if args.limit:
        entries = entries[: args.limit]

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    formatter = QwenChatPromptFormatter(tokenizer)

    if args.dry_run:
        lengths = []
        for e in entries:
            task, _ = build_task(e, args.prompt)
            lengths.append(len(tokenizer(formatter(task), add_special_tokens=False)["input_ids"]))
        print(f"{len(lengths)} prompts; tokens mean {sum(lengths)/len(lengths):.0f} max {max(lengths)}")
        print(formatter(build_task(entries[0], args.prompt)[0])[:1500])
        return

    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, dtype=getattr(torch, args.dtype), local_files_only=True
    ).to(args.device)
    model.eval()

    output.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "issue": 16,
        "stage": "0 gap check",
        "model": args.model,
        "requested_revision": args.revision,
        "resolved_model_revision": getattr(model.config, "_commit_hash", None),
        "prompt": args.prompt,
        "template": TEMPLATES[args.prompt],
        "history_format": "LongMemEval orig-session + nl; sessions sorted by parsed date, stable",
        "chat_template": "one user turn, enable_thinking=False, add_generation_prompt=True",
        "do_sample": False,
        "max_new_tokens": max_new,
        "max_input_tokens": args.max_input_tokens,
        "dtype": args.dtype,
        "batch_size": 1,
        "data": str(args.data.relative_to(ROOT)),
        "data_sha256": data_hash,
        "n_questions": len(entries),
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "repository_commit": git_revision(),
        "started": datetime.now().isoformat(timespec="seconds"),
    }
    output.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    completed = read_completed(output)
    pending = [e for e in entries if e["question_id"] not in completed]
    print(f"{len(completed)} done, {len(pending)} pending -> {output}", flush=True)
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    eos_ids = {tokenizer.eos_token_id, tokenizer.pad_token_id}
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if im_end is not None:
        eos_ids.add(im_end)

    with output.open("a", encoding="utf-8") as out:
        for n, entry in enumerate(pending, 1):
            task, session_order = build_task(entry, args.prompt)
            prompt_text = formatter(task)
            inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
            n_prompt = inputs["input_ids"].shape[1]
            if n_prompt > args.max_input_tokens:
                raise ValueError(f"{entry['question_id']}: prompt has {n_prompt} tokens > {args.max_input_tokens}")
            inputs = inputs.to(args.device)
            t0 = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(
                    **inputs, do_sample=False, max_new_tokens=max_new, pad_token_id=tokenizer.pad_token_id
                )
            new_ids = generated[0, n_prompt:]
            n_out = int(new_ids.shape[0])
            finished = n_out < max_new or int(new_ids[-1]) in eos_ids
            hypothesis = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            record = {
                "question_id": entry["question_id"],
                "question_type": entry["question_type"],
                "question": entry["question"],
                "question_date": entry["question_date"],
                "answer": entry["answer"],  # gold, kept for judging only; never in the prompt
                "hypothesis": hypothesis,
                "n_sessions": len(session_order),
                "session_order": session_order,
                "prompt_tokens": n_prompt,
                "output_tokens": n_out,
                "finished": finished,
                "seconds": round(time.perf_counter() - t0, 2),
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            if n % 25 == 0 or n == len(pending):
                print(f"{n}/{len(pending)} {entry['question_id']} tokens {n_prompt}+{n_out} {record['seconds']}s", flush=True)

    if args.device.startswith("cuda"):
        meta["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    meta["finished"] = datetime.now().isoformat(timespec="seconds")
    output.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
