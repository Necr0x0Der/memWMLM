"""Issue #16 stage 1: shared rendering, memory writing, model building and the automatic metric."""

from __future__ import annotations

import json
import re
import string
import sys
from pathlib import Path

import torch
from torch import Tensor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from memwmlm.memory.embedding_memory import MemoryState  # noqa: E402
from memwmlm.models.memory_qwen import FrozenQwenWithMemory, MemoryQwenConfig  # noqa: E402
from memwmlm.models.qwen import QwenChatPromptFormatter  # noqa: E402
from session_memory import SessionWriter, concat_memory, write_session  # noqa: E402

# Official LongMemEval answer template (plain), without the History Chats block, for memory conditions.
MEMORY_TEMPLATE = ("I will give you several history chats between you and a user. Please answer the question based on "
                   "the relevant chat history.\n\nCurrent Date: {}\nQuestion: {}\nAnswer:")
# Official template with the history in context (stage 0), for the LoRA control.
CONTEXT_TEMPLATE = ("I will give you several history chats between you and a user. Please answer the question based on "
                    "the relevant chat history.\n\n\nHistory Chats:\n\n{}\n\nCurrent Date: {}\nQuestion: {}\nAnswer:")
REFUSAL_PATTERNS = ("not in our previous conversations", "do not have", "don't have", "no information", "not mentioned",
                    "cannot determine", "can't determine", "no mention", "not enough information", "isn't mentioned",
                    "is not specified", "not provided")


def render_session(index: int, date: str, turns: list[dict]) -> str:
    sess = "".join("\n\n{}: {}".format(t["role"], t["content"].strip()) for t in turns)
    return "### Session {}:\nSession Date: {}\nSession Content:\n{}\n".format(index + 1, date, sess)


def render_history(dates: list[str], sessions: list[list[dict]]) -> str:
    return "".join("\n" + render_session(i, d, s) for i, (d, s) in enumerate(zip(dates, sessions, strict=True)))


def build_model(qwen, cells: int, memory_width: int, injection_layers: int, lora_rank: int, heads: int = 8) -> FrozenQwenWithMemory:
    config = MemoryQwenConfig(memory_width=memory_width, writer_heads=heads, reader_heads=heads,
                              injection_layers=injection_layers, lora_rank=lora_rank)
    model = FrozenQwenWithMemory(qwen, config)
    hidden = int(qwen.config.hidden_size)
    param = next(qwen.parameters())
    model.writer = SessionWriter(hidden, memory_width, cells, heads).to(device=param.device, dtype=param.dtype)
    return model


def write_history(model, tokenizer, formatter: QwenChatPromptFormatter, dates: list[str], sessions: list[list[dict]],
                  max_session_tokens: int, max_sessions: int, one_shot: bool = False) -> MemoryState:
    """Write each session as its own record (or the whole history as one source when ``one_shot``)."""
    device = model.device
    if one_shot:
        text = formatter(render_history(dates[:max_sessions], sessions[:max_sessions]))
        enc = tokenizer(text, return_tensors="pt", add_special_tokens=False, truncation=True,
                        max_length=max_session_tokens * max(1, min(len(sessions), max_sessions)))
        n = min(len(sessions), max_sessions)
        states = []
        for k in range(n):  # n records with ordinals 0..n-1, all written from the whole history
            states.append(write_session(model, enc["input_ids"].to(device), enc["attention_mask"].to(device), k))
        return concat_memory(states)
    states = []
    for k, (date, turns) in enumerate(list(zip(dates, sessions, strict=True))[:max_sessions]):
        text = formatter(render_session(k, date, turns))
        enc = tokenizer(text, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=max_session_tokens)
        states.append(write_session(model, enc["input_ids"].to(device), enc["attention_mask"].to(device), k))
    return concat_memory(states)


def stack_memories(memories: list[MemoryState]) -> MemoryState:
    """Pad per-history memories (1 row each) to a batch; padded cells are masked out."""
    n = max(m.keys.shape[1] for m in memories)
    keys, values, masks = [], [], []
    for m in memories:
        pad = n - m.keys.shape[1]
        keys.append(torch.nn.functional.pad(m.keys, (0, 0, 0, pad)))
        values.append(torch.nn.functional.pad(m.values, (0, 0, 0, pad)))
        masks.append(torch.nn.functional.pad(m.mask, (0, pad), value=True))
    return MemoryState(keys=torch.cat(keys), values=torch.cat(values), mask=torch.cat(masks))


def repeat_rows(memory: MemoryState, counts: list[int]) -> MemoryState:
    idx = torch.tensor([i for i, c in enumerate(counts) for _ in range(c)], device=memory.keys.device)
    return MemoryState(keys=memory.keys[idx], values=memory.values[idx], mask=memory.mask[idx])


def answer_batch(tokenizer, prompts: list[str], answers: list[str], device, leading_space: bool = True,
                 add_eos: list[bool] | None = None) -> tuple[Tensor, Tensor, Tensor, int]:
    """Left-padded prompt + answer + EOS with loss only on the answer tokens.

    Returns (input_ids, attention_mask, labels, keep): the answers end at the last position, so the
    model only needs the logits of the last ``keep`` positions (``logits_to_keep``), which keeps memory
    small for long in-context prompts. ``leading_space`` (stage-1 behaviour) prepends " " to the answer;
    stage 2 with model-format targets passes False, since the assistant prefix already ends in a newline.
    ``add_eos`` (per answer, default all True) omits the EOS label for a target that was itself truncated.
    """
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    seqs, a_lens = [], []
    add_eos = add_eos or [True] * len(answers)
    for prompt, answer, with_eos in zip(prompts, answers, add_eos, strict=True):
        p_ids = tokenizer(prompt, add_special_tokens=False).input_ids
        a_ids = tokenizer((" " if leading_space else "") + answer.strip(), add_special_tokens=False).input_ids + ([eos] if with_eos else [])
        seqs.append(p_ids + a_ids)
        a_lens.append(len(a_ids))
    n = max(map(len, seqs))
    ids = torch.full((len(seqs), n), pad, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    labels = torch.full_like(ids, -100)
    for r, (s, a_len) in enumerate(zip(seqs, a_lens, strict=True)):
        ids[r, n - len(s):] = torch.tensor(s, device=device)
        mask[r, n - len(s):] = 1
        labels[r, n - a_len:] = torch.tensor(s[-a_len:], device=device)
    return ids, mask, labels, max(a_lens) + 1


def normalize(text: str) -> str:
    text = text.lower()
    text = "".join(ch if ch not in string.punctuation or ch in "$" else " " for ch in text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def auto_correct(prediction: str, gold: str, question_type: str) -> bool:
    """Automatic metric: refusal pattern for abstention, else normalised gold-string containment."""
    pred = normalize(prediction)
    if question_type == "abstention" or gold.startswith("That information is not"):
        return any(p in prediction.lower() for p in REFUSAL_PATTERNS)
    g = normalize(gold)
    if g in pred:
        return True
    nums = re.findall(r"\d+(?:\.\d+)?", g)
    if nums and len(nums) == 1:  # numeric answers: first number in the prediction must match
        found = re.findall(r"\d+(?:\.\d+)?", pred)
        return bool(found) and found[0] == nums[0]
    return False


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def group_histories(records: list[dict]) -> list[list[dict]]:
    groups: dict[str, list[dict]] = {}
    for r in records:
        groups.setdefault(r.get("history_id", r["question_id"]), []).append(r)
    return list(groups.values())
