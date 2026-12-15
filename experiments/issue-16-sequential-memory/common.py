"""Issue #16: code shared by the training, evaluation and analysis scripts of stages 1-6.

Stage 1 part: prompt templates, history rendering, memory writing, model building, the stage-1 automatic
metric (``auto_correct_stage1``, used by ``train_stage1.py``, ``eval_stage1.py`` and ``analyze.py stage1``).

Stage 2 part: the custom split as training records, the session-copy objective, and its metrics.

Everything model-related is reused from the stage-1 part and ``session_memory``; this part adds
(1) loading the oracle questions of one partition of ``split_v1.json`` in the stage-1 record format,
(2) the per-session copy objective of step A: prompt "Reproduce session k ..." + the rendered session
    as the target, user-turn tokens weighted ``user_weight``, cross-entropy computed in checkpointed
    chunks so a 6k-token target does not materialise the full vocabulary logits,
(3) the gate metrics (user-turn token accuracy / loss under own, null and shuffled records),
(4) an automatic metric whose refusal patterns also cover LongMemEval's own abstention phrasing.
The stage-2 metric keeps the plain name ``auto_correct`` (every script from stage 2 on uses it).

Merged on 2026-12-14 from ``stage1_common.py`` and ``stage2_common.py`` with no change in behaviour: the code
of both is unchanged, and only the stage-1 ``auto_correct`` / ``REFUSAL_PATTERNS`` were renamed
``auto_correct_stage1`` / ``REFUSAL_PATTERNS_STAGE1`` because the stage-2 module defined its own.
"""

from __future__ import annotations

import hashlib
import json
import re
import string
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from memwmlm.memory.embedding_memory import MemoryState  # noqa: E402
from memwmlm.models.memory_qwen import FrozenQwenWithMemory, MemoryQwenConfig  # noqa: E402
from memwmlm.models.qwen import QwenChatPromptFormatter  # noqa: E402
from session_memory import ChunkWriter, SessionWriter, TurnWriter, concat_memory, write_session  # noqa: E402
from run_generation import DATA, DATA_SHA256, ordered_sessions, sha256  # noqa: E402

# Official LongMemEval answer template (plain), without the History Chats block, for memory conditions.
MEMORY_TEMPLATE = ("I will give you several history chats between you and a user. Please answer the question based on "
                   "the relevant chat history.\n\nCurrent Date: {}\nQuestion: {}\nAnswer:")
# Official template with the history in context (stage 0), for the LoRA control.
CONTEXT_TEMPLATE = ("I will give you several history chats between you and a user. Please answer the question based on "
                    "the relevant chat history.\n\n\nHistory Chats:\n\n{}\n\nCurrent Date: {}\nQuestion: {}\nAnswer:")
REFUSAL_PATTERNS_STAGE1 = ("not in our previous conversations", "do not have", "don't have", "no information", "not mentioned",
                    "cannot determine", "can't determine", "no mention", "not enough information", "isn't mentioned",
                    "is not specified", "not provided")


def render_session(index: int, date: str, turns: list[dict]) -> str:
    sess = "".join("\n\n{}: {}".format(t["role"], t["content"].strip()) for t in turns)
    return "### Session {}:\nSession Date: {}\nSession Content:\n{}\n".format(index + 1, date, sess)


def render_history(dates: list[str], sessions: list[list[dict]]) -> str:
    return "".join("\n" + render_session(i, d, s) for i, (d, s) in enumerate(zip(dates, sessions, strict=True)))


def build_model(qwen, cells: int, memory_width: int, injection_layers: int, lora_rank: int, heads: int = 8,
                writer: str = "pool", tokenizer=None, reader_layers: list[int] | None = None) -> FrozenQwenWithMemory:
    """``writer``: "pool" (stages 1-6, ``SessionWriter``), "chunk" or "turn" (stage 7; "turn" needs ``tokenizer``).
    ``reader_layers``: 0-based Qwen layers after which the readers (and the application LoRA) sit (stage 8);
    None = the last ``injection_layers`` layers (stages 1-7: 24-27)."""
    config = MemoryQwenConfig(memory_width=memory_width, writer_heads=heads, reader_heads=heads,
                              injection_layers=injection_layers, lora_rank=lora_rank,
                              injection_indices=tuple(reader_layers) if reader_layers else None)
    model = FrozenQwenWithMemory(qwen, config)
    hidden = int(qwen.config.hidden_size)
    param = next(qwen.parameters())
    if writer == "pool":
        model.writer = SessionWriter(hidden, memory_width, cells, heads).to(device=param.device, dtype=param.dtype)
    elif writer == "chunk":
        model.writer = ChunkWriter(hidden, memory_width, cells, heads).to(device=param.device, dtype=param.dtype)
    elif writer == "turn":
        assert tokenizer is not None, "the turn writer needs the tokenizer"
        model.writer = TurnWriter(hidden, memory_width, heads).to(device=param.device, dtype=param.dtype)
        model.writer.tokenizer = tokenizer
    else:
        raise ValueError(writer)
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


def auto_correct_stage1(prediction: str, gold: str, question_type: str) -> bool:
    """Automatic metric: refusal pattern for abstention, else normalised gold-string containment."""
    pred = normalize(prediction)
    if question_type == "abstention" or gold.startswith("That information is not"):
        return any(p in prediction.lower() for p in REFUSAL_PATTERNS_STAGE1)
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


# ---------------------------------------------------------------- stage 2
SPLIT = Path(__file__).with_name("split_v1.json")
COPY_PROMPT = "Reproduce session {} of our chat history from memory."
REFUSAL_PATTERNS = ("not in our previous conversations", "do not have", "don't have", "no information", "not mentioned",
                    "cannot determine", "can't determine", "no mention", "not enough information", "isn't mentioned",
                    "is not specified", "not provided", "is not enough", "did not mention", "didn't mention",
                    "not mention", "no record", "never mentioned", "haven't mentioned", "have not mentioned")


def load_partition(name: str, data: Path = DATA) -> list[dict]:
    """Questions of one partition as stage-1 training records (sessions date-sorted; one history per question)."""
    assert sha256(data) == DATA_SHA256, "oracle file hash mismatch"
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    ids = set(split["partitions"][name])
    entries = [e for e in json.loads(data.read_text(encoding="utf-8")) if e["question_id"] in ids]
    assert len(entries) == len(ids), (len(entries), len(ids))
    records = []
    for e in entries:
        sess = ordered_sessions(e)
        qid = e["question_id"]
        records.append({
            "question_id": qid, "history_id": qid,
            "question_type": "abstention" if qid.endswith("_abs") else e["question_type"],
            "base_type": e["question_type"], "question": e["question"], "question_date": e["question_date"],
            "answer": str(e["answer"]), "haystack_dates": [s[0] for s in sess], "haystack_session_ids": [s[1] for s in sess],
            "haystack_sessions": [s[2] for s in sess],
        })
    records.sort(key=lambda r: r["question_id"])
    return records


def unique_sessions(records: list[dict]) -> list[dict]:
    """Distinct sessions (by text) of the records' histories, with the ordinal they have in their history."""
    seen, out = set(), []
    for r in records:
        for k, (date, turns) in enumerate(zip(r["haystack_dates"], r["haystack_sessions"], strict=True)):
            h = hashlib.sha1(json.dumps(turns, sort_keys=True).encode()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            out.append({"hash": h, "ordinal": k, "date": date, "turns": turns, "history_id": r["history_id"]})
    return out


def session_source(tokenizer, formatter, session: dict, max_tokens: int) -> tuple[Tensor, Tensor]:
    """The writer's input for a session: exactly what ``write_history`` encodes."""
    text = formatter(render_session(session["ordinal"], session["date"], session["turns"]))
    enc = tokenizer(text, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=max_tokens)
    return enc["input_ids"], enc["attention_mask"]


def copy_target(tokenizer, formatter, session: dict, max_tokens: int, user_weight: float) -> tuple[Tensor, Tensor, Tensor]:
    """input_ids, labels (-100 on the prompt) and per-token weights for the copy objective.

    The target is the rendered session (same text the writer saw), tokenised piece by piece so that the
    tokens of each user turn are known: header, then "\\n\\nrole: content" per turn, then EOS.
    """
    k = session["ordinal"]
    prompt_ids = tokenizer(formatter(COPY_PROMPT.format(k + 1)), add_special_tokens=False).input_ids
    header = "### Session {}:\nSession Date: {}\nSession Content:\n".format(k + 1, session["date"])
    pieces = [(header, 1.0)]
    for t in session["turns"]:
        pieces.append(("\n\n{}: {}".format(t["role"], t["content"].strip()), user_weight if t["role"] == "user" else 1.0))
    pieces.append(("\n", 1.0))
    ids, weights = list(prompt_ids), [0.0] * len(prompt_ids)
    for text, w in pieces:
        toks = tokenizer(text, add_special_tokens=False).input_ids
        ids.extend(toks)
        weights.extend([w] * len(toks))
    ids.append(tokenizer.eos_token_id)
    weights.append(1.0)
    ids, weights = ids[: max_tokens + len(prompt_ids)], weights[: max_tokens + len(prompt_ids)]
    labels = [-100 if w == 0.0 else i for i, w in zip(ids, weights, strict=True)]
    return torch.tensor([ids]), torch.tensor([labels]), torch.tensor([weights])


def _chunk_terms(lm_head, hidden: Tensor, labels: Tensor, weights: Tensor) -> Tensor:
    logits = lm_head(hidden).float()
    ce = F.cross_entropy(logits, labels, reduction="none", ignore_index=-100)
    valid = (labels != -100).float()
    user = (weights > 1.0).float() * valid
    correct = (logits.argmax(-1) == labels).float() * valid
    return torch.stack([(ce * weights).sum(), (weights * valid).sum(), (ce * user).sum(), user.sum(), (correct * user).sum()])


def copy_loss(model, hidden: Tensor, labels: Tensor, weights: Tensor, chunk: int = 1024, grad: bool = True) -> dict[str, Tensor]:
    """Weighted mean cross-entropy over the target tokens from the last hidden states, computed in chunks.

    Returns the weighted loss (differentiable) plus user-turn loss and user-turn token accuracy (detached).
    hidden: [1, T, H] last hidden states; labels/weights: [1, T]; token t is predicted from position t-1.
    """
    h = hidden[0, :-1]
    y = labels[0, 1:].to(h.device)
    w = weights[0, 1:].to(h.device, dtype=torch.float32)
    totals = torch.zeros(5, device=h.device)
    lm_head = model.qwen.lm_head
    for s in range(0, h.shape[0], chunk):
        hs, ys, ws = h[s : s + chunk], y[s : s + chunk], w[s : s + chunk]
        if grad and hs.requires_grad:
            terms = checkpoint(_chunk_terms, lm_head, hs, ys, ws, use_reentrant=False)
        else:
            terms = _chunk_terms(lm_head, hs, ys, ws)
        totals = totals + terms
    loss = totals[0] / totals[1].clamp(min=1.0)
    return {"loss": loss, "user_loss": (totals[2] / totals[3].clamp(min=1.0)).detach(),
            "user_accuracy": (totals[4] / totals[3].clamp(min=1.0)).detach(), "user_tokens": totals[3].detach()}


def last_hidden(model, input_ids: Tensor, memory) -> Tensor:
    """Last-layer hidden states of the frozen model with the memory read through the injected readers."""
    ids = input_ids.to(model.device)
    with model.read_memory(memory), model.lora_mode("application"):
        out = model.qwen.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, return_dict=True)
    return out.last_hidden_state


def auto_correct(prediction: str, gold: str, question_type: str) -> bool:
    """Stage-1 automatic metric with refusal patterns that also match LongMemEval's abstention answers."""
    pred = normalize(prediction)
    if question_type == "abstention":
        return any(p in prediction.lower() for p in REFUSAL_PATTERNS)
    g = normalize(gold)
    if g in pred:
        return True
    nums = re.findall(r"\d+(?:\.\d+)?", g)
    if nums and len(nums) == 1:
        found = re.findall(r"\d+(?:\.\d+)?", pred)
        return bool(found) and found[0] == nums[0]
    return False


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)
