"""Issue #16 stage 2: the custom split as training records, the session-copy objective, and its metrics.

Everything model-related is reused from stage 1 (``stage1_common``, ``session_memory``); this module adds
(1) loading the oracle questions of one partition of ``split_v1.json`` in the stage-1 record format,
(2) the per-session copy objective of step A: prompt "Reproduce session k ..." + the rendered session
    as the target, user-turn tokens weighted ``user_weight``, cross-entropy computed in checkpointed
    chunks so a 6k-token target does not materialise the full vocabulary logits,
(3) the gate metrics (user-turn token accuracy / loss under own, null and shuffled records),
(4) an automatic metric whose refusal patterns also cover LongMemEval's own abstention phrasing.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage1_common import ROOT, normalize, render_session  # noqa: E402
from run_generation import DATA, DATA_SHA256, ordered_sessions, sha256  # noqa: E402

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
