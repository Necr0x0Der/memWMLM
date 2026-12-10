"""Issue #24 step 1: the bAbI per-token sidecar (``FrozenQwenWithMemory``, unchanged) on the #22 task.

Wraps ``memwmlm.models.memory_qwen.FrozenQwenWithMemory`` with the operations that #22's ``RecordMemory`` offers:
write passages into memory, teacher-forced answer / reconstruction loss, greedy generation with a KV cache.

Prompts:
  * source: the repro source prompt (``memwmlm.tasks.repro_memory``) with the passage, as the checkpoint was trained;
  * question: the #6 context prompt with an empty passage slot (#22 ``render_record_question`` without the soft
    tokens): the passage is reachable only through memory;
  * reconstruction: the repro application prompt ("Reproduce the passage from memory." / "Passage:").
All prompts go through the Qwen chat template (thinking off), as in repro and #22.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import Tensor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "issue-22-record-fidelity"))
from record_model import MARK, render_record_question  # noqa: E402

from memwmlm.memory.embedding_memory import MemoryState  # noqa: E402
from memwmlm.models.memory_qwen import FrozenQwenWithMemory, MemoryQwenConfig  # noqa: E402
from memwmlm.tasks.repro_memory import REPRO_INSTRUCTION, SOURCE_INSTRUCTION  # noqa: E402

QUESTION_PROMPT_VERSION = "sidecar_context_empty_slot_v1"


def render_source(passage: str) -> str:
    """repro ``render_source_episode`` for a passage."""

    return "\n\n".join((SOURCE_INSTRUCTION, "Passage:", passage))


def render_question(question: str) -> str:
    """#6 context prompt, passage slot empty ("[1]" followed by the blank line)."""

    return render_record_question(question).replace(MARK, "")


def render_reconstruct() -> str:
    """repro ``render_application_episode`` (whole passage)."""

    return "\n\n".join((REPRO_INSTRUCTION, "Passage:"))


def select(memory: MemoryState, index: list[int] | Tensor) -> MemoryState:
    return MemoryState(keys=memory.keys[index], values=memory.values[index],
                       mask=None if memory.mask is None else memory.mask[index])


class SidecarMemory:
    def __init__(self, qwen: torch.nn.Module, tokenizer, config: MemoryQwenConfig) -> None:
        self.model = FrozenQwenWithMemory(qwen, config)
        self.tokenizer = tokenizer
        self.config = config
        self.end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.stop = {self.end_id, tokenizer.eos_token_id}
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    @property
    def device(self) -> torch.device:
        return self.model.device

    def chat(self, text: str) -> str:
        return self.tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)

    def write(self, passages: list[str]) -> MemoryState:
        """One cell per source token (right-padded; pad cells masked), as in repro training."""

        enc = self.tokenizer([self.chat(render_source(p)) for p in passages], add_special_tokens=True,
                             padding=True, return_tensors="pt")
        return self.model.write_memory(enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device))

    def memory_cells(self, memory: MemoryState) -> list[int]:
        return (~memory.mask).sum(dim=1).tolist() if memory.mask is not None else [memory.keys.shape[1]] * len(memory.keys)

    def lm_loss(self, texts: list[str], memory: MemoryState | None, targets: list[str]) -> Tensor:
        """Mean token CE of ``targets`` (+ <|im_end|>) after the chat-formatted ``texts`` (right padding)."""

        seqs, starts = [], []
        for text, target in zip(texts, targets, strict=True):
            prefix = self.tokenizer(self.chat(text), add_special_tokens=True).input_ids
            tgt = self.tokenizer(target, add_special_tokens=False).input_ids + [self.end_id]
            seqs.append(prefix + tgt)
            starts.append(len(prefix))
        width = max(map(len, seqs))
        ids = torch.full((len(seqs), width), self.pad_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        labels = torch.full_like(ids, -100)
        for i, (s, start) in enumerate(zip(seqs, starts, strict=True)):
            ids[i, :len(s)] = torch.tensor(s)
            mask[i, :len(s)] = 1
            labels[i, start:len(s)] = torch.tensor(s[start:])
        ids, mask, labels = ids.to(self.device), mask.to(self.device), labels.to(self.device)
        logits = self.model(input_ids=ids, attention_mask=mask, memory=memory, use_cache=False).logits
        return torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                                                 labels[:, 1:].reshape(-1), ignore_index=-100)

    def context_tokens(self, texts: list[str]) -> list[int]:
        return [len(self.tokenizer(self.chat(t), add_special_tokens=True).input_ids) for t in texts]

    @torch.no_grad()
    def generate(self, texts: list[str], memory: MemoryState | None, max_new_tokens: int) -> list[str]:
        """Greedy decoding, left padding, explicit position ids, KV cache; memory is read at every step."""

        from transformers import DynamicCache

        rows = [self.tokenizer(self.chat(t), add_special_tokens=True).input_ids for t in texts]
        width = max(map(len, rows))
        ids = torch.full((len(rows), width), self.pad_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, r in enumerate(rows):
            ids[i, width - len(r):] = torch.tensor(r)
            mask[i, width - len(r):] = 1
        ids, mask = ids.to(self.device), mask.to(self.device)
        positions = (mask.cumsum(-1) - 1).clamp_min(0)
        cache = DynamicCache()
        out = self.model(input_ids=ids, attention_mask=mask, position_ids=positions, memory=memory,
                         past_key_values=cache, use_cache=True, logits_to_keep=1)
        generated = [[] for _ in rows]
        done = [False] * len(rows)
        next_pos = positions[:, -1:] + 1
        for _ in range(max_new_tokens):
            token = out.logits[:, -1].argmax(-1)
            for i, t in enumerate(token.tolist()):
                if not done[i]:
                    if t in self.stop:
                        done[i] = True
                    else:
                        generated[i].append(t)
            if all(done):
                break
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
            out = self.model(input_ids=token[:, None], attention_mask=mask, position_ids=next_pos, memory=memory,
                             past_key_values=out.past_key_values, use_cache=True)
            next_pos = next_pos + 1
        return [self.tokenizer.decode(g, skip_special_tokens=True).strip() for g in generated]


def load_sidecar(qwen, tokenizer, ckpt: dict) -> SidecarMemory:
    memory = SidecarMemory(qwen, tokenizer, MemoryQwenConfig.from_checkpoint(ckpt["memory_config"]))
    memory.model.load_trainable_state_dict(ckpt["sidecar_state_dict"])
    return memory
