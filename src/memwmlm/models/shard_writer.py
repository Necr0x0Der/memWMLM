"""Streaming delta-rule writer for sharded memory states (issue #19).

Writes any list of passages into one Variant-1 state (``DeltaMemoryQwen`` with centred keys and a
learned per-token beta) in batches. Each passage is encoded independently from position 0 (with the
sink token prepended), as in ``run_banks.encode_passages``; the delta rule is then applied token by
token across the batches, so the result equals a one-shot ``build_state`` over the concatenated
tokens while never holding the keys and values of the whole corpus (183k tokens) at once.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from memwmlm.memory import delta_rule
from memwmlm.models.delta_qwen import DeltaMemoryQwen, prepend_sink


class StateWriter:
    def __init__(self, memory: DeltaMemoryQwen, tokenizer, sink_id: int, loras=(), batch_size: int = 64) -> None:
        cfg = memory.config
        if cfg.rule != "delta" or cfg.alpha != 1.0 or cfg.key_expand or cfg.whiten or cfg.read != "linear":
            raise ValueError("StateWriter supports the plain delta rule (alpha 1, no key expansion) only")
        if memory.beta_proj is None:
            raise ValueError("StateWriter expects a learned per-token beta (memory.beta_proj)")
        if not cfg.center_keys or memory.key_mean is None:
            raise ValueError("StateWriter expects centred keys (calibrate_key_mean first)")
        self.m, self.tok, self.sink, self.loras, self.batch_size = memory, tokenizer, sink_id, list(loras), batch_size
        self.device = next(memory.qwen.parameters()).device

    @torch.no_grad()
    def write_encoded(self, ids: Tensor, mask: Tensor, state: Tensor | None) -> Tensor:
        """Write one right-padded, sink-prefixed batch into ``state`` (``[L, Hkv, D, D]`` float32)."""

        m = self.m
        keys, values, written = m.capture_passages(ids, mask)
        hidden = m.last_hidden[:, written]
        keys = keys[:, :, written].float()
        values = values[:, :, written].float()
        mean = torch.stack([m.key_mean[i] for i in m.layer_indices]).to(keys)
        keys = F.normalize(keys - mean[:, :, None, :], dim=-1)
        beta = m.beta_proj(hidden)  # [L, Hkv, T]
        if state is None:
            state = delta_rule.empty_state(keys.shape[:2], m.head_dim, m.head_dim, device=keys.device)
        return delta_rule.write_chunked(state, keys, values, beta, chunk_size=m.config.write_chunk)

    def encode(self, passages: list[str]) -> tuple[Tensor, Tensor]:
        self.tok.padding_side = "right"
        enc = self.tok(passages, padding=True, return_tensors="pt").to(self.device)
        return prepend_sink(enc["input_ids"], enc["attention_mask"], self.sink)

    @torch.no_grad()
    def write(self, passages: list[str]) -> Tensor:
        """Frozen Qwen (application LoRA off) writes ``passages`` in order into a fresh state."""

        for lora in self.loras:
            lora.enabled = False
        try:
            state = None
            for start in range(0, len(passages), self.batch_size):
                ids, mask = self.encode(passages[start : start + self.batch_size])
                state = self.write_encoded(ids, mask, state)
            if state is None:
                state = delta_rule.empty_state((len(self.m.layer_indices), self.m.num_kv_heads), self.m.head_dim,
                                               self.m.head_dim, device=self.device)
            return state
        finally:
            for lora in self.loras:
                lora.enabled = True

    def as_dict(self, state: Tensor) -> dict[int, Tensor]:
        return {index: state[n] for n, index in enumerate(self.m.layer_indices)}
