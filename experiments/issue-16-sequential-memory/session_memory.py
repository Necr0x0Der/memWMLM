"""Issue #16 stage 1: one memory record (R pooled cells) per session.

``SessionWriter`` replaces ``FrozenQwenWithMemory.writer`` (same call signature:
``(source_states, source_mask) -> MemoryState``). It pools a session's frozen
last-layer states into R cells through learned queries (the repo's first pooled
writer, commit 06ac4f0) and adds a learned embedding of the session's ordinal
position in the history, so the reader can tell earlier sessions from later ones.

Memory for a history = concatenation of its sessions' records (``concat_memory``).
Bytes per session (bf16) = R * 2 * memory_width * 2.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from memwmlm.memory.embedding_memory import MemoryState


class SessionWriter(nn.Module):
    def __init__(self, hidden_size: int, memory_width: int, cells: int, heads: int, max_sessions: int = 64) -> None:
        super().__init__()
        if memory_width % heads:
            raise ValueError("memory_width must be divisible by heads")
        self.cells = cells
        self.queries = nn.Parameter(torch.empty(1, cells, memory_width))
        self.position = nn.Embedding(max_sessions, memory_width)  # ordinal position of the session in the history
        self.source_projection = nn.Linear(hidden_size, memory_width, bias=False)
        self.attention = nn.MultiheadAttention(memory_width, heads, batch_first=True)
        self.norm = nn.LayerNorm(memory_width)
        self.mlp = nn.Sequential(
            nn.Linear(memory_width, 2 * memory_width), nn.SiLU(), nn.Linear(2 * memory_width, memory_width)
        )
        self.key_projection = nn.Linear(memory_width, memory_width, bias=False)
        self.value_projection = nn.Linear(memory_width, memory_width, bias=False)
        nn.init.normal_(self.queries, std=0.02)
        nn.init.normal_(self.position.weight, std=0.02)
        self._ordinal: Tensor | None = None  # set by ``write_session`` before each call

    def forward(self, source_states: Tensor, source_mask: Tensor) -> MemoryState:
        batch = source_states.shape[0]
        source = self.source_projection(source_states)
        queries = self.queries.expand(batch, -1, -1)
        if self._ordinal is not None:
            queries = queries + self.position(self._ordinal).unsqueeze(1)
        pooled, _ = self.attention(queries, source, source, key_padding_mask=~source_mask.bool(), need_weights=False)
        cells = self.norm(queries + pooled)
        cells = cells + self.mlp(cells)
        mask = torch.zeros(batch, self.cells, dtype=torch.bool, device=cells.device)
        return MemoryState(keys=self.key_projection(cells), values=self.value_projection(cells), mask=mask)

    def bytes_per_session(self, bytes_per_element: int = 2) -> int:
        return self.cells * 2 * self.queries.shape[-1] * bytes_per_element


def write_session(model: nn.Module, input_ids: Tensor, attention_mask: Tensor, ordinal: int) -> MemoryState:
    """Write one session (batch of histories' k-th session) as record number ``ordinal`` (0-based)."""
    writer = model.writer
    writer._ordinal = torch.full((input_ids.shape[0],), ordinal, dtype=torch.long, device=input_ids.device)
    try:
        return model.write_memory(input_ids, attention_mask)
    finally:
        writer._ordinal = None


def concat_memory(states: list[MemoryState]) -> MemoryState:
    return MemoryState(
        keys=torch.cat([s.keys for s in states], dim=1),
        values=torch.cat([s.values for s in states], dim=1),
        mask=torch.cat([s.mask for s in states], dim=1),
    )


def null_memory(memory: MemoryState) -> MemoryState:
    return MemoryState(keys=torch.zeros_like(memory.keys), values=torch.zeros_like(memory.values), mask=memory.mask)


def select_rows(memory: MemoryState, index: int) -> MemoryState:
    return MemoryState(keys=memory.keys[index : index + 1], values=memory.values[index : index + 1],
                       mask=memory.mask[index : index + 1] if memory.mask is not None else None)
