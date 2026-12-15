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

import bisect
import re

import torch
from torch import Tensor, nn

from memwmlm.memory.embedding_memory import MemoryState


class SessionWriter(nn.Module):
    kind = "pool"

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



class ChunkWriter(SessionWriter):
    """Stage 7, writer C: ``SessionWriter`` whose cell i attends only to the i-th of ``cells`` contiguous,
    equal-length chunks of the session's (unpadded) tokens. Same parameters and size as the pooled writer."""

    kind = "chunk"

    def forward(self, source_states: Tensor, source_mask: Tensor) -> MemoryState:
        batch, length = source_mask.shape
        source = self.source_projection(source_states)
        queries = self.queries.expand(batch, -1, -1)
        if self._ordinal is not None:
            queries = queries + self.position(self._ordinal).unsqueeze(1)
        blocked = torch.ones(batch, self.cells, length, dtype=torch.bool, device=source_mask.device)
        for b in range(batch):
            valid = source_mask[b].bool().nonzero().flatten()
            n = len(valid)
            for i in range(self.cells):
                blocked[b, i, valid[i * n // self.cells : max((i + 1) * n // self.cells, i * n // self.cells + 1)]] = False
        heads = self.attention.num_heads
        attn_mask = blocked.repeat_interleave(heads, dim=0)  # [batch * heads, cells, length], True = not allowed
        pooled, _ = self.attention(queries, source, source, attn_mask=attn_mask, need_weights=False)
        cells = self.norm(queries + pooled)
        cells = cells + self.mlp(cells)
        mask = torch.zeros(batch, self.cells, dtype=torch.bool, device=cells.device)
        return MemoryState(keys=self.key_projection(cells), values=self.value_projection(cells), mask=mask)


TURN_MARKER = re.compile(r"\n\n(?:user|assistant): ")


def turn_end_positions(tokenizer, ids: list[int]) -> list[int]:
    """Token index of the last token of every turn in one rendered session (no padding in ``ids``).

    Turns are found in character space: the rendered session has one ``"\n\n{role}: "`` marker per turn
    (``render_session``); a turn ends at the character before the next marker, the last turn before
    ``<|im_end|>`` (or at the last token when the session was cut at the token cap). Characters are mapped
    to tokens through the offsets of re-encoding the decoded text, which reproduces ``ids`` exactly
    (asserted), because punctuation and newlines merge into one token (".\n\n"), so no fixed token pattern
    marks a turn boundary.
    """
    text = tokenizer.decode(ids)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    assert enc["input_ids"] == ids, "re-encoding the session does not reproduce its tokens"
    starts = [s for s, _ in enc["offset_mapping"]]
    markers = [m.start() for m in TURN_MARKER.finditer(text)]
    if not markers:
        return [len(ids) - 1]
    ends = [m - 1 for m in markers[1:]]
    close = text.find("<|im_end|>", markers[-1])
    if close == -1:
        ends.append(len(text) - 1)
    else:
        e = close - 1
        while e > markers[-1] and text[e] in "\n ":
            e -= 1
        ends.append(e)
    return [bisect.bisect_right(starts, c) - 1 for c in ends]


class TurnWriter(nn.Module):
    """Stage 7, writer T: one cell per turn, from Qwen's hidden state at the turn's last token.

    cell_j = LayerNorm(W LN(h_j) + e_turn(j) + e_session(k)); cell_j += MLP(cell_j); keys/values projected as
    in ``SessionWriter``. The number of cells equals the number of turns; padded cells are masked. Needs
    ``self.tokenizer`` (set by ``build_model``) so that ``write_session`` can locate the turn ends.
    """

    kind = "turn"

    def __init__(self, hidden_size: int, memory_width: int, heads: int, max_turns: int = 64, max_sessions: int = 64) -> None:
        super().__init__()
        self.max_turns = max_turns
        self.cells = max_turns  # upper bound; the actual count is per session
        self.input_norm = nn.LayerNorm(hidden_size)
        self.source_projection = nn.Linear(hidden_size, memory_width, bias=False)
        self.turn_position = nn.Embedding(max_turns, memory_width)
        self.position = nn.Embedding(max_sessions, memory_width)
        self.norm = nn.LayerNorm(memory_width)
        self.mlp = nn.Sequential(
            nn.Linear(memory_width, 2 * memory_width), nn.SiLU(), nn.Linear(2 * memory_width, memory_width)
        )
        self.key_projection = nn.Linear(memory_width, memory_width, bias=False)
        self.value_projection = nn.Linear(memory_width, memory_width, bias=False)
        nn.init.normal_(self.turn_position.weight, std=0.02)
        nn.init.normal_(self.position.weight, std=0.02)
        self.tokenizer = None
        self._ordinal: Tensor | None = None
        self._turn_ends: list[list[int]] | None = None  # set by ``write_session`` before each call

    def forward(self, source_states: Tensor, source_mask: Tensor) -> MemoryState:
        assert self._turn_ends is not None, "TurnWriter needs write_session (turn ends)"
        batch = source_states.shape[0]
        ends = [e[: self.max_turns] for e in self._turn_ends]
        n = max(len(e) for e in ends)
        index = torch.zeros(batch, n, dtype=torch.long, device=source_states.device)
        mask = torch.ones(batch, n, dtype=torch.bool, device=source_states.device)
        for b, e in enumerate(ends):
            index[b, : len(e)] = torch.tensor(e, device=source_states.device)
            mask[b, : len(e)] = False
        h = source_states.gather(1, index.unsqueeze(-1).expand(-1, -1, source_states.shape[-1]))
        cells = self.source_projection(self.input_norm(h)) + self.turn_position(torch.arange(n, device=h.device)).unsqueeze(0)
        if self._ordinal is not None:
            cells = cells + self.position(self._ordinal).unsqueeze(1)
        cells = self.norm(cells)
        cells = cells + self.mlp(cells)
        return MemoryState(keys=self.key_projection(cells), values=self.value_projection(cells), mask=mask)

    def bytes_per_session(self, bytes_per_element: int = 2) -> None:
        return None  # variable: 2 * memory_width * bytes_per_element per turn


def write_session(model: nn.Module, input_ids: Tensor, attention_mask: Tensor, ordinal: int) -> MemoryState:
    """Write one session (batch of histories' k-th session) as record number ``ordinal`` (0-based)."""
    writer = model.writer
    writer._ordinal = torch.full((input_ids.shape[0],), ordinal, dtype=torch.long, device=input_ids.device)
    if getattr(writer, "kind", "pool") == "turn":
        rows = []
        for ids_row, mask_row in zip(input_ids.tolist(), attention_mask.tolist(), strict=True):
            first = mask_row.index(1)  # left padding
            rows.append([first + p for p in turn_end_positions(writer.tokenizer, ids_row[first:])])
        writer._turn_ends = rows
    try:
        return model.write_memory(input_ids, attention_mask)
    finally:
        writer._ordinal = None
        if hasattr(writer, "_turn_ends"):
            writer._turn_ends = None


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
