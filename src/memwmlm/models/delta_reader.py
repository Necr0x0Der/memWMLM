"""Variant R of issue #6 (README amendment 2026-11-30): a separate trained reader network over the V1 memory.

The memory is the V1 delta-rule state of :class:`memwmlm.models.delta_qwen.DeltaMemoryQwen` (frozen Qwen's own
centred, L2-normalised pre-RoPE keys and values, one ``[D, D]`` state per layer and KV head). Qwen stays frozen,
and its attention does not read the memory; instead, after every decoder layer ``l`` a small network reads that
layer's states from the layer output ``h``:

* hop 1: ``z1 = gelu(down(std(h)))``, ``q1 = L2(W_q1 z1)`` per KV head, ``r1 = q1^T S``;
* hop 2: ``z2 = gelu(down(std(h)) + W_r LN(r1))``, ``q2 = L2(W_q2 z2)``, ``r2 = q2^T S``;
* gate per KV head: ``g = sigmoid(W_g [z1, |r1|, |r2|])``;
* output: ``h + W_up W_dn (g * r2)``; ``W_up`` is zero-initialised and there are no output biases, so an
  untrained reader, or an empty memory (``S = 0`` gives ``r2 = 0``), leaves Qwen exactly unchanged.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class LayerReader(nn.Module):
    def __init__(self, hidden_size: int, n_kv_heads: int, head_dim: int, rank: int) -> None:
        super().__init__()
        width = n_kv_heads * head_dim
        self.n_kv_heads, self.head_dim = n_kv_heads, head_dim
        self.down = nn.Linear(hidden_size, rank)
        self.q1 = nn.Linear(rank, width)
        self.r_norm = nn.LayerNorm(width)
        self.r_down = nn.Linear(width, rank, bias=False)
        self.q2 = nn.Linear(rank, width)
        self.gate = nn.Linear(rank + 2 * n_kv_heads, n_kv_heads)
        self.out_down = nn.Linear(width, rank, bias=False)
        self.out_up = nn.Linear(rank, hidden_size, bias=False)
        nn.init.zeros_(self.out_up.weight)

    def _query(self, z: Tensor) -> Tensor:  # [B, T, width] -> [B, T, Hkv, D], unit length per head
        return F.normalize(z.view(*z.shape[:-1], self.n_kv_heads, self.head_dim), dim=-1)

    @staticmethod
    def _lookup(q: Tensor, state: Tensor) -> Tensor:  # q [B, T, H, D]; state [H, D, D] or [B, H, D, D]
        if state.dim() == 3:
            return torch.einsum("bthk,hkv->bthv", q, state)
        return torch.einsum("bthk,bhkv->bthv", q, state)

    def forward(self, x: Tensor, state: Tensor) -> Tensor:
        """``x``: standardised layer output [B, T, X] (float32) -> additive update [B, T, X]."""

        base = self.down(x)
        z1 = F.gelu(base)
        r1 = self._lookup(self._query(self.q1(z1)), state)  # [B, T, H, D]
        flat1 = r1.flatten(-2)
        z2 = F.gelu(base + self.r_down(self.r_norm(flat1)))
        r2 = self._lookup(self._query(self.q2(z2)), state)
        g = torch.sigmoid(self.gate(torch.cat([z1, r1.norm(dim=-1), r2.norm(dim=-1)], dim=-1)))  # [B, T, H]
        return self.out_up(self.out_down((g[..., None] * r2).flatten(-2)))


class DeltaReader(nn.Module):
    """One :class:`LayerReader` per memory layer, plus fixed per-layer input standardisation."""

    def __init__(self, layer_indices: tuple[int, ...], hidden_size: int, n_kv_heads: int, head_dim: int,
                 rank: int = 64) -> None:
        super().__init__()
        self.layer_indices = tuple(layer_indices)
        self.readers = nn.ModuleList(LayerReader(hidden_size, n_kv_heads, head_dim, rank) for _ in layer_indices)
        self.register_buffer("in_mean", torch.zeros(len(layer_indices), hidden_size))
        self.register_buffer("in_std", torch.ones(len(layer_indices), hidden_size))

    def set_input_stats(self, mean: Tensor, std: Tensor) -> None:
        self.in_mean.copy_(mean)
        self.in_std.copy_(std.clamp_min(1e-3))

    def read(self, n: int, hidden: Tensor, state: Tensor) -> Tensor:
        x = (hidden.float() - self.in_mean[n]) / self.in_std[n]
        return self.readers[n](x, state.float())


class ReaderQwen:
    """Attach a :class:`DeltaReader` after the decoder layers of a Qwen3 causal LM (forward hooks)."""

    def __init__(self, qwen: nn.Module, reader: DeltaReader) -> None:
        self.reader = reader
        self.state: dict[int, Tensor] | None = None
        self.capture: dict[int, list[Tensor]] | None = None  # layer outputs, for input statistics
        layers = qwen.model.layers
        self._handles = [layers[index].register_forward_hook(self._make_hook(n, index))
                         for n, index in enumerate(reader.layer_indices)]

    def _make_hook(self, n: int, index: int):
        def hook(_module: nn.Module, _inputs: tuple, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if self.capture is not None:
                self.capture.setdefault(index, []).append(hidden.detach())
            if self.state is None or index not in self.state:
                return None
            hidden = hidden + self.reader.read(n, hidden, self.state[index]).to(hidden.dtype)
            return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

        return hook

    @contextmanager
    def reading(self, state: dict[int, Tensor] | None) -> Iterator[None]:
        previous, self.state = self.state, state
        try:
            yield
        finally:
            self.state = previous

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()


class QueryLayerReader(nn.Module):
    """Reader v2 (README amendment 2026-11-30), one layer: starts from Qwen's own query.

    ``x`` attention input [B, T, X]; ``q0`` Qwen's pre-RoPE query [B, H, T, D]; ``read(q)`` the V1 linear
    read (-> [B, H, T, D]). Returns the addition to the head outputs [B, T, H, D] (before ``o_proj``) and the
    hop-1 query. All ``up`` matrices and the gate weights start at zero, so at initialisation the output is
    ``gate_init * read(q0)``: the V1 read with a constant gate.
    """

    def __init__(self, hidden_size: int, n_heads: int, head_dim: int, rank: int = 32, gate_rank: int = 16,
                 gate_init: float = 0.1) -> None:
        super().__init__()
        width = n_heads * head_dim
        self.n_heads, self.head_dim = n_heads, head_dim
        self.d1 = nn.Linear(hidden_size, rank, bias=False)
        self.u1 = nn.Linear(rank, width, bias=False)
        self.d2x = nn.Linear(hidden_size, rank, bias=False)
        self.r_norm = nn.LayerNorm(width)
        self.d2r = nn.Linear(width, rank, bias=False)
        self.u2 = nn.Linear(rank, width, bias=False)
        self.dg = nn.Linear(hidden_size, gate_rank, bias=False)
        self.wg = nn.Linear(gate_rank + 2 * n_heads, n_heads, bias=False)
        self.gate_bias = nn.Parameter(torch.full((n_heads,), float(gate_init)))
        self.do = nn.Linear(width, rank, bias=False)
        self.uo = nn.Linear(rank, width, bias=False)
        for layer in (self.u1, self.u2, self.wg, self.uo):
            nn.init.zeros_(layer.weight)

    def _heads(self, flat: Tensor) -> Tensor:  # [B, T, H*D] -> [B, H, T, D]
        return flat.view(*flat.shape[:-1], self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: Tensor, q0: Tensor, read) -> tuple[Tensor, Tensor]:
        x = x.float()
        q1 = q0.float() + self._heads(self.u1(self.d1(x)))
        r1 = read(q1)  # [B, H, T, D]
        flat1 = r1.transpose(1, 2).flatten(-2)  # [B, T, H*D]
        q2 = q1 + self._heads(self.u2(F.gelu(self.d2x(x) + self.d2r(self.r_norm(flat1)))))
        r2 = read(q2)
        flat2 = r2.transpose(1, 2).flatten(-2)
        feats = torch.cat([F.gelu(self.dg(x)), r1.norm(dim=-1).transpose(1, 2), r2.norm(dim=-1).transpose(1, 2)], -1)
        g = self.gate_bias + self.wg(feats)  # [B, T, H]
        out = flat2 + self.uo(self.do(flat2))
        return g[..., None] * out.view(*out.shape[:-1], self.n_heads, self.head_dim), q1


class QueryReader(nn.Module):
    """Reader v2: one :class:`QueryLayerReader` per memory layer (used by ``DeltaMemoryQwen.query_reader``)."""

    def __init__(self, layer_indices: tuple[int, ...], hidden_size: int, n_heads: int, head_dim: int,
                 rank: int = 32, gate_init: float = 0.1) -> None:
        super().__init__()
        self.layer_indices = tuple(layer_indices)
        self.rank, self.gate_init = rank, gate_init
        self.readers = nn.ModuleList(QueryLayerReader(hidden_size, n_heads, head_dim, rank, gate_init=gate_init)
                                     for _ in layer_indices)
        self.position = {index: n for n, index in enumerate(layer_indices)}
        self.queries: dict[int, Tensor] | None = None  # hop-1 queries per layer, when set to {} (retrieval loss)

    def forward(self, index: int, x: Tensor, q0: Tensor, read) -> Tensor:
        out, q1 = self.readers[self.position[index]](x, q0, read)
        if self.queries is not None:
            self.queries[index] = q1
        return out


class SlotRouter(nn.Module):
    """Slotted memory (README amendment 2026-12-01): shared addresses for the write router and read selector.

    ``h`` is the mean residual-stream hidden state of frozen Qwen at ``layer`` over a text's tokens (a passage, or
    a question prompt). ``f = L2(W (h - mu_type) / sigma_type)``; score ``s_k = cos(f, a_k) / tau`` against K learned unit addresses.
    Write: a passage goes to ``argmax_k s_k``; read: the question reads slot k with weight ``softmax_k s_k``.
    """

    def __init__(self, hidden_size: int, slots: int = 16, dim: int = 256, tau: float = 0.1, layer: int = 14) -> None:
        super().__init__()
        self.slots, self.tau, self.layer = slots, tau, layer
        self.proj = nn.Linear(hidden_size, dim, bias=False)
        self.addresses = nn.Parameter(F.normalize(torch.randn(slots, dim), dim=-1))
        # fixed input standardisation per text type (amendment 2026-12-01): 0 = passage, 1 = question
        self.register_buffer("in_mean", torch.zeros(2, hidden_size))
        self.register_buffer("in_std", torch.ones(2, hidden_size))

    def set_input_stats(self, kind: str, mean: Tensor, std: Tensor) -> None:
        self.in_mean[self.KINDS[kind]] = mean
        self.in_std[self.KINDS[kind]] = std.clamp_min(1e-3)

    KINDS = {"passage": 0, "question": 1}

    def forward(self, h: Tensor, kind: str) -> Tensor:  # [B, X] -> scores [B, K]
        t = self.KINDS[kind]
        f = F.normalize(self.proj((h.float() - self.in_mean[t]) / self.in_std[t]), dim=-1)
        return f @ F.normalize(self.addresses, dim=-1).T / self.tau


def agreement_loss(question_scores: Tensor, passage_scores: Tensor) -> Tensor:
    """-log P(question and its own passage pick the same slot), mean over rows; both [B, K]."""

    p_q, p_p = question_scores.softmax(-1), passage_scores.softmax(-1)
    return -torch.log((p_q * p_p).sum(-1).clamp_min(1e-8)).mean()


def balance_loss(passage_scores: Tensor) -> Tensor:
    """KL(mean routing distribution || uniform) over the passages written in a step; [P, K]."""

    mean = passage_scores.softmax(-1).mean(0)
    return (mean * torch.log(mean.clamp_min(1e-8) * mean.numel())).sum()
