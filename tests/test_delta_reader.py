import torch
from torch import nn

from memwmlm.models.delta_reader import DeltaReader, LayerReader, ReaderQwen


def test_untrained_reader_and_empty_memory_change_nothing():
    torch.manual_seed(0)
    layer = LayerReader(hidden_size=32, n_kv_heads=2, head_dim=8, rank=4)
    x = torch.randn(3, 5, 32)
    state = torch.randn(2, 8, 8)
    assert torch.equal(layer(x, state), torch.zeros(3, 5, 32))  # W_up starts at zero
    nn.init.normal_(layer.out_up.weight)
    assert layer(x, state).abs().sum() > 0  # trained output reads the memory
    assert torch.allclose(layer(x, torch.zeros(2, 8, 8)), torch.zeros(3, 5, 32))  # empty memory: no change
    per_row = layer(x, state.expand(3, 2, 8, 8))  # one state per batch row = shared state
    assert torch.allclose(per_row, layer(x, state), atol=1e-6)


class _Layer(nn.Module):
    def forward(self, h):
        return h * 2


class _Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_Layer(), _Layer()])

    def forward(self, h):
        for layer in self.layers:
            h = layer(h)
        return h


class _Qwen(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Inner()


def test_reader_hook_adds_only_while_reading():
    torch.manual_seed(0)
    qwen = _Qwen()
    reader = DeltaReader((0, 1), hidden_size=16, n_kv_heads=2, head_dim=4, rank=4)
    for r in reader.readers:
        nn.init.normal_(r.out_up.weight)
    attached = ReaderQwen(qwen, reader)
    h = torch.randn(1, 3, 16)
    plain = qwen.model(h)
    state = {0: torch.randn(2, 4, 4), 1: torch.randn(2, 4, 4)}
    with attached.reading(state):
        read = qwen.model(h)
    assert not torch.allclose(read, plain)
    assert torch.equal(qwen.model(h), plain)  # hook inactive after the context
    attached.close()


def test_query_reader_starts_as_gated_v1_read():
    from memwmlm.models.delta_reader import QueryLayerReader

    torch.manual_seed(0)
    n_heads, d = 4, 8
    layer = QueryLayerReader(hidden_size=32, n_heads=n_heads, head_dim=d, rank=4, gate_rank=2, gate_init=0.1)
    state = torch.randn(2, d, d)  # 2 KV heads, 2 query heads each

    def read(q):  # V1 linear read: L2 query, query heads grouped on their KV head
        q = nn.functional.normalize(q, dim=-1)
        b, h, t, k = q.shape
        return torch.einsum("bhgtk,hkv->bhgtv", q.view(b, 2, h // 2, t, k), state).reshape(b, h, t, -1)

    x, q0 = torch.randn(3, 5, 32), torch.randn(3, n_heads, 5, d)
    out, q1 = layer(x, q0, read)
    assert torch.equal(q1, q0)
    assert torch.allclose(out, 0.1 * read(q0).transpose(1, 2), atol=1e-6)
    out_empty, _ = layer(x, q0, lambda q: read(q) * 0)
    assert torch.equal(out_empty, torch.zeros_like(out_empty))  # empty memory: no change
    for m in (layer.u1, layer.u2, layer.wg, layer.uo):
        nn.init.normal_(m.weight, std=0.1)
    out2, q1b = layer(x, q0, read)
    assert not torch.allclose(q1b, q0) and not torch.allclose(out2, out)


def test_slot_router_losses():
    from memwmlm.models.delta_reader import SlotRouter, agreement_loss, balance_loss

    torch.manual_seed(0)
    router = SlotRouter(hidden_size=32, slots=4, dim=8)
    scores = router(torch.randn(6, 32), "passage")
    assert scores.shape == (6, 4) and scores.abs().max() <= 1 / router.tau + 1e-4
    sharp = torch.eye(4) * 50
    assert agreement_loss(sharp, sharp) < 1e-3  # same slot, confident -> ~0
    assert agreement_loss(sharp, sharp.roll(1, 0)) > 10  # different slots -> large
    assert balance_loss(sharp) < 1e-6  # one passage per slot = uniform usage
    assert balance_loss(sharp[[0, 0, 0, 0]]) > 1.0  # all in one slot (KL = log 4)
