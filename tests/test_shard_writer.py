import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from memwmlm.models.delta_qwen import DeltaMemoryConfig, DeltaMemoryQwen, TokenBeta
from memwmlm.models.shard_writer import StateWriter


def _setup():
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64,
    )
    qwen = Qwen3ForCausalLM(config).eval()
    memory = DeltaMemoryQwen(qwen, DeltaMemoryConfig(center_keys=True, write_chunk=4))
    memory.beta_proj = TokenBeta(3, 2, 32, 0.8)
    torch.nn.init.normal_(memory.beta_proj.weight, std=0.3)
    gen = torch.Generator().manual_seed(2)
    ids = torch.randint(1, 64, (6, 9), generator=gen)
    mask = torch.ones_like(ids)
    mask[1, 6:] = 0
    mask[4, 7:] = 0
    keys, _, written = memory.capture_passages(ids, mask)
    memory.calibrate_key_mean(keys, written)
    return memory, ids, mask


def test_streaming_write_matches_one_shot_build_state():
    memory, ids, mask = _setup()
    writer = StateWriter(memory, tokenizer=None, sink_id=0)
    state = None
    ks, vs, hs = [], [], []
    batches = [(ids[:2], mask[:2]), (ids[2:5], mask[2:5]), (ids[5:], mask[5:])]
    for b_ids, b_mask in batches:
        state = writer.write_encoded(b_ids, b_mask, state)
        k, v, w = memory.capture_passages(b_ids, b_mask)
        ks.append(k[:, :, w])
        vs.append(v[:, :, w])
        hs.append(memory.last_hidden[:, w])
    keys, values, hidden = torch.cat(ks, 2), torch.cat(vs, 2), torch.cat(hs, 1)
    reference = memory.build_state(keys, values, torch.ones(keys.shape[2], dtype=torch.bool), hidden=hidden)
    for n, index in enumerate(memory.layer_indices):
        torch.testing.assert_close(state[n], reference[index], atol=1e-4, rtol=1e-4)
    assert writer.as_dict(state)[0].shape == (2, 8, 8)


def test_writer_requires_the_learned_beta_and_centred_keys():
    memory, _, _ = _setup()
    memory.beta_proj = None
    with pytest.raises(ValueError):
        StateWriter(memory, None, 0)
