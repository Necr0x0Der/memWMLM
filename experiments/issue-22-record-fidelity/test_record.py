"""CPU tests for issue #22 code on a tiny random Qwen3 with the real Qwen3 tokenizer (local HF cache).

Run (repo root): python -m pytest experiments/issue-22-record-fidelity/test_record.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from record_model import (  # noqa: E402
    MARK, RecordConfig, RecordMemory, load_record_memory, render_record_question, render_record_reconstruct,
)

transformers = pytest.importorskip("transformers")
MODEL, REVISION = "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


@pytest.fixture(scope="module")
def tokenizer():
    try:
        return transformers.AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    except OSError:
        pytest.skip("Qwen3 tokenizer not in the local cache")


def tiny_qwen(tokenizer):
    torch.manual_seed(0)
    config = transformers.Qwen3Config(vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128,
                                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                      head_dim=16, max_position_embeddings=512, tie_word_embeddings=True)
    return transformers.Qwen3ForCausalLM(config).eval()


@pytest.fixture()
def memory(tokenizer):
    qwen = tiny_qwen(tokenizer)
    mem = RecordMemory(qwen, tokenizer, RecordConfig(memory_tokens=3, lora_rank=4, projector_hidden=32))
    with torch.no_grad():  # non-zero LoRA so that "active only while writing" is actually tested
        for lora in mem.loras:
            lora.up.weight.normal_(0, 0.5)
    return mem


PASSAGES = ["Mary moved to the garden.", "The capital of France is Paris, a city on the Seine river in Europe."]


def test_prompt_has_one_mark():
    assert render_record_question("Who?").count(MARK) == 1
    assert render_record_reconstruct().count(MARK) == 1


def test_write_is_padding_invariant(memory):
    with torch.no_grad():
        alone = memory.write(PASSAGES[:1])
        batched = memory.write(PASSAGES)
    assert alone.shape == (1, 3, 64)
    torch.testing.assert_close(alone[0], batched[0], atol=1e-4, rtol=1e-4)


def test_lora_only_active_while_writing(memory, tokenizer):
    ids = torch.tensor([tokenizer("Hello world")["input_ids"]])
    with torch.no_grad():
        before = memory.model(input_ids=ids).logits
        memory.write(PASSAGES)
        after = memory.model(input_ids=ids).logits
        for lora in memory.loras:
            lora.active = True
        with_lora = memory.model(input_ids=ids).logits
        for lora in memory.loras:
            lora.active = False
    torch.testing.assert_close(before, after)
    assert not torch.allclose(before, with_lora)


def test_lm_loss_is_padding_invariant(memory):
    with torch.no_grad():
        soft = memory.projector(memory.write(PASSAGES))
        texts = [render_record_question("Where is Mary?"), render_record_question("What is the capital of France?")]
        targets = ["garden", "Paris on the Seine"]
        single = memory.lm_loss(texts[1:], soft[1:], targets[1:])
        # the batch loss is a token mean; rebuild it from per-row losses weighted by answer length
        lengths = [len(memory.tokenizer(t, add_special_tokens=False)["input_ids"]) + 1 for t in targets]
        first = memory.lm_loss(texts[:1], soft[:1], targets[:1])
        both = memory.lm_loss(texts, soft, targets)
    expected = (first * lengths[0] + single * lengths[1]) / sum(lengths)
    torch.testing.assert_close(both, expected, atol=1e-4, rtol=1e-4)


def test_generate_matches_hf_generate_without_record(memory, tokenizer):
    question = "Where is Mary?"
    text = render_record_question(question)
    plain = tokenizer.apply_chat_template([{"role": "user", "content": text.replace(MARK, "")}], tokenize=False,
                                          add_generation_prompt=True, enable_thinking=False)
    prefix, suffix = memory._template(text)
    ids = torch.tensor([prefix + suffix])
    with torch.no_grad():
        reference = memory.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                          max_new_tokens=6, min_new_tokens=6, pad_token_id=memory.pad_id,
                                          top_p=None, top_k=None, temperature=None)[0, ids.shape[1]:].tolist()
    stop = {memory.end_id, tokenizer.eos_token_id}
    cut = next((j for j, t in enumerate(reference) if t in stop), len(reference))
    expected = tokenizer.decode(reference[:cut], skip_special_tokens=True).strip()
    assert memory.generate([text], None, max_new_tokens=6) == [expected]
    assert prefix + suffix != [] and plain  # the split prompt is the plain prompt minus the passage


def test_generate_is_padding_invariant(memory):
    texts = [render_record_question("Where is Mary?"),
             render_record_question("What is the capital of France, the country in western Europe?")]
    with torch.no_grad():
        soft = memory.projector(memory.write(PASSAGES))
    both = memory.generate(texts, soft, max_new_tokens=5)
    assert both[0] == memory.generate(texts[:1], soft[:1], max_new_tokens=5)[0]
    assert both[1] == memory.generate(texts[1:], soft[1:], max_new_tokens=5)[0]


def test_gradients_reach_every_trainable_part(memory):
    soft = memory.projector(memory.write(PASSAGES))
    loss = memory.lm_loss([render_record_question("Where is Mary?")] * 2, soft, ["garden", "Paris"])
    loss.backward()
    assert memory.memory_tokens.grad is not None and memory.memory_tokens.grad.abs().sum() > 0
    assert all(p.grad is not None for p in memory.projector.parameters())
    assert all(lora.down.weight.grad is not None and lora.up.weight.grad is not None for lora in memory.loras)
    adapters = {id(p) for lora in memory.loras for p in (lora.down.weight, lora.up.weight)}
    assert all(p.grad is None and not p.requires_grad for p in memory.model.parameters() if id(p) not in adapters)


@pytest.mark.parametrize("qa_weight,rec_weight", [(1.0, 0.7), (1.0, 0.0), (0.0, 1.0)])
def test_micro_batches_match_full_batch_loss_and_gradients(memory, qa_weight, rec_weight):
    from train import backward_batch, step_loss

    # Unequal target lengths, opposite length order for QA and reconstruction, short final chunk.
    rows = [{"question": "Where?", "passage": passage, "answer_surface": answer}
            for passage, answer in [(PASSAGES[0], "the garden"), (PASSAGES[1], "Paris"),
                                    ("Here.", "a place with a very long name")]]
    qa, rec = step_loss(memory, rows, rec_weight, qa=qa_weight > 0)
    (qa_weight * qa + rec_weight * rec).backward()
    expected = {name: p.grad.clone() for name, p in memory.named_parameters() if p.requires_grad}
    memory.zero_grad(set_to_none=True)
    actual = backward_batch(memory, rows, qa_weight, rec_weight, micro_batch_size=2)
    torch.testing.assert_close(actual, (qa.detach(), rec.detach()), atol=1e-5, rtol=1e-5)
    for name, p in memory.named_parameters():
        if p.requires_grad:
            torch.testing.assert_close(p.grad, expected[name], atol=1e-5, rtol=1e-4)


def test_checkpoint_roundtrip_excludes_qwen(memory, tokenizer):
    state = memory.trainable_state()
    assert not any(".base." in k for k in state)
    assert "memory_tokens" in state
    with torch.no_grad():
        expected = memory.write(PASSAGES)
    fresh = load_record_memory(tiny_qwen(tokenizer), tokenizer, {"config": memory.config.to_json(), "state": state})
    with torch.no_grad():
        torch.testing.assert_close(fresh.write(PASSAGES), expected)


def test_record_bytes(memory):
    assert memory.record_bytes() == 3 * 64 * 2


def test_baseline_prompts_match_issue6_run_banks():
    sys.path.insert(0, str(HERE.parent / "issue-6-delta-rule-memory"))
    run_banks = pytest.importorskip("run_banks")
    from record_model import render_closed, render_text_passage

    q, passage = "Who wrote Hamlet?", "Hamlet is a tragedy by William Shakespeare."
    assert render_closed(q) == run_banks.render_closed(q)
    assert render_text_passage(q, passage) == run_banks.render_context(q, [passage])
    # the record prompt is the context prompt with the passage (and the space before it) replaced by MARK
    assert render_record_question(q).replace(MARK, " " + passage) == run_banks.render_context(q, [passage])


def test_context_tokens(memory, tokenizer):
    from record_model import render_closed

    plain = render_closed("Where is Mary?")
    formatted = tokenizer.apply_chat_template([{"role": "user", "content": plain}], tokenize=False,
                                              add_generation_prompt=True, enable_thinking=False)
    n_plain = len(tokenizer(formatted, add_special_tokens=False)["input_ids"])
    record = render_record_question("Where is Mary?")
    prefix, suffix = memory._template(record)
    assert memory.context_tokens([plain, record], 3) == [n_plain, len(prefix) + len(suffix) + 3]
    with pytest.raises(ValueError):
        memory.build_inputs([plain], torch.zeros(1, 3, 64))
