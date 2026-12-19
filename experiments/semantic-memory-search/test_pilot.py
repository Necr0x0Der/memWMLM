"""CPU correctness tests. No scores here imply model/memory quality."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from data import gold_at, make_world, prepare, read_worlds
from store import Episodes, Fact, Facts, validate_ops, validate_route
from run import evidence_covered, normalize, summarize


class Characters:
    def __call__(self, text, **kwargs):
        return {"input_ids": list(text.encode())}

    def decode(self, tokens, **kwargs):
        return bytes(tokens).decode()


def test_counterfactuals_change_one_event_and_preserve_unaffected_answer():
    a, b = [make_world("test", 0, twin, 42, 3) for twin in (0, 1)]
    assert sum(x["text"] != y["text"] for x, y in zip(a["episodes"], b["episodes"])) == 1
    for x, y in zip(a["queries"], b["queries"]):
        if x["kind"] == "untouched":
            assert x["answer"] == y["answer"]
        if x["kind"] == "same" and x["prefix"] >= 6:
            assert (x["answer"], y["answer"]) == ("Yes", "No")


def test_future_events_do_not_change_prefix_state():
    world = make_world("test", 1, 0, 42)
    before = gold_at(world, 3)
    changed = copy.deepcopy(world)
    changed["episodes"][5]["writes"] = []
    assert gold_at(changed, 3) == before
    # A plan cannot change employer; reference copy can.
    assert gold_at(world, 4) == before
    state = gold_at(world, 6)
    assert state[("Anna-test1", "employer")]["value"] == state[("Ivan-test1", "employer")]["value"]
    assert state[("Anna-test1", "employer")]["sources"] == [1, 6]


def test_split_entities_disjoint_and_manifest_reproducible(tmp_path):
    for name in ("a", "b"):
        prepare(tmp_path / name, train=2, validation=1, test=1)
    assert (tmp_path / "a/manifest.json").read_bytes() == (tmp_path / "b/manifest.json").read_bytes()
    sets = []
    for split in ("train", "validation", "test"):
        worlds = read_worlds(tmp_path / "a" / f"{split}.jsonl")
        sets.append({o["entity"] for w in worlds for e in w["episodes"] for o in e["writes"]})
        assert all(w["family"].startswith(split) for w in worlds)
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    with pytest.raises(FileExistsError):
        prepare(tmp_path / "a")


def test_fifo_text_is_exact_and_oversize_episode_is_evicted():
    episodes = Episodes(180, Characters())
    episodes.append(1, "Anna works at Alfa.")
    episodes.append(2, "Ivan works at Beta.")
    assert episodes.size <= 180
    assert episodes.text(episodes.rows[-1]) == "Ivan works at Beta."
    assert episodes.rows[0].id == 2
    episodes.append(3, "x" * 100)
    assert episodes.rows == []


def test_bm25_rebuild_cannot_find_evicted_text():
    episodes = Episodes(400, Characters())
    episodes.append(1, "Anna works at Alfa.")
    episodes.append(2, "Ivan works at Beta.")
    assert episodes.search("Where does Anna work?", 1)[0].id == 1
    episodes.budget = 110
    episodes.append(3, "Boris likes tea.")
    assert not episodes.search("Anna", 1)


def test_vector_copy_and_update_preserve_other_fact():
    facts = Facts(10000)
    encode = lambda o: o["span"].encode()
    def op(name, span):
        return {"entity": name, "relation": "employer", "op": "set", "span": span}
    facts.update(op("Ivan", "Alfa"), 1, encode)
    facts.update(op("Anna", "Beta"), 2, encode)
    facts.update({"entity": "Anna", "relation": "employer", "op": "copy", "from": ["Ivan", "employer"]}, 3, encode)
    facts.update(op("Ivan", "Gamma"), 4, encode)
    assert facts.rows[("Anna", "employer")].payload == b"Alfa"
    assert facts.rows[("Anna", "employer")].sources == [1, 3]
    assert facts.rows[("Ivan", "employer")].payload == b"Gamma"
    facts.update({**op("Anna", "Alfa"), "op": "confirm"}, 5, encode)
    assert facts.rows[("Anna", "employer")].confirmations == 2
    assert facts.rows[("Anna", "employer")].step == 3


def test_confirmation_reconstructs_evicted_value_and_all_metadata_costs_bytes():
    facts = Facts(1000)
    op = {"entity": "Anna", "relation": "employer", "op": "confirm", "span": "Alfa", "aliases": ["Annie"]}
    assert facts.update(op, 1, lambda o: b"1234")
    row = facts.rows[("Anna", "employer")]
    assert row.size() > len(row.payload)
    assert "Alfa" not in json.dumps(row.metadata())
    size = facts.size
    row.aliases += ["a long alias"]
    assert facts.size > size
    facts.budget = 1
    facts.enforce()
    assert not facts.entities() and not facts.rows


def test_parser_rejects_nonliteral_values_and_invalid_copy():
    good = {"writes": [{"entity": "Anna", "relation": "employer", "op": "set", "span": "Alfa"}]}
    assert validate_ops(good, "Anna joined Alfa.")[0]["span"] == "Alfa"
    with pytest.raises(ValueError):
        validate_ops(good, "Anna joined Beta.")
    with pytest.raises(ValueError):
        validate_ops({"writes": [{"entity": "Anna", "relation": "employer", "op": "copy", "from": "Ivan"}]}, "text")
    with pytest.raises(ValueError):
        validate_route({"addresses": [["Anna", ""]]})
    assert validate_route({"addresses": [["Ivan", "employer"], ["Anna", "employer"]]}) == [
        ("Ivan", "employer"), ("Anna", "employer")]


def test_runtime_relations_and_address_count_are_not_fixed_by_training_domain():
    addresses = [[f"Person-{i}", "instrument"] for i in range(12)]
    assert validate_route({"addresses": addresses}) == [tuple(x) for x in addresses]
    ops = validate_ops({"writes": [{"entity": "Anna", "relation": "instrument", "op": "set", "span": "violin"}]},
                       "Anna plays the violin.")
    facts = Facts(1000)
    assert facts.update(ops[0], 1, lambda op: b"value-vector")
    assert ("Anna", "instrument") in facts.rows


@pytest.fixture(scope="module")
def backend():
    import torch
    from neural import Backend, load_model, record
    torch.set_num_threads(1)
    model, tokenizer = load_model("cpu", tiny=True)
    return Backend(model, tokenizer, record.RecordConfig(memory_tokens=1, lora_rank=2, projector_hidden=32))


def test_neural_gradient_reaches_writer_and_projector_not_backbone(backend):
    import torch
    from run import example_loss
    world = make_world("train", 0, 0, 42, 0)
    q = next(q for q in world["queries"] if q["kind"] == "same")
    backend.memory.zero_grad(set_to_none=True)
    loss = example_loss(backend, (gold_at(world, q["prefix"]), q))
    assert torch.isfinite(loss)
    loss.backward()
    assert backend.memory.memory_tokens.grad.abs().sum() > 0
    assert backend.memory.projector.fc2.weight.grad.abs().sum() > 0
    assert all(p.grad is None for name, p in backend.memory.model.named_parameters()
               if not p.requires_grad)
    assert all(not l.active for l in backend.memory.loras)


def test_missing_record_has_no_trainable_gradient(backend):
    from run import example_loss
    world = make_world("train", 0, 0, 42, 0)
    q = next(q for q in world["queries"] if q["kind"] == "unknown")
    loss = example_loss(backend, (gold_at(world, q["prefix"]), q))
    assert not loss.requires_grad


def test_vector_roundtrip_multirow_labels_and_read_budget(backend):
    op = {"entity": "Anna", "relation": "employer", "observation": "Anna works at Alfa.", "span": "Alfa"}
    value = backend.encode(op)
    assert len(value) == 2 * backend.shape[0] * backend.shape[1]
    facts = [Fact("Anna", "employer", value, 1, [1]), Fact("Ivan", "employer", value, 2, [2])]
    prompt, soft, read = backend.build("Same employer?", facts, [(3, "Extra text.")], 256)
    assert len(read["keys"]) == 2 and soft is not None
    assert "Alfa" not in prompt  # semantic answers aren't smuggled in prompt/metadata
    assert read["read_tokens"] <= 256
    prompt, soft, read = backend.build("Same employer?", facts, [(3, "Extra text.")], 0)
    assert soft is None and read == {"read_tokens": 0, "sources": [], "keys": []}


def test_automatic_pipeline_does_not_receive_gold(backend):
    from run import streaming_world
    import io
    world = make_world("test", 0, 0, 42, 0)
    world["episodes"] = world["episodes"][:1]
    world["queries"] = [{"id": "q", "prefix": 1, "question": "Who employs Ivan-test0?", "answer": "SECRET-GOLD",
                          "kind": "changed", "group": None, "sources": [1],
                          "addresses": [["Ivan-test0", "employer"]]}]
    original_json, original_generate = backend.json_call, backend.generate
    seen = []
    def call(instruction, content, stage):
        seen.append((stage, content))
        assert "SECRET-GOLD" not in json.dumps(content)
        if stage == "extract":
            return {"writes": []}, "{}", None
        return {"addresses": [["Ivan-test0", "employer"]]}, "{}", None
    backend.json_call = call
    backend.generate = lambda *a, **k: "Unknown"
    args = SimpleNamespace(budget_bytes=4096, semantic_fraction=.5, parser_context_tokens=128,
                           top_k=2, read_tokens=128, max_new_tokens=2)
    try:
        rows = list(streaming_world(backend, world, "combined", args, io.StringIO()))
    finally:
        backend.json_call, backend.generate = original_json, original_generate
    assert rows[0]["rows"] == 0  # empty predicted extraction does not fall back to gold writes
    assert seen[0][0] == "extract" and "question" not in seen[0][1]
    assert rows[0]["correct"] is False


def test_automatic_search_reads_both_people_and_copy_updates_only_target(backend):
    from run import streaming_world
    import io
    texts = ["Ivan works at Alfa.", "Anna works at Beta.", "Anna joined Ivan's employer."]
    operations = [
        {"entity": "Ivan", "relation": "employer", "op": "set", "span": "Alfa"},
        {"entity": "Anna", "relation": "employer", "op": "set", "span": "Beta"},
        {"entity": "Anna", "relation": "employer", "op": "copy", "from": ["Ivan", "employer"]},
    ]
    # Deliberately empty gold writes: runtime must use the automatic predictions.
    world = {"id": "fixture", "family": "fixture", "episodes": [
        {"id": i + 1, "text": text, "writes": []} for i, text in enumerate(texts)], "queries": [
        {"id": str(step), "prefix": step, "question": "Do Ivan and Anna work at the same company?",
         "addresses": [["Ivan", "employer"], ["Anna", "employer"]], "answer": answer,
         "sources": sources, "group": None, "kind": "same"}
        for step, answer, sources in ((2, "No", [1, 2]), (3, "Yes", [1, 3]))]}
    original_json, original_generate, original_build = backend.json_call, backend.generate, backend.build
    payloads = []
    def call(instruction, content, stage):
        if stage == "extract":
            return {"writes": [operations[texts.index(content["current_observation"])]]}, "fixture", None
        return {"addresses": [["Ivan", "employer"], ["Anna", "employer"]]}, "fixture", None
    def build(question, facts, episodes, budget):
        payloads.append([f.payload for f in facts])
        return original_build(question, facts, episodes, budget)
    backend.json_call, backend.generate, backend.build = call, lambda *a, **k: "Unknown", build
    args = SimpleNamespace(budget_bytes=4096, semantic_fraction=.5, parser_context_tokens=128,
                           top_k=2, read_tokens=128, max_new_tokens=2)
    try:
        rows = list(streaming_world(backend, world, "semantic", args, io.StringIO()))
    finally:
        backend.json_call, backend.generate, backend.build = original_json, original_generate, original_build
    assert all(r["rows"] == 2 and len(r["read"]["keys"]) == 2 for r in rows)
    assert payloads[0][0] != payloads[0][1]
    assert payloads[1][0] == payloads[0][0] == payloads[1][1]
    assert rows[-1]["read"]["sources"] == [1, 3]


def test_answer_normalization_does_not_extract_from_prose():
    assert normalize(" Yes. ") == "yes"
    assert normalize("Yes, they do") != "yes"


def test_repeated_confirmation_is_valid_alternative_evidence():
    q = {"sources": [1, 2], "support_sets": [[[1], [7]], [[2, 3]]]}
    assert evidence_covered(q, [7, 2, 3]) is True
    assert evidence_covered(q, [7, 2]) is False
    assert evidence_covered({"sources": [], "support_sets": []}, []) is None


def test_family_bootstrap_pairs_twins_and_rejects_missing_condition():
    from compare import compare
    rows = []
    for twin in (0, 1):
        for variant in ("combined", "rag"):
            for kind in ("changed", "untouched"):
                rows.append({"family": "test-0", "variant": variant, "correct": variant == "combined",
                             "question": {"group": f"test-0-{twin}-updated", "id": f"{twin}-{kind}"}})
    result = compare(rows, "combined", draws=10)
    assert result["joint_difference"] == 1 and result["ci95"] == [1, 1]
    with pytest.raises(ValueError):
        compare([r for r in rows if r["variant"] == "combined"], "combined", draws=10)
