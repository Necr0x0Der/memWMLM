"""Extraction pipeline correctness checks; no optimizer or model-quality run."""
import copy
import json

import pytest

from extraction_schema import (messages, validate, parse_prediction, score, aggregate_scores,
                               create_memory, store_prediction)
from prepare_extraction import convert_document, prepare, load_split
from extract import training_sequence, response_loss, install_adapters, adapter_state, restore_adapters

RELATIONS = {"P1": "works for"}
TYPES = ["ORG", "PER"]


def source(title="example"):
    return {"title": title, "sents": [["Anna", "works", "at", "Acme", "."],
                                      ["She", "likes", "Anna", "."]],
            "vertexSet": [[{"name": "Anna", "type": "PER", "sent_id": 0, "pos": [0, 1]},
                           {"name": "She", "type": "PER", "sent_id": 1, "pos": [0, 1]}],
                          [{"name": "Acme", "type": "ORG", "sent_id": 0, "pos": [3, 4]}],
                          [{"name": "Anna", "type": "PER", "sent_id": 1, "pos": [2, 3]}]],
            "labels": [{"h": 0, "t": 1, "r": "P1", "evidence": [0]}]}


def document():
    return convert_document(source(), RELATIONS, TYPES)


def test_source_offsets_keep_same_named_people_distinct():
    doc = document()
    assert len(doc["target"]["entities"]) == 3
    assert doc["target"]["entities"][0]["mentions"] == [
        {"sentence": 0, "start": 0, "end": 1}, {"sentence": 1, "start": 0, "end": 1}]
    validate(doc["target"], doc["text"], RELATIONS, TYPES, doc["sentences"])


def test_targets_titles_questions_and_labels_cannot_change_prompt():
    a = document()
    b = copy.deepcopy(a)
    b.update(target={"secret": "NEVER_INCLUDE"}, title="NEVER_INCLUDE", questions=["NEVER_INCLUDE"],
             gold_entities=["NEVER_INCLUDE"], annotation_normalizations=["NEVER_INCLUDE"])
    assert messages(a, RELATIONS, TYPES) == messages(b, RELATIONS, TYPES)
    assert "NEVER_INCLUDE" not in json.dumps(messages(b, RELATIONS, TYPES))


@pytest.mark.parametrize("defect", ["type_tie", "type_majority", "duplicate"])
def test_converter_rejects_ambiguous_annotations(defect):
    raw = source()
    if defect == "duplicate":
        raw["vertexSet"].append(copy.deepcopy(raw["vertexSet"][1]))
    else:
        raw["vertexSet"][0][1]["type"] = "ORG"
        if defect == "type_majority":
            raw["vertexSet"][0].append(copy.deepcopy(raw["vertexSet"][0][0]))
    original = copy.deepcopy(raw)
    with pytest.raises(ValueError, match="ambiguous annotations"):
        convert_document(raw, RELATIONS, TYPES)
    assert raw == original


def test_quarantine_preserves_source_and_reserves_heldout_overlap(tmp_path):
    rawdir = tmp_path / "raw"
    rawdir.mkdir()
    heldout = source("heldout")
    heldout["vertexSet"][0][1]["type"] = "ORG"
    training_copy = source("heldout")
    training_copy["sents"][0][0] = "Jane"  # Title-only overlap with excluded validation.
    duplicate = source("duplicate")
    duplicate["sents"][0][0] = "Kate"
    duplicate["vertexSet"].append(copy.deepcopy(duplicate["vertexSet"][1]))
    clean = source("clean")
    clean["sents"][0][0] = "Mary"
    for name, docs in [("train_revised.json", [training_copy, duplicate, clean]),
                       ("dev_revised.json", [heldout]), ("test_revised.json", [])]:
        (rawdir / name).write_text(json.dumps(docs))
    (rawdir / "rel_info.json").write_text(json.dumps(RELATIONS))
    out = tmp_path / "prepared"
    manifest = prepare(rawdir, out)
    assert manifest["quarantine"]["documents"] == {"train": 1, "validation": 1, "test": 0}
    excluded = [json.loads(line) for line in (out / "quarantine.jsonl").read_text().splitlines()]
    assert excluded[0]["source"] == heldout
    assert excluded[1]["source"] == duplicate
    assert excluded[0]["issues"][0]["reason"] == "conflicting_entity_types"
    assert excluded[1]["issues"][0]["reason"] == "duplicate_typed_span_cluster"
    assert manifest["dropped_documents"][0]["title"] == "heldout"
    rows, _ = load_split(out, "train")
    assert [row["title"] for row in rows] == ["clean"]
    assert load_split(out, "validation")[0] == []
    (out / "quarantine.jsonl").write_text("")
    with pytest.raises(ValueError, match="quarantine differs"):
        load_split(out, "train")


def test_legacy_normalized_data_is_rejected(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"schema": "redocred-extraction-v1"}))
    with pytest.raises(ValueError, match="regenerate"):
        load_split(tmp_path, "train")


def test_invalid_predictions_are_not_repaired_with_gold():
    doc = document()
    bad = copy.deepcopy(doc["target"])
    bad["facts"][0]["object"] = "e99"
    with pytest.raises(ValueError, match="endpoint"):
        parse_prediction(json.dumps(bad), doc["text"], RELATIONS, TYPES, doc["sentences"])
    bad = copy.deepcopy(doc["target"])
    bad["entities"][0]["mentions"][0]["end"] = 999
    with pytest.raises(ValueError, match="outside"):
        validate(bad, doc["text"], RELATIONS, TYPES, doc["sentences"])
    with pytest.raises(ValueError):
        parse_prediction("Here is the answer: {}", doc["text"], RELATIONS, TYPES)


def test_scoring_is_id_invariant_and_penalizes_false_relations():
    gold = document()["target"]
    pred = copy.deepcopy(gold)
    mapping = {e["id"]: f"e{9-i}" for i, e in enumerate(pred["entities"])}
    for e in pred["entities"]:
        e["id"] = mapping[e["id"]]
    for f in pred["facts"]:
        f["subject"], f["object"] = mapping[f["subject"]], mapping[f["object"]]
    result = score(pred, gold)
    assert all(c["tp"] == c["predicted"] == c["gold"] for c in result.values())
    pred["facts"].append({"subject": "e7", "relation": "P1", "object": "e8"})
    result = score(pred, gold)["relations_linked"]
    assert result == {"tp": 1, "predicted": 2, "gold": 1}
    invalid = aggregate_scores([{"error": "invalid_json", "scores": score(None, gold)}])
    assert invalid["invalid_rate"] == 1
    assert invalid["metrics"]["relations_linked"]["recall"] == 0


def test_storage_has_only_predictions_and_never_merges_documents(tmp_path):
    doc = document()
    db = create_memory(tmp_path / "memory.sqlite")
    predicted = {"entities": doc["target"]["entities"], "facts": []}
    store_prediction(db, doc, predicted, RELATIONS, TYPES)
    another = {**doc, "id": doc["id"] + "-other"}
    store_prediction(db, another, predicted, RELATIONS, TYPES)
    assert db.execute("SELECT COUNT(*) FROM facts").fetchone()[0] == 0
    assert db.execute("SELECT COUNT(*) FROM entities").fetchone()[0] == 6
    failed = {**doc, "id": doc["id"] + "-failed"}
    store_prediction(db, failed, None, RELATIONS, TYPES, "invalid_json")
    assert db.execute("SELECT COUNT(*) FROM episodes").fetchone()[0] == 3
    assert db.execute("PRAGMA foreign_key_check").fetchall() == []
    db.close()


def test_stored_fact_points_to_its_original_episode(tmp_path):
    doc = document()
    db = create_memory(tmp_path / "memory.sqlite")
    store_prediction(db, doc, doc["target"], RELATIONS, TYPES)
    rows = db.execute("SELECT episodes.text FROM facts JOIN episodes ON facts.episode_id=episodes.id").fetchall()
    assert rows == [(doc["text"],)]
    db.close()


def test_prepare_removes_training_overlap_and_checks_hashes(tmp_path):
    rawdir = tmp_path / "raw"
    rawdir.mkdir()
    val = source("heldout")
    train = source("train-only")
    train["sents"][0][0] = "Jane"
    test = source("test-only")
    test["sents"][0][0] = "Kate"
    for name, rows in [("train_revised.json", [train, val]), ("dev_revised.json", [val]), ("test_revised.json", [test])]:
        (rawdir / name).write_text(json.dumps(rows))
    (rawdir / "rel_info.json").write_text(json.dumps(RELATIONS))
    out = tmp_path / "prepared"
    manifest = prepare(rawdir, out)
    assert manifest["files"]["train"]["documents"] == 1
    assert manifest["dropped_documents"][0]["title"] == "heldout"
    load_split(out, "train")
    with (out / "train.jsonl").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="manifest"):
        load_split(out, "train")


def test_response_only_labels():
    class Tokenizer:
        eos_token_id = 2
        def apply_chat_template(self, msgs, **kwargs):
            assert "target" not in msgs[-1]["content"]
            return [10, 11, 12]
        def __call__(self, value, **kwargs):
            return {"input_ids": [20, 21]}
    example = training_sequence(Tokenizer(), document(), {"relations": RELATIONS, "entity_types": TYPES})
    assert example["input_ids"] == [10, 11, 12, 20, 21, 2]
    assert example["labels"] == [-100, -100, -100, 20, 21, 2]


def test_chunked_response_loss_and_adapter_gradient():
    import torch
    from torch.nn import functional as F
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(7)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8)).eval()
    adapters = install_adapters(model, 2, 4)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    example = {"input_ids": [3, 4, 5, 6, 7, 2], "response_start": 3}
    inputs = torch.tensor([example["input_ids"]])
    expected = F.cross_entropy(model(inputs).logits[0, 2:-1].float(), inputs[0, 3:])
    actual = response_loss(model, example, "cpu", head_chunk=2)
    assert torch.allclose(actual, expected, atol=1e-6)
    actual.backward()  # Gradient-path check only; no optimizer/training step.
    assert any(a.up.weight.grad is not None and a.up.weight.grad.abs().sum() > 0 for a in adapters)
    assert model.get_input_embeddings().weight.grad is None
    saved = adapter_state(adapters)
    with torch.no_grad():
        adapters[0].up.weight.add_(1)
    restore_adapters(adapters, saved)
    assert torch.equal(adapters[0].up.weight, saved["0.up.weight"])


def test_evaluation_writes_predictions_before_scoring(tmp_path, monkeypatch):
    import sqlite3
    from types import SimpleNamespace
    import torch
    import extract
    doc = document()
    prediction = {"entities": doc["target"]["entities"], "facts": []}
    class Tokenizer:
        eos_token_id = 2
        def apply_chat_template(self, msgs, **kwargs):
            assert msgs == messages(doc, RELATIONS, TYPES)
            return [10, 11]
        def decode(self, ids, **kwargs):
            return bytes(i for i in ids if i != 2).decode()
    class Model(torch.nn.Module):
        config = SimpleNamespace(max_position_embeddings=8192)
        def generate(self, input_ids, **kwargs):
            return torch.tensor([input_ids[0].tolist() + list(json.dumps(prediction).encode()) + [2]])
    monkeypatch.setattr(extract, "load_split", lambda *a: ([doc], {"relations": RELATIONS, "entity_types": TYPES}))
    monkeypatch.setattr(extract, "load_model", lambda *a: Model())
    monkeypatch.setattr(extract, "load_tokenizer", lambda: Tokenizer())
    out = tmp_path / "eval"
    args = SimpleNamespace(data=tmp_path, output=out, split="validation", limit=0,
                           device="cpu", checkpoint=None, max_length=8192, max_new_tokens=4096)
    extract.evaluate(args)
    result = json.loads((out / "summary.json").read_text())
    assert result["invalid_documents"] == 0
    assert result["metrics"]["relations_linked"]["gold"] == 1
    assert result["metrics"]["relations_linked"]["predicted"] == 0
    with sqlite3.connect(out / "memory.sqlite") as db:
        assert db.execute("SELECT COUNT(*) FROM facts").fetchone()[0] == 0
        assert db.execute("SELECT text FROM episodes").fetchone()[0] == doc["text"]
