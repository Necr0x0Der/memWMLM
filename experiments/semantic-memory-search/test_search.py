"""Domain-independent traversal, budget/failure handling, and data leakage tests."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from store import Facts, Fact, Episodes
from search import iterative_search
from graph_data import DOMAINS, make_graph_world
from run import correct_answer


class Tokenizer:
    def __call__(self, text, **kwargs):
        return {"input_ids": list(text.encode())}

    def decode(self, tokens, **kwargs):
        return bytes(tokens).decode()


class Backend:
    """Test double for the learned controller, not an experiment implementation."""
    tokenizer = Tokenizer()

    def __init__(self, controller):
        self.controller = controller
        self.inputs = []

    def json_call(self, instruction, content, stage):
        self.inputs.append(content)
        return self.controller(content), "fixture", None

    def build(self, question, facts, episodes, budget):
        keys, sources, count = [], set(), 0
        for row in facts:
            if count + 3 <= budget:
                keys.append(row.key)
                sources.update(row.sources)
                count += 3
        for episode_id, _ in episodes:
            if count + 3 <= budget:
                sources.add(episode_id)
                count += 3
        return "", None, {"keys": keys, "sources": sorted(sources), "read_tokens": count}

    def decode_rows(self, rows, budget):
        read = self.build("", rows, [], budget)[2]
        return [{"entity": row.entity, "relation": row.relation, "value": row.payload}
                for row in rows if row.key in read["keys"]], read, "fixture", None


def store(rows):
    facts = Facts(100000)
    for i, (e, r, value) in enumerate(rows, 1):
        facts.put(Fact(e, r, value, i, [i]))
    return facts


def test_group_of_twelve_requires_discovery_not_a_hardcoded_people_list():
    names = [f"person{i}" for i in range(12)]
    facts = store([("orchestra", "lineup", ",".join(names))] + [(n, "instrument", "violin") for n in names])
    def controller(content):
        observations = content["observations"]
        if not observations:
            assert "violin" not in json.dumps(content)
            return {"action": "read", "addresses": [["orchestra", "lineup"]]}
        if len(observations) == 1:
            members = observations[0]["value"].split(",")
            return {"action": "read", "addresses": [[n, "instrument"] for n in members]}
        return {"action": "answer"}
    backend = Backend(controller)
    result = iterative_search(backend, "Which instruments are played by this orchestra?", facts,
                              Episodes(0, backend.tokenizer), 100, max_steps=5, batch_size=3)
    assert result["status"] == "answer"
    assert len(result["facts"]) == 13
    assert len(backend.inputs) == 3
    assert result["spent_tokens"] == 39  # reserve another 39 for the final answer
    assert result["remaining_tokens"] >= 39
    assert not result["truncated"]


def test_same_search_engine_follows_non_group_links():
    facts = store([("telescope", "custodian", "Mira"), ("Mira", "office", "Room7")])
    def controller(c):
        if not c["observations"]:
            return {"action": "read", "addresses": [["telescope", "custodian"]]}
        if len(c["observations"]) == 1:
            return {"action": "read", "addresses": [[c["observations"][0]["value"], "office"]]}
        return {"action": "answer"}
    backend = Backend(controller)
    result = iterative_search(backend, "Where is the telescope custodian's office?", facts,
                              Episodes(0, backend.tokenizer), 100)
    assert result["read_keys"] == [("Mira", "office"), ("telescope", "custodian")]


def test_budget_does_not_silently_report_all_people_read():
    facts = store([(str(i), "x", "y") for i in range(12)])
    backend = Backend(lambda c: {"action": "read", "addresses": [[str(i), "x"] for i in range(12)]})
    result = iterative_search(backend, "All?", facts, Episodes(0, backend.tokenizer), 18)
    assert len(result["facts"]) == 3
    assert result["truncated"]
    assert result["spent_tokens"] == 9 and result["remaining_tokens"] == 9
    assert result["status"] == "no_progress"


def test_missing_address_and_cycle_stop_without_gold_fallback():
    facts = store([])
    backend = Backend(lambda c: {"action": "read", "addresses": [["missing", "new_relation"]]})
    result = iterative_search(backend, "Who?", facts, Episodes(0, backend.tokenizer), 100, max_steps=6)
    assert len(backend.inputs) == 2
    assert result["facts"] == [] and result["status"] == "no_progress"
    assert backend.inputs[1]["observations"][0]["status"] == "not_stored"


def test_text_baseline_gets_iterative_queries_too():
    backend = Backend(lambda c: {"action": "search", "query": "Mira"} if not c["observations"] else
                      {"action": "search", "query": "Room7"} if len(c["observations"]) == 1 else
                      {"action": "answer"})
    episodes = Episodes(10000, backend.tokenizer)
    episodes.append(1, "Mira works in Room7.")
    episodes.append(2, "Room7 is in the north building.")
    result = iterative_search(backend, "Which building?", Facts(0), episodes, 100, top_k=2, mode="text")
    assert result["status"] == "answer" and {x[0] for x in result["episodes"]} == {1, 2}
    assert all("address_catalog" not in c for c in backend.inputs)


def test_list_answers_ignore_order_but_not_omissions_or_duplicates():
    q = {"answer_format": "list", "answer": '["Ivan", "Anna", "Boris"]'}
    assert correct_answer('["Boris","Ivan","Anna"]', q)
    assert not correct_answer('["Ivan","Anna"]', q)
    assert not correct_answer('["Ivan","Anna","Boris","Boris"]', q)
    assert not correct_answer("Ivan, Anna, Boris", q)


def test_graph_test_domains_and_large_groups_are_not_training_schema():
    train = make_graph_world("train", 0, 0)
    test = make_graph_world("test", 1, 0)
    assert max(q["group_size"] for q in test["queries"]) == 12
    assert set(DOMAINS["train"][1:]).isdisjoint(DOMAINS["test"][1:])
    assert any(q["kind"] == "link_following" and len(q["addresses"]) > 1 for q in test["queries"])
    assert any(q["kind"] == "incomplete_group" and q["answer"] == "Unknown" for q in test["queries"])
    assert any(len(q["addresses"]) > 4 for q in test["queries"])
    assert train["family"] != test["family"]


def test_squad_keeps_full_paragraphs_all_questions_and_article_splits(tmp_path):
    from squad_data import prepare_squad
    articles = [{"title": f"Article{i}", "paragraphs": [{"context": f"Alice{i} plays violin. Bob{i} plays flute.",
                 "qas": [{"id": f"{i}-a", "question": "First name?", "answers": [{"text": f"Alice{i}", "answer_start": 0}]},
                         {"id": f"{i}-b", "question": "First instrument?", "answers": [{"text": "violin", "answer_start": 13}]}]}]}
                for i in range(5)]
    source = tmp_path / "train-v1.1.json"
    source.write_text(json.dumps({"data": articles}))
    manifest = prepare_squad(source, tmp_path / "prepared", bank_size=2)
    titles = [set(manifest["article_splits"][s]) for s in ("train", "validation", "test")]
    assert not (titles[0] & titles[1] or titles[1] & titles[2] or titles[0] & titles[2])
    rows = [json.loads(line) for p in (tmp_path / "prepared").glob("*.jsonl") for line in p.read_text().splitlines()]
    assert sum(len(w["queries"]) for w in rows) == 10
    assert all("Bob" in e["text"] for w in rows for e in w["episodes"])
    assert all(not w["has_annotations"] for w in rows)
    assert all(q["prefix"] == len(w["episodes"]) for w in rows for q in w["queries"])
    with pytest.raises(ValueError, match="official TRAIN"):
        prepare_squad(tmp_path / "dev-v1.1.json", tmp_path / "bad")
