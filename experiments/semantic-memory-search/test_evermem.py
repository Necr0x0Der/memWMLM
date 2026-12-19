import copy
import pytest
from evermem_data import convert, indices


def sample():
    days = [{"topic_id": "01", "date": "2025-01-01", "dialogues": {
        "Group 1": [{"speaker": "Anna", "time": "2025-01-01 10:00:00",
                     "dialogue": "First rule.", "message_index": 1}],
        "Group 2": [{"speaker": "Ivan", "time": "2025-01-01 09:00:00",
                     "dialogue": "Earlier message.", "message_index": 1}]}}]
    qs = [{"topic_id": "01", "id": "MA_U_1", "Q": "Which rule?", "A": "B",
           "options": {"A": "wrong", "B": "correct"},
           "R": [{"date": "2025-01-01", "group": "Group 1", "message_index": "1"}]}]
    return days, qs


def test_chronology_and_references_are_independent_of_question():
    days, qs = sample()
    world = convert(days, qs)
    assert "Earlier message" in world["episodes"][0]["text"]
    assert world["queries"][0]["sources"] == [2]
    assert world["queries"][0]["prefix"] == 2
    assert "B: correct" in world["queries"][0]["question"]
    changed = copy.deepcopy(qs)
    changed[0].update(Q="Completely different?", A="A")
    assert convert(days, changed)["episodes"] == world["episodes"]
    assert all(not e["writes"] for e in world["episodes"])


def test_missing_evidence_is_not_silently_dropped():
    days, qs = sample()
    qs[0]["R"][0]["message_index"] = "2"
    with pytest.raises(ValueError, match="unresolved reference"):
        convert(days, qs)


def test_duplicate_message_rejected():
    days, qs = sample()
    with pytest.raises(ValueError, match="duplicate message"):
        convert(days + days, qs)


def test_reference_ranges():
    assert indices("1, 4-6, 8, 10-11") == {1, 4, 5, 6, 8, 10, 11}
    for bad in ["3-1", "0", "1;2", "", "x"]:
        with pytest.raises(ValueError):
            indices(bad)


def test_diagnostic_rank_matches_runtime_bm25():
    from store import Episodes
    from retrieval_check import rank
    class Tokenizer:
        def __call__(self, text, **kwargs):
            return {"input_ids": list(text.encode())}
        def decode(self, tokens, **kwargs):
            return bytes(tokens).decode()
    episodes = Episodes(10000, Tokenizer())
    for i, text in enumerate(["audit report", "report report", "unrelated", "audit report"], 1):
        episodes.append(i, text)
    search = rank([(r, episodes.text(r)) for r in episodes.rows])
    for query in ["audit", "report", "audit report", "missing"]:
        assert search(query, 4) == [r.id for r in episodes.search(query, 4)]
