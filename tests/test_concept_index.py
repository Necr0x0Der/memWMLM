import random

import pytest
import torch
from torch.nn import functional as F

from memwmlm.memory import concept_index as ci


def _unit(*rows):
    return F.normalize(torch.tensor(rows, dtype=torch.float32), dim=-1)


def test_build_index_merges_close_mentions_and_opens_new_nodes():
    keys = _unit([1, 0, 0], [0.99, 0.1, 0], [0, 1, 0], [0.01, 0.99, 0], [0, 0, 1])
    layout = ci.build_index(keys, [0, 1, 0, 2, 3], n_passages=4, tau=0.9)
    assert layout.n_states == 3
    assert layout.members == [[0, 1], [0, 2], [3]]
    assert torch.allclose(layout.keys.norm(dim=1), torch.ones(3), atol=1e-5)
    assert layout.passage_states[0] == [0, 1]


def test_build_index_threshold_one_gives_a_node_per_distinct_mention():
    keys = _unit([1, 0], [0, 1], [1, 0])
    layout = ci.build_index(keys, [0, 1, 2], n_passages=3, tau=0.999)
    assert layout.sizes() == [2, 1]  # the repeated direction merges


def test_orphan_passages_get_singleton_nodes_with_fallback_keys():
    keys = _unit([1, 0])
    fallback = _unit([0, 1], [0, 1], [1, 1])
    layout = ci.build_index(keys, [1], n_passages=3, tau=0.5, fallback_keys=fallback)
    assert sorted(m for m in layout.members) == [[0], [1], [2]]
    assert all(layout.passage_states[p] for p in range(3))
    with pytest.raises(ValueError):
        ci.build_index(keys, [1], n_passages=3, tau=0.5)


def test_global_and_passage_layouts():
    assert ci.global_layout(4).members == [[0, 1, 2, 3]]
    p = ci.passage_layout(3)
    assert p.members == [[0], [1], [2]] and p.replication == 1.0


def test_random_matched_layout_preserves_sizes_degrees_and_has_no_repeats():
    rng = random.Random(0)
    n_passages, n_nodes = 60, 25
    members = [sorted(rng.sample(range(n_passages), rng.randint(1, 12))) for _ in range(n_nodes)]
    concept = ci.Layout("C", members, torch.randn(n_nodes, 4))
    random_layout = ci.random_matched_layout(concept, n_passages, seed=3)
    assert sorted(concept.sizes()) == sorted(random_layout.sizes())
    assert concept.sizes() == random_layout.sizes()
    deg = lambda layout: [len(layout.passage_states[p]) if p < len(layout.passage_states) else 0 for p in range(n_passages)]
    assert deg(concept) == deg(random_layout)
    assert all(len(set(m)) == len(m) for m in random_layout.members)
    assert random_layout.members != concept.members
    assert torch.equal(random_layout.keys, concept.keys)


def test_concept_routing_picks_nearest_state_keys():
    layout = ci.Layout("C", [[0], [1], [2]], _unit([1, 0], [0, 1], [-1, 0]))
    states, scores = ci.route_concept_states(layout, _unit([0.1, 1.0]), k=2)
    assert states[0] == 1 and len(states) == 2 and scores[0] > scores[1]
    assert ci.route_concept_states(layout, torch.zeros(0, 2), k=2) == ([], [])


def test_passage_scores_credit_best_matching_state_per_mention():
    layout = ci.Layout("C", [[0, 1], [1, 2]], _unit([1, 0], [0, 1]))
    scores = ci.passage_scores(layout, _unit([1, 0], [0, 1]))
    # passage 1 sits in both states and gets credit from both mentions
    assert scores.argmax().item() == 1
    assert ci.top_passages(scores, 2)[0] == 1


def test_oracle_routing_prefers_small_states_and_text_routing_follows_rank():
    layout = ci.Layout("C", [[0, 1, 2, 3], [1], [1, 2]])
    assert ci.oracle_states(layout, gold=1, k=2) == [1, 2]
    assert ci.oracle_states(layout, gold=0, k=2) == [0]
    assert ci.states_for_passages(layout, [2, 1], k=2) == [2, 0]
    assert ci.coverage(layout, [1, 2]) == (2, 3)


def test_paired_bootstrap_detects_a_shift():
    a = [1.0] * 40 + [0.0] * 10
    b = [0.0] * 40 + [0.0] * 10
    mean, lo, hi = ci.paired_bootstrap(a, b, n_boot=500)
    assert mean == pytest.approx(0.8) and 0 < lo <= mean <= hi


def test_gated_routing_picks_the_gold_state_closest_to_the_question():
    layout = ci.Layout("C", [[0, 1], [0], [2]], _unit([1, 0], [0, 1], [1, 1]))
    assert ci.gated_states(layout, gold=0, question_keys=_unit([0, 1]), k=1) == [1]
    assert ci.gated_states(layout, gold=0, question_keys=_unit([1, 0]), k=2) == [0, 1]
    assert ci.gated_states(layout, gold=2, question_keys=torch.zeros(0, 2), k=1) == [2]
