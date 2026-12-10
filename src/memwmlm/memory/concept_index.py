"""Concept index over a passage corpus (issue #19).

Pure index logic, independent of any language model:

* ``build_index`` clusters mention keys online into concept nodes with a
  similarity threshold (ART / GRACE-style "vigilance": a mention joins the
  nearest node if the cosine is at least ``tau``, otherwise it opens a new
  node). The node key is the normalised running mean of its mentions.
* ``Layout`` is a set of *states*; each state holds a list of passage ids.
  Four layouts are built from the same corpus: one global state (G), concept
  nodes (C), a degree-preserving random partition of C (R) and one state per
  passage (P).
* Routing functions pick which states are read for a question.

Passage ids are positions ``0..n_passages-1`` in the corpus list.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass
class Layout:
    """States of one storage layout: ``members[s]`` = passage ids written into state ``s`` (in write order)."""

    name: str
    members: list[list[int]]
    keys: Tensor | None = None  # [n_states, d] unit routing keys (concept layouts only)
    passage_states: list[list[int]] = field(default_factory=list)  # passage id -> states containing it
    _edges: tuple[Tensor, Tensor] | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.passage_states:
            n = 1 + max((p for m in self.members for p in m), default=-1)
            self.passage_states = [[] for _ in range(n)]
            for s, passages in enumerate(self.members):
                for p in passages:
                    self.passage_states[p].append(s)

    @property
    def n_states(self) -> int:
        return len(self.members)

    @property
    def replication(self) -> float:
        counts = [len(s) for s in self.passage_states]
        return sum(counts) / max(len(counts), 1)

    def sizes(self) -> list[int]:
        return [len(m) for m in self.members]


def global_layout(n_passages: int) -> Layout:
    return Layout("G", [list(range(n_passages))])


def passage_layout(n_passages: int) -> Layout:
    return Layout("P", [[p] for p in range(n_passages)])


def build_index(
    mention_keys: Tensor, mention_passage: list[int], n_passages: int, tau: float,
    fallback_keys: Tensor | None = None,
) -> Layout:
    """Online concept clustering of mention keys (rows must be unit vectors, in corpus order).

    Passages without any mention get a singleton node keyed by ``fallback_keys[p]`` so that
    every passage is stored in at least one state.
    """

    if mention_keys.shape[0] != len(mention_passage):
        raise ValueError("one passage id per mention key required")
    d = mention_keys.shape[1] if mention_keys.numel() else (fallback_keys.shape[1] if fallback_keys is not None else 0)
    device = mention_keys.device
    capacity = max(mention_keys.shape[0] + n_passages, 1)
    sums = torch.zeros(capacity, d, device=device)
    keys = torch.zeros(capacity, d, device=device)
    members: list[list[int]] = []
    seen: list[set[int]] = []
    n = 0
    for i, passage in enumerate(mention_passage):
        x = mention_keys[i].float()
        j = -1
        if n:
            sims = keys[:n] @ x
            best = int(sims.argmax())
            if float(sims[best]) >= tau:
                j = best
        if j < 0:
            j, n = n, n + 1
            members.append([])
            seen.append(set())
        sums[j] += x
        keys[j] = F.normalize(sums[j], dim=0)
        if passage not in seen[j]:
            seen[j].add(passage)
            members[j].append(passage)
    covered = {p for m in members for p in m}
    for p in range(n_passages):
        if p in covered:
            continue
        if fallback_keys is None:
            raise ValueError(f"passage {p} has no mention and no fallback key")
        keys[n] = F.normalize(fallback_keys[p].float(), dim=0)
        members.append([p])
        n += 1
    ordered = [sorted(m) for m in members]
    return Layout("C", ordered, keys[:n].clone())


def random_matched_layout(concept: Layout, n_passages: int, seed: int) -> Layout:
    """Non-semantic partition with the node sizes and passage degrees of ``concept``.

    A random bipartite assignment (configuration model) without repeated passage-state pairs.
    Node routing keys are copied from ``concept`` so that key-based routing selects the same
    state ids while their contents are unrelated to the keys.
    """

    rng = random.Random(seed)
    node_stubs = [s for s, m in enumerate(concept.members) for _ in m]
    passage_stubs = [p for s, m in enumerate(concept.members) for p in m]
    rng.shuffle(passage_stubs)
    edges = list(zip(passage_stubs, node_stubs))
    present = set(edges)
    if len(present) != len(edges):  # repair repeated pairs by swapping partners with other edges
        for _ in range(100 * len(edges) + 1000):
            counts: dict[tuple[int, int], int] = {}
            bad = []
            for i, e in enumerate(edges):
                counts[e] = counts.get(e, 0) + 1
                if counts[e] > 1:
                    bad.append(i)
            if not bad:
                break
            for i in bad:
                j = rng.randrange(len(edges))
                (p1, s1), (p2, s2) = edges[i], edges[j]
                if i == j or p1 == p2 or s1 == s2:
                    continue
                if (p1, s2) in counts and counts[(p1, s2)] > 0 or (p2, s1) in counts and counts[(p2, s1)] > 0:
                    continue
                counts[(p1, s1)] -= 1
                counts[(p2, s2)] -= 1
                edges[i], edges[j] = (p1, s2), (p2, s1)
                counts[(p1, s2)] = counts.get((p1, s2), 0) + 1
                counts[(p2, s1)] = counts.get((p2, s1), 0) + 1
        else:
            raise RuntimeError("could not remove repeated passage-state pairs")
    members: list[list[int]] = [[] for _ in concept.members]
    for p, s in edges:
        members[s].append(p)
    return Layout("R", [sorted(m) for m in members], None if concept.keys is None else concept.keys.clone())


# ---------------------------------------------------------------- routing
def route_concept_states(layout: Layout, question_keys: Tensor, k: int) -> tuple[list[int], list[float]]:
    """Top-``k`` states by the best cosine between any question mention key and the state key."""

    if layout.keys is None or question_keys.shape[0] == 0:
        return [], []
    scores = (question_keys.float() @ layout.keys.float().T).max(dim=0).values
    top = scores.topk(min(k, scores.shape[0]))
    return [int(i) for i in top.indices], [float(v) for v in top.values]


def passage_scores(layout: Layout, question_keys: Tensor) -> Tensor:
    """Score of every passage: sum over question mentions of the best cosine to a state holding it.

    Used to rank passages for the per-passage layout (concept routing without shared states).
    """

    n_passages = len(layout.passage_states)
    out = torch.zeros(n_passages)
    if layout.keys is None or question_keys.shape[0] == 0:
        return out
    sims = (question_keys.float() @ layout.keys.float().T).cpu()  # [m, n_states]
    if layout._edges is None:
        layout._edges = (torch.tensor([p for p, ss in enumerate(layout.passage_states) for _ in ss], dtype=torch.long),
                         torch.tensor([s for ss in layout.passage_states for s in ss], dtype=torch.long))
    edge_p, edge_s = layout._edges
    if edge_p.numel() == 0:
        return out
    vals = sims[:, edge_s]  # [m, E]
    best = torch.full((sims.shape[0], n_passages), float("-inf"))
    best.scatter_reduce_(1, edge_p.expand(sims.shape[0], -1), vals, reduce="amax", include_self=True)
    best[torch.isinf(best)] = 0.0
    return best.sum(dim=0)


def top_passages(scores: Tensor, k: int) -> list[int]:
    """Top-``k`` passage ids; ties broken by lower id (deterministic)."""

    order = sorted(range(scores.shape[0]), key=lambda i: (-float(scores[i]), i))
    return order[:k]


def oracle_states(layout: Layout, gold: int, k: int) -> list[int]:
    """The (at most ``k``) smallest states that contain the gold passage (ties: lower id)."""

    states = sorted(layout.passage_states[gold], key=lambda s: (len(layout.members[s]), s))
    return states[:k]


def gated_states(layout: Layout, gold: int, question_keys: Tensor, k: int) -> list[int]:
    """Concept routing restricted to the states holding the gold passage.

    Among those states, the ``k`` whose key is closest to any question mention (ties: smaller, lower id);
    without mention keys or state keys, the smallest states.
    """

    candidates = layout.passage_states[gold]
    if layout.keys is None or question_keys.shape[0] == 0:
        return sorted(candidates, key=lambda s: (len(layout.members[s]), s))[:k]
    scores = (question_keys.float() @ layout.keys[candidates].float().T).max(dim=0).values.tolist()
    ranked = sorted(zip(candidates, scores), key=lambda t: (-t[1], len(layout.members[t[0]]), t[0]))
    return [s for s, _ in ranked[:k]]


def states_for_passages(layout: Layout, ranked_passages: list[int], k: int) -> list[int]:
    """Text routing on a shared layout: states holding the ranked passages, in rank order, up to ``k``.

    Within one passage, smaller states come first (more specific), ties by id.
    """

    chosen: list[int] = []
    for p in ranked_passages:
        for s in sorted(layout.passage_states[p], key=lambda s: (len(layout.members[s]), s)):
            if s not in chosen:
                chosen.append(s)
            if len(chosen) >= k:
                return chosen
    return chosen


def random_states(layout: Layout, k: int, rng: random.Random) -> list[int]:
    return rng.sample(range(layout.n_states), min(k, layout.n_states))


# ---------------------------------------------------------------- diagnostics
def coverage(layout: Layout, states: list[int]) -> tuple[int, int]:
    """(number of distinct passages, summed state sizes) of the selected states."""

    passages = {p for s in states for p in layout.members[s]}
    return len(passages), sum(len(layout.members[s]) for s in states)


def paired_bootstrap(a: list[float], b: list[float], n_boot: int = 10_000, seed: int = 20261111) -> tuple[float, float, float]:
    """Mean of ``a - b`` with a paired percentile bootstrap 95% CI."""

    if len(a) != len(b) or not a:
        raise ValueError("paired samples of equal, non-zero length required")
    diff = torch.tensor(a, dtype=torch.float64) - torch.tensor(b, dtype=torch.float64)
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, diff.numel(), (n_boot, diff.numel()), generator=gen)
    means = diff[idx].mean(dim=1)
    lo, hi = torch.quantile(means, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
    return float(diff.mean()), lo, hi
