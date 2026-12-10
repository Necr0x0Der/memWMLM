"""Shared data access for the issue #19 scripts: mention keys, key transform, corpus instances."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "issue-6-delta-rule-memory"))
sys.path.insert(0, str(HERE.parent / "issue-5-qwen3-factual-knowledge"))

from run_banks import BM25, read_jsonl  # noqa: E402

from memwmlm.memory import concept_index as ci  # noqa: E402

BANKS_DIR = Path("runs/delta-rule/banks-v2")
GLOBAL_DIR = Path("runs/delta-rule/global-v1")
WORK_DIR = Path("runs/concept-sharded")


_KEYS_CACHE: dict[str, dict] = {}


def _load_keys(path: Path) -> dict:
    key = str(path.resolve())
    if key not in _KEYS_CACHE:
        _KEYS_CACHE.clear()
        _KEYS_CACHE[key] = torch.load(path, map_location="cpu")
    return _KEYS_CACHE[key]


class KeyTable:
    """Mention / text-end keys of one (layer, normalisation), transformed and unit length.

    Statistics (mean, optional per-dimension std) come from the mentions of the *calibration*
    passages only.
    """

    def __init__(self, texts_path: Path, keys_path: Path, layer: int, norm: str, calibration_qids: list[str],
                 device: str = "cuda", source: str = "context") -> None:
        if norm not in ("center", "zscore") or source not in ("context", "isolated"):
            raise ValueError((norm, source))
        data = _load_keys(keys_path)
        self.layer, self.norm, self.device = layer, norm, device
        li = data["layers"].index(layer)
        self.texts = [json.loads(l) for l in texts_path.read_text(encoding="utf-8").split("\n") if l]
        self.row = {t["id"]: i for i, t in enumerate(self.texts)}
        mention_text = data["mention_text"]
        first = {}
        count = {}
        for r, ti in enumerate(mention_text.tolist()):
            first.setdefault(ti, r)
            count[ti] = count.get(ti, 0) + 1
        self.first, self.count = first, count
        if source == "isolated":  # the mention surface encoded alone (diagnostic arm)
            raw = data["isolated_keys"][:, li].float()[data["mention_surface"]]
        else:
            raw = data["mention_keys"][:, li].float()
        calib_rows = []
        for q in calibration_qids:
            ti = self.row[f"p:{q}"]
            calib_rows.extend(range(first.get(ti, 0), first.get(ti, 0) + count.get(ti, 0)))
        stats = raw[calib_rows]
        self.mean = stats.mean(dim=0)
        self.std = stats.std(dim=0).clamp_min(1e-3) if norm == "zscore" else None
        self.mention_keys = self._transform(raw).to(device)
        text_end = data["text_end"][:, li].float()
        self.text_end = F.normalize(text_end - text_end.mean(0), dim=-1).to(device)  # fallback keys of orphan passages

    def _transform(self, x: torch.Tensor) -> torch.Tensor:
        x = x - self.mean
        if self.std is not None:
            x = x / self.std
        return F.normalize(x, dim=-1)

    def mentions(self, text_id: str) -> torch.Tensor:
        ti = self.row[text_id]
        start, n = self.first.get(ti, 0), self.count.get(ti, 0)
        return self.mention_keys[start : start + n]

    def spans(self, text_id: str) -> list[dict]:
        return self.texts[self.row[text_id]]["mentions"]

    def end_key(self, text_id: str) -> torch.Tensor:
        return self.text_end[self.row[text_id]]

    def build_layout(self, passage_ids: list[str], tau: float) -> ci.Layout:
        keys, owner = [], []
        for p, tid in enumerate(passage_ids):
            m = self.mentions(tid)
            keys.append(m)
            owner.extend([p] * m.shape[0])
        mention_keys = torch.cat(keys) if keys else torch.zeros(0, self.mention_keys.shape[1], device=self.device)
        fallback = torch.stack([self.end_key(t) for t in passage_ids])
        return ci.build_index(mention_keys, owner, len(passage_ids), tau, fallback)


@dataclass
class Instance:
    """One corpus (a bank, or the global memory) with the questions asked against it."""

    name: str
    passage_ids: list[str]  # text ids written, in write order ("p:<qid>" or "c:<qid>")
    passage_texts: list[str]
    questions: list[dict]  # rows with "gold": index into the corpus or None, "named": bool
    meta: dict = field(default_factory=dict)
    _bm25: object = field(default=None, repr=False)

    def bm25_rank(self, question: str) -> list[int]:
        """All corpus passages by BM25 score (ties by lower id)."""

        from triviaqa import normalize_answer

        if self._bm25 is None:
            self._bm25 = BM25(self.passage_texts).index
        scores = self._bm25.get_scores(normalize_answer(question).split())
        return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def calibration_qids(banks_dir: Path = BANKS_DIR) -> list[str]:
    return [r["question_id"] for r in read_jsonl(banks_dir / "calibration.jsonl")]


def load_rows(path: Path = GLOBAL_DIR / "questions.jsonl") -> dict[str, dict]:
    return {r["question_id"]: r for r in read_jsonl(path)}


def make_instance(name: str, passage_qids: list[str], question_qids: list[str], rows: dict[str, dict], table: KeyTable,
                  counterfactual: set[str] | None = None) -> Instance:
    """Corpus of the passages of ``passage_qids`` (those in ``counterfactual`` replaced by the answer-swapped text)."""

    counterfactual = counterfactual or set()
    ids, texts = [], []
    for q in passage_qids:
        if q in counterfactual:
            ids.append(f"c:{q}")
            texts.append(rows[q]["counterfactual"]["passage"])
        else:
            ids.append(f"p:{q}")
            texts.append(rows[q]["passage"])
    position = {q: i for i, q in enumerate(passage_qids)}
    questions = []
    for q in question_qids:
        row = dict(rows[q])
        row["gold"] = position.get(q)
        row["named"] = any(not m["fallback"] for m in table.spans(f"q:{q}"))
        questions.append(row)
    return Instance(name, ids, texts, questions)
