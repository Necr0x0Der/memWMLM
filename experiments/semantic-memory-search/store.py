"""Bounded runtime stores and lexical retrieval; no gold data dependencies."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import math
import re


def json_bytes(value):
    return len(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())


def words(text):
    return re.findall(r"\w+", text.casefold())


@dataclass
class Episode:
    id: int
    tokens: list[int]

    def size(self):
        return 4 * len(self.tokens) + json_bytes({"id": self.id, "length": len(self.tokens)})


class Episodes:
    def __init__(self, budget, tokenizer):
        self.budget, self.tokenizer = budget, tokenizer
        self.rows = []
        self.evictions = 0

    @property
    def size(self):
        return sum(x.size() for x in self.rows)

    def append(self, episode_id, text):
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        self.rows.append(Episode(episode_id, ids))
        while self.size > self.budget:
            self.rows.pop(0)
            self.evictions += 1

    def text(self, row):
        return self.tokenizer.decode(row.tokens, skip_special_tokens=False)

    def recent(self, max_tokens):
        out, used = [], 0
        for row in reversed(self.rows):
            text = f"[{row.id}] {self.text(row)}"
            n = len(self.tokenizer(text, add_special_tokens=False)["input_ids"])
            if used + n > max_tokens:
                break
            out.append(text)
            used += n
        return "\n".join(reversed(out))

    def search(self, question, top_k):
        # Rebuild a transient BM25 index. No unbudgeted persistent text/index.
        if not self.rows or top_k <= 0:
            return []
        docs = [Counter(words(self.text(r))) for r in self.rows]
        df = Counter(t for d in docs for t in d)
        avg = sum(sum(d.values()) for d in docs) / len(docs) or 1
        query = set(words(question))
        scores = []
        for row, doc in zip(self.rows, docs):
            length = sum(doc.values())
            score = 0.
            for term in query:
                freq = doc[term]
                if freq:
                    idf = math.log(1 + (len(docs) - df[term] + .5) / (df[term] + .5))
                    score += idf * freq * 2.5 / (freq + 1.5 * (.25 + .75 * length / avg))
            if score > 0:
                scores.append((score, row.id, row))
        return [r for _, _, r in sorted(scores, key=lambda x: (x[0], x[1]), reverse=True)[:top_k]]


@dataclass
class Fact:
    entity: str
    relation: str
    payload: bytes | str
    step: int
    sources: list[int]
    aliases: list[str] = field(default_factory=list)
    confirmations: int = 1

    @property
    def key(self):
        return self.entity, self.relation

    def metadata(self):
        return {"entity": self.entity, "relation": self.relation, "step": self.step,
                "sources": self.sources, "aliases": self.aliases, "confirmations": self.confirmations}

    def size(self):
        return json_bytes(self.metadata()) + (len(self.payload) if isinstance(self.payload, bytes)
                                              else len(self.payload.encode()))


class Facts:
    def __init__(self, budget):
        self.budget, self.rows = budget, {}
        self.evictions = 0

    @property
    def size(self):
        return sum(x.size() for x in self.rows.values())

    def entities(self):
        entities = {}
        for row in self.rows.values():
            entities.setdefault(row.entity, set()).update(row.aliases)
        return [{"entity": k, "aliases": sorted(v)} for k, v in sorted(entities.items())]

    def put(self, row):
        self.rows[row.key] = row
        self.enforce()

    def enforce(self):
        while self.size > self.budget:
            oldest = min(self.rows, key=lambda k: (self.rows[k].step, k))
            del self.rows[oldest]
            self.evictions += 1

    def update(self, op, step, encode):
        address = op["entity"], op["relation"]
        old = self.rows.get(address)
        aliases = sorted(set(op.get("aliases", []) + (old.aliases if old else [])))
        if op["op"] == "confirm":
            if old is None:
                # Confirmation of an evicted fact can reconstruct it from its literal span.
                if not op.get("span"):
                    return False
            else:
                old.confirmations += 1
                old.aliases = aliases
                self.enforce()
                return True
        if op["op"] == "copy":
            source = self.rows.get(tuple(op["from"]))
            if source is None:
                return False
            payload, sources = source.payload, sorted(set(source.sources + [step]))
        else:
            payload, sources = encode(op), [step]
        self.put(Fact(*address, payload, step, sources, aliases))
        return True


def validate_ops(raw, observation):
    """Strict schema and literal-span checks; never silently repair with annotations."""
    if not isinstance(raw, dict) or not isinstance(raw.get("writes"), list):
        raise ValueError("expected object with writes list")
    out = []
    for op in raw["writes"]:
        if not isinstance(op, dict) or not valid_name(op.get("relation")):
            raise ValueError("invalid relation")
        if not isinstance(op.get("entity"), str) or not 0 < len(op["entity"]) <= 128:
            raise ValueError("invalid entity")
        if op.get("op") not in ("set", "confirm", "copy"):
            raise ValueError("invalid operation")
        aliases = op.get("aliases", [])
        if not isinstance(aliases, list) or len(aliases) > 8 or any(
                not isinstance(x, str) or not 0 < len(x) <= 128 for x in aliases):
            raise ValueError("invalid aliases")
        clean = {k: op[k] for k in ("entity", "relation", "op")}
        clean.update(aliases=aliases, observation=observation)
        if op["op"] == "copy":
            source = op.get("from")
            if not isinstance(source, list) or len(source) != 2 or not all(valid_name(x) for x in source):
                raise ValueError("invalid copy address")
            clean["from"] = source
        else:
            span = op.get("span")
            if not isinstance(span, str) or not span or span not in observation:
                raise ValueError("value span is not literal evidence")
            clean["span"] = span
        out.append(clean)
    return out


def validate_route(raw):
    addresses = raw.get("addresses") if isinstance(raw, dict) else None
    if not isinstance(addresses, list):
        raise ValueError("expected an address list")
    out = []
    for x in addresses:
        if not isinstance(x, list) or len(x) != 2 or not all(valid_name(part) for part in x):
            raise ValueError("invalid read address")
        if tuple(x) not in out:
            out.append(tuple(x))
    return out


def valid_name(value):
    """Validate representation, not a task-specific relation vocabulary."""
    return isinstance(value, str) and 0 < len(value.strip()) <= 128
