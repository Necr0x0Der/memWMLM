#!/usr/bin/env python3
"""Issue #16 stage 1: compose multi-session training dialogues with exact labels.

Output records follow the LongMemEval oracle format (``question``, ``answer``,
``question_type``, ``question_date``, ``haystack_dates``, ``haystack_session_ids``,
``haystack_sessions`` as lists of ``{role, content}``, ``answer_session_ids``), plus a
``facts`` log. Several questions per history share one ``history_id`` so a trainer
can write the history once and answer each question.

Usage: gen_dialogues.py --out runs/issue-16/synth --train 6000 --val 500 --seed 0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from datetime import datetime, timedelta
from pathlib import Path

from dialogue_content import DOMAINS, FOLLOW_UP_REPLIES, FOLLOW_UPS, GENERIC_REPLIES, OPENERS, REFUSAL, REQUESTS

DATE_FORMAT = "%Y/%m/%d (%a) %H:%M"
SESSION_COUNT_WEIGHTS = {1: 35, 2: 50, 3: 8, 4: 4, 5: 2, 6: 1}  # matches the oracle set's mix
TYPES = ["single-session-user", "single-session-assistant", "multi-session", "temporal-reasoning",
         "knowledge-update", "abstention"]


def pick_values(pool: dict, split: str) -> list[str]:
    return pool["heldout"] if split == "val" else pool["train"]


def date_phrase(rng: random.Random, event: datetime, session: datetime) -> str:
    """Render the event date as the user would say it, relative or absolute."""
    delta = (session.date() - event.date()).days
    if delta == 0:
        return "today"
    if delta == 1:
        return "yesterday"
    if delta <= 6 and rng.random() < 0.5:
        return f"{delta} days ago"
    if 2 <= delta <= 9 and rng.random() < 0.5:
        return "last " + event.strftime("%A")
    if delta % 7 == 0 and delta <= 28 and rng.random() < 0.5:
        return f"{delta // 7} week{'s' if delta > 7 else ''} ago"
    day = event.day
    suffix = "th" if 11 <= day <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    return f"on {event.strftime('%B')} {day}{suffix}"


def fmt_date(d: datetime) -> str:
    return d.strftime(DATE_FORMAT)


class HistoryBuilder:
    def __init__(self, rng: random.Random, split: str, history_id: str) -> None:
        self.rng, self.split, self.history_id = rng, split, history_id
        self.domains = rng.sample(sorted(DOMAINS), k=rng.choice([1, 2, 2, 3]))
        self.n_sessions = rng.choices(list(SESSION_COUNT_WEIGHTS), weights=list(SESSION_COUNT_WEIGHTS.values()))[0]
        start = datetime(2023, 1, 1) + timedelta(days=rng.randint(0, 300), hours=rng.randint(8, 22), minutes=rng.randint(0, 59))
        self.dates: list[datetime] = [start]
        for _ in range(self.n_sessions - 1):
            self.dates.append(self.dates[-1] + timedelta(days=rng.randint(2, 40), hours=rng.randint(-6, 6)))
        self.question_date = self.dates[-1] + timedelta(days=rng.randint(1, 20), hours=rng.randint(0, 6))
        self.sessions: list[list[dict]] = [[] for _ in range(self.n_sessions)]
        self.facts: list[dict] = []  # {kind, domain, key, value, session, date, ...}
        self.used_attr: set[tuple[str, str]] = set()
        self.used_rec: set[tuple[str, str]] = set()
        self.update_state: dict[tuple[str, str], list[tuple[str, int]]] = {}
        self.events: list[dict] = []
        self.counts: dict[tuple[str, str], list[tuple[int, int]]] = {}
        self.rec_values: dict[tuple[str, str], str] = {}
        self.main_domain = self.domains[0]
        self.main_count = (self.main_domain, rng.choice(sorted(DOMAINS[self.main_domain]["counts"])))

    # ---- fact sentences -------------------------------------------------
    def attr_sentence(self, domain: str, s: int) -> str | None:
        free = [k for k in DOMAINS[domain]["attrs"] if (domain, k) not in self.used_attr]
        if not free:
            return None
        key = self.rng.choice(free)
        spec = DOMAINS[domain]["attrs"][key]
        value = self.rng.choice(pick_values(spec, self.split))
        self.used_attr.add((domain, key))
        self.facts.append({"kind": "attr", "domain": domain, "key": key, "value": value, "session": s})
        return self.rng.choice(spec["say"]).format(v=value)

    def update_sentence(self, domain: str, s: int) -> str | None:
        key = self.rng.choice(sorted(DOMAINS[domain]["updates"]))
        spec = DOMAINS[domain]["updates"][key]
        history = self.update_state.setdefault((domain, key), [])
        if history and history[-1][1] == s:
            return None  # one value per session
        pool = [v for v in pick_values(spec, self.split) if v not in {h[0] for h in history}]
        if not pool:
            return None
        value = self.rng.choice(pool)
        history.append((value, s))
        self.facts.append({"kind": "update", "domain": domain, "key": key, "value": value, "session": s, "version": len(history)})
        template = spec["say_first"] if len(history) == 1 else spec["say_change"]
        return self.rng.choice(template).format(v=value)

    def event_sentence(self, domain: str, s: int) -> str | None:
        used = {(e["domain"], e["key"]) for e in self.events}
        free = [k for k in DOMAINS[domain]["events"] if (domain, k) not in used]
        if not free:
            return None
        key = self.rng.choice(free)
        spec = DOMAINS[domain]["events"][key]
        session_date = self.dates[s]
        lower = self.dates[s - 1] + timedelta(days=1) if s else session_date - timedelta(days=30)
        span = max(0, (session_date.date() - lower.date()).days)
        event_date = session_date - timedelta(days=self.rng.randint(0, span))
        event_date = event_date.replace(hour=12, minute=0)
        self.events.append({"domain": domain, "key": key, "name": spec["name"], "date": event_date, "session": s})
        self.facts.append({"kind": "event", "domain": domain, "key": key, "value": event_date.strftime("%Y-%m-%d"), "session": s})
        return self.rng.choice(spec["say"]).format(d=date_phrase(self.rng, event_date, session_date))

    def count_sentence(self, domain: str, s: int) -> str | None:
        key = self.rng.choice(sorted(DOMAINS[domain]["counts"]))
        spec = DOMAINS[domain]["counts"][key]
        tallies = self.counts.setdefault((domain, key), [])
        if tallies and tallies[-1][1] == s:
            return None
        n = self.rng.randint(20, 180) if spec.get("money") else self.rng.randint(2, 6)
        tallies.append((n, s))
        self.facts.append({"kind": "count", "domain": domain, "key": key, "value": n, "session": s})
        return self.rng.choice(spec["say"]).format(n=n)

    def rec_reply(self, domain: str, s: int, request_index: int) -> str:
        """The reply that answers request ``request_index``; ``{rec:key}`` slots name a recommendation once per history."""
        text = DOMAINS[domain]["replies"][request_index]

        def fill(match: re.Match) -> str:
            key = match.group(1)
            if (domain, key) in self.used_rec:
                return self.rec_values[(domain, key)]
            value = self.rng.choice(pick_values(DOMAINS[domain]["recs"][key], self.split))
            self.used_rec.add((domain, key))
            self.rec_values[(domain, key)] = value
            self.facts.append({"kind": "rec", "domain": domain, "key": key, "value": value, "session": s})
            return value

        return re.sub(r"\{rec:(\w+)\}", fill, text)

    # ---- session composition -------------------------------------------
    def count_sentence_main(self, domain: str, s: int) -> str | None:
        """Prefer the history's recurring count topic, so multi-session sums exist."""
        if self.main_count and self.main_count[0] == domain:
            key = self.main_count[1]
            spec = DOMAINS[domain]["counts"][key]
            tallies = self.counts.setdefault((domain, key), [])
            if tallies and tallies[-1][1] == s:
                return None
            n = self.rng.randint(20, 180) if spec.get("money") else self.rng.randint(2, 6)
            tallies.append((n, s))
            self.facts.append({"kind": "count", "domain": domain, "key": key, "value": n, "session": s})
            return self.rng.choice(spec["say"]).format(n=n)
        return self.count_sentence(domain, s)

    def build_session(self, s: int) -> None:
        # the main domain carries most sessions, so updates and counts can recur across sessions
        domain = self.main_domain if (s == 0 or self.rng.random() < 0.7) else self.rng.choice(self.domains)
        turns = self.rng.randint(2, 4)
        makers = [self.attr_sentence, self.update_sentence, self.event_sentence, self.count_sentence_main]
        request_order = self.rng.sample(range(len(REQUESTS[domain])), k=len(REQUESTS[domain]))
        for t in range(turns):
            parts = []
            opener = self.rng.choice(OPENERS) if t == 0 else ""
            n_facts = self.rng.choice([1, 1, 2]) if t == 0 else self.rng.choice([0, 1, 1])
            for maker in self.rng.sample(makers, k=len(makers)):
                if len(parts) >= n_facts:
                    break
                sentence = maker(domain, s)
                if sentence:
                    parts.append(sentence)
            if t > 0 and not parts and self.rng.random() < 0.5:
                user = self.rng.choice(FOLLOW_UPS)
                assistant = self.rng.choice(FOLLOW_UP_REPLIES)
            else:
                ri = request_order[t % len(request_order)]
                user = " ".join(x for x in [opener, *parts, REQUESTS[domain][ri]] if x)
                assistant = self.rec_reply(domain, s, ri)
            self.sessions[s].append({"role": "user", "content": user, "has_answer": False})
            self.sessions[s].append({"role": "assistant", "content": assistant, "has_answer": False})

    def build(self) -> None:
        for s in range(self.n_sessions):
            self.build_session(s)

    # ---- questions ----------------------------------------------------
    def questions(self) -> list[dict]:
        rng = self.rng
        out: list[dict] = []

        def rec(qtype: str, q: str, a: str, sessions: list[int]) -> dict:
            return {"question_type": qtype, "question": q, "answer": a, "answer_sessions": sessions}

        attrs = [f for f in self.facts if f["kind"] == "attr"]
        if attrs:
            f = rng.choice(attrs)
            out.append(rec("single-session-user", rng.choice(DOMAINS[f["domain"]]["attrs"][f["key"]]["q"]), f["value"], [f["session"]]))
        recs = [f for f in self.facts if f["kind"] == "rec"]
        if recs:
            f = rng.choice(recs)
            out.append(rec("single-session-assistant", rng.choice(DOMAINS[f["domain"]]["recs"][f["key"]]["q"]), f["value"], [f["session"]]))
        multi = [(k, v) for k, v in self.counts.items() if len(v) >= 2]
        if multi:
            (domain, key), tallies = rng.choice(multi)
            spec = DOMAINS[domain]["counts"][key]
            total = sum(n for n, _ in tallies)
            answer = f"${total}" if spec.get("money") else f"{total} {spec['unit']}"
            out.append(rec("multi-session", rng.choice(spec["q"]), answer, sorted({s for _, s in tallies})))
        if len(self.events) >= 2:
            a, b = rng.sample(self.events, 2)
            if a["date"] != b["date"]:
                kind = rng.random()
                first = a if a["date"] < b["date"] else b
                days = abs((a["date"].date() - b["date"].date()).days)
                if kind < 0.45:
                    q = f"Which happened first, {a['name']} or {b['name']}?"
                    out.append(rec("temporal-reasoning", q[0].upper() + q[1:], first["name"][0].upper() + first["name"][1:], sorted({a["session"], b["session"]})))
                else:
                    q = f"How many days passed between {first['name']} and {(b if first is a else a)['name']}?"
                    out.append(rec("temporal-reasoning", q[0].upper() + q[1:], f"{days} days", sorted({a["session"], b["session"]})))
        elif self.events:
            e = self.events[0]
            days = (self.question_date.date() - e["date"].date()).days
            q = f"How many days ago was {e['name']}?"
            out.append(rec("temporal-reasoning", q[0].upper() + q[1:], f"{days} days ago", [e["session"]]))
        updated = [(k, v) for k, v in self.update_state.items() if len(v) >= 2]
        if updated:
            (domain, key), versions = rng.choice(updated)
            spec = DOMAINS[domain]["updates"][key]
            if rng.random() < 0.6:
                out.append(rec("knowledge-update", rng.choice(spec["q_now"]), versions[-1][0], [versions[-1][1]]))
            else:
                out.append(rec("knowledge-update", rng.choice(spec["q_prev"]), versions[-2][0], [versions[-2][1]]))
        elif self.update_state:
            (domain, key), versions = rng.choice(sorted(self.update_state.items()))
            out.append(rec("knowledge-update", rng.choice(DOMAINS[domain]["updates"][key]["q_now"]), versions[-1][0], [versions[-1][1]]))
        if rng.random() < 0.3:  # LongMemEval has 6% abstention; with ~4 questions per history this gives ~8%
            domain = rng.choice(self.domains)
            q, _entity = rng.choice(DOMAINS[domain]["absent"])
            out.append(rec("abstention", q, REFUSAL, []))
        rng.shuffle(out)
        return out


def build_history(rng: random.Random, split: str, index: int) -> list[dict]:
    history_id = f"{split}_{index:05d}"
    builder = HistoryBuilder(rng, split, history_id)
    builder.build()
    qs = builder.questions()
    session_ids = [f"{history_id}_s{s + 1}" for s in range(builder.n_sessions)]
    records = []
    for qi, q in enumerate(qs):
        records.append({
            "question_id": f"{history_id}_q{qi}" + ("_abs" if q["question_type"] == "abstention" else ""),
            "history_id": history_id,
            "question_type": q["question_type"],
            "question": q["question"],
            "answer": q["answer"],
            "question_date": fmt_date(builder.question_date),
            "haystack_dates": [fmt_date(d) for d in builder.dates],
            "haystack_session_ids": session_ids,
            "haystack_sessions": builder.sessions,
            "answer_session_ids": [session_ids[s] for s in q["answer_sessions"]],
            "facts": builder.facts,
        })
    return records


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train", type=int, default=6000)
    p.add_argument("--val", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": args.seed, "splits": {}}
    for split, n in (("train", args.train), ("val", args.val)):
        rng = random.Random(f"{args.seed}-{split}")
        path = args.out / f"{split}.jsonl"
        n_q, by_type = 0, {}
        with path.open("w", encoding="utf-8") as f:
            for i in range(n):
                for r in build_history(rng, split, i):
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    n_q += 1
                    by_type[r["question_type"]] = by_type.get(r["question_type"], 0) + 1
        manifest["splits"][split] = {"histories": n, "questions": n_q, "by_type": by_type,
                                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        print(split, manifest["splits"][split])
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
