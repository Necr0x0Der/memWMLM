#!/usr/bin/env python3
"""Extract concept mentions (issue #19, README "Mention extractor").

Texts: every passage and question of the global-v1 table (which contains the banks-v2 calibration
and eval rows) and the answer-swapped passages of the eval rows. Mentions are spaCy named entities
(minus numeric labels; dates only with a four-digit year) plus noun chunks rooted in a proper noun
that do not overlap an entity. For questions with no such mention, common-noun chunks are used as a
marked fallback (``fallback`` = true); passages never use the fallback.

Output ``texts.jsonl``: ``{"id", "kind", "text", "mentions": [{"start", "end", "text", "label", "fallback"}]}``
with ids ``p:<qid>`` (passage), ``c:<qid>`` (answer-swapped passage), ``q:<qid>`` (question).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "issue-6-delta-rule-memory"))
from run_banks import read_jsonl  # noqa: E402

KEEP_LABELS = {"PERSON", "NORP", "FAC", "ORG", "GPE", "LOC", "PRODUCT", "EVENT", "WORK_OF_ART", "LAW", "LANGUAGE"}
YEAR = re.compile(r"\b\d{4}\b")
GENERIC_NOUNS = frozenset(
    "name word term title person people man woman year years day country city state thing things kind type "
    "way one place part number group member form line series film book song novel".split()
)
VERSION = "spacy-en_core_web_sm-v1"


def mentions_of(doc, question: bool) -> list[dict]:
    out, taken = [], []

    def add(span, label, fallback=False):
        if any(span.start_char < e and s < span.end_char for s, e in taken):
            return
        taken.append((span.start_char, span.end_char))
        out.append({"start": span.start_char, "end": span.end_char, "text": span.text, "label": label,
                    "fallback": fallback})

    for ent in doc.ents:
        if ent.label_ in KEEP_LABELS or (ent.label_ == "DATE" and YEAR.search(ent.text)):
            add(ent, ent.label_)
    for chunk in doc.noun_chunks:
        if chunk.root.pos_ == "PROPN":
            add(chunk, "PROPN_CHUNK")
    if question and not out:
        for chunk in doc.noun_chunks:
            if chunk.root.pos_ == "NOUN" and chunk.root.lemma_.lower() not in GENERIC_NOUNS:
                add(chunk, "NOUN_CHUNK", fallback=True)
    return sorted(out, key=lambda m: m["start"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--questions", type=Path, default=Path("runs/delta-rule/global-v1/questions.jsonl"))
    p.add_argument("--output", type=Path, default=Path("runs/concept-sharded/texts.jsonl"))
    p.add_argument("--processes", type=int, default=4)
    args = p.parse_args()
    import spacy

    nlp = spacy.load("en_core_web_sm")
    rows = read_jsonl(args.questions)
    items = []
    for r in rows:
        if r.get("passage"):
            items.append((f"p:{r['question_id']}", "passage", r["passage"]))
            items.append((f"q:{r['question_id']}", "question", r["question"]))
            if r["split"] == "dev":
                items.append((f"c:{r['question_id']}", "cf_passage", r["counterfactual"]["passage"]))
    docs = nlp.pipe([t for _, _, t in items], batch_size=256, n_process=args.processes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with args.output.open("w", encoding="utf-8") as handle:
        for (tid, kind, text), doc in zip(items, docs, strict=True):
            line = json.dumps({"id": tid, "kind": kind, "text": text, "mentions": mentions_of(doc, kind == "question")},
                              ensure_ascii=False, sort_keys=True) + "\n"
            handle.write(line)
            digest.update(line.encode())
    texts = [json.loads(l) for l in args.output.read_text(encoding="utf-8").split("\n") if l]
    stats = {}
    for kind in ("passage", "cf_passage", "question"):
        sel = [t for t in texts if t["kind"] == kind]
        stats[kind] = {"texts": len(sel), "mentions": sum(len(t["mentions"]) for t in sel),
                       "without_mention": sum(not t["mentions"] for t in sel),
                       "fallback_only": sum(bool(t["mentions"]) and all(m["fallback"] for m in t["mentions"]) for t in sel)}
    manifest = {"extractor": VERSION, "spacy": spacy.__version__, "model_version": nlp.meta["version"],
                "input": str(args.questions), "output_sha256": digest.hexdigest(), "stats": stats}
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
