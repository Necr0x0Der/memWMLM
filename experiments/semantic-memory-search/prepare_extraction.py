"""Convert official Re-DocRED splits to question-free extraction supervision."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from extraction_schema import validate, PROMPT_VERSION

REDOCRED_REVISION = "ccfb54f5ddf5836027c87badda10f6dfc56efaac"
RELATION_REVISION = "3eec8f2c6b12232e05d610b1e2758a34c566616e"
SOURCE_FILES = {"train": "train_revised.json", "validation": "dev_revised.json", "test": "test_revised.json"}
DATA_SCHEMA = "redocred-extraction-v2"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def annotation_issues(raw):
    """Detect known ambiguous labels without guessing replacement annotations."""
    issues, clusters = [], {}
    for entity_id, mentions in enumerate(raw["vertexSet"]):
        types = Counter(m["type"] for m in mentions)
        if len(types) > 1:
            issues.append({"reason": "conflicting_entity_types", "original_entity": entity_id,
                           "type_counts": dict(types)})
        key = tuple(sorted({(m["type"], m["sent_id"], *m["pos"]) for m in mentions}))
        if key and key in clusters:
            issues.append({"reason": "duplicate_typed_span_cluster", "original_entity": entity_id,
                           "duplicate_of": clusters[key]})
        clusters[key] = entity_id
    return issues


def document_id(raw):
    return "redocred-" + hashlib.sha256(json.dumps(raw["sents"], ensure_ascii=False).encode()).hexdigest()


def convert_document(raw, relations, entity_types):
    issues = annotation_issues(raw)
    if issues:
        raise ValueError(f"ambiguous annotations in {raw['title']}: {issues}")
    sentences = raw["sents"]
    if not sentences or any(not isinstance(s, list) or not s or
                            any(not isinstance(t, str) or not t for t in s) for s in sentences):
        raise ValueError("invalid source sentences")
    text = "\n".join(" ".join(s) for s in sentences)
    groups = []
    for old_id, mentions in enumerate(raw["vertexSet"]):
        if not mentions:
            raise ValueError("empty entity cluster")
        chosen_type = mentions[0]["type"]
        spans = []
        for m in mentions:
            sid, (start, end) = m["sent_id"], m["pos"]
            if not (0 <= sid < len(sentences) and 0 <= start < end <= len(sentences[sid])):
                raise ValueError(f"invalid source offsets in {raw['title']}")
            # Use source tokens, not the differently detokenized annotation name.
            spans.append((sid, start, end, " ".join(sentences[sid][start:end])))
        spans.sort()
        unique = sorted({s[:3] for s in spans})
        groups.append((spans[0][:3], old_id, chosen_type,
                       [dict(zip(("sentence", "start", "end"), s)) for s in unique]))
    groups.sort()
    entities, mapping = [], {}
    for _, old_id, etype, mentions in groups:
        eid = f"e{len(entities)}"
        mapping[old_id] = eid
        entities.append({"id": eid, "type": etype, "mentions": mentions})
    triples = set()
    for label in raw["labels"]:
        if label["h"] not in mapping or label["t"] not in mapping:
            raise ValueError("invalid annotated endpoint")
        triples.add((mapping[label["h"]], label["r"], mapping[label["t"]]))
    target = {"entities": entities, "facts": [dict(zip(("subject", "relation", "object"), triple))
                                                for triple in sorted(triples)]}
    validate(target, text, relations, entity_types, sentences)
    return {"id": document_id(raw), "title": raw["title"],
            "text": text, "sentences": sentences, "target": target}


def prepare(source, output):
    source, output = Path(source), Path(output)
    relations = json.loads((source / "rel_info.json").read_text())
    raw = {split: json.loads((source / filename).read_text()) for split, filename in SOURCE_FILES.items()}
    types = sorted({m["type"] for d in raw["train"] for entity in d["vertexSet"] for m in entity})
    rows = {split: [] for split in raw}
    seen, seen_titles, dropped, quarantined = set(), set(), [], []
    # Protect held-out documents; remove overlapping training articles rather
    # than letting the same source article appear on both sides of evaluation.
    for split in ("test", "validation", "train"):
        for source_index, doc in enumerate(raw[split]):
            did = document_id(doc)
            overlap = did in seen or doc["title"].casefold() in seen_titles
            # Reserve even excluded held-out articles: quarantine must not
            # allow their training copies to leak back into the dataset.
            seen.add(did)
            seen_titles.add(doc["title"].casefold())
            issues = annotation_issues(doc)
            if issues:
                quarantined.append({"split": split, "source_index": source_index,
                                    "id": did, "title": doc["title"], "issues": issues, "source": doc})
            if overlap:
                dropped.append({"split": split, "id": did, "title": doc["title"],
                                "reason": "duplicate content or casefolded title; priority test > validation > train"})
            if not overlap and not issues:
                rows[split].append(convert_document(doc, relations, types))
    output.mkdir(parents=True, exist_ok=False)
    quarantine_path = output / "quarantine.jsonl"
    quarantine_path.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in quarantined))
    manifest = {"schema": DATA_SCHEMA, "prompt_version": PROMPT_VERSION,
                "dataset_revision": REDOCRED_REVISION, "relation_dictionary_revision": RELATION_REVISION,
                "relation_dictionary_source": "https://github.com/ridiculouz/TaG/blob/" + RELATION_REVISION + "/data/docred/rel_info.json",
                "source_sha256": {name: sha(source / name) for name in [*SOURCE_FILES.values(), "rel_info.json"]},
                "relations": relations, "entity_types": types, "files": {},
                "episode_text": "Source tokenized sentences joined with spaces and newlines; original tokens retained.",
                "type_policy": "Exclude entire documents with conflicting cluster types or duplicate typed-span clusters; no type voting or cluster merging.",
                "quarantine": {"file": quarantine_path.name, "sha256": sha(quarantine_path),
                               "documents": {s: sum(d['split'] == s for d in quarantined) for s in raw},
                               "issues": {s: dict(Counter(i['reason'] for d in quarantined if d['split'] == s
                                                         for i in d['issues'])) for s in raw}},
                "input_policy": "Text and fixed schema only; no title, gold entities, labels, QA or evidence indices.",
                "split_policy": "Source splits with overlap removal; priority test > validation > train.",
                "dropped_documents": dropped}
    for split, docs in rows.items():
        path = output / f"{split}.jsonl"
        with path.open("w") as stream:
            for doc in docs:
                stream.write(json.dumps(doc, ensure_ascii=False) + "\n")
        manifest["files"][split] = {"sha256": sha(path), "documents": len(docs),
                                    "entities": sum(len(d["target"]["entities"]) for d in docs),
                                    "facts": sum(len(d["target"]["facts"]) for d in docs)}
    write_json(output / "manifest.json", manifest)
    return manifest


def load_split(data, split):
    data = Path(data)
    manifest = json.loads((data / "manifest.json").read_text())
    if manifest["schema"] != DATA_SCHEMA or manifest["prompt_version"] != PROMPT_VERSION:
        raise ValueError("incompatible extraction dataset; regenerate with the current converter into data-v2")
    if sha(data / manifest["quarantine"]["file"]) != manifest["quarantine"]["sha256"]:
        raise ValueError("quarantine differs from manifest")
    path = data / f"{split}.jsonl"
    if sha(path) != manifest["files"][split]["sha256"]:
        raise ValueError(f"{split} differs from manifest")
    with path.open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if len(rows) != manifest["files"][split]["documents"]:
        raise ValueError("document count mismatch")
    return rows, manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    result = prepare(**vars(p.parse_args()))
    print(json.dumps(result["files"], indent=2))
