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


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def convert_document(raw, relations, entity_types):
    sentences = raw["sents"]
    if not sentences or any(not isinstance(s, list) or not s or
                            any(not isinstance(t, str) or not t for t in s) for s in sentences):
        raise ValueError("invalid source sentences")
    text = "\n".join(" ".join(s) for s in sentences)
    fingerprint = hashlib.sha256(json.dumps(sentences, ensure_ascii=False).encode()).hexdigest()
    groups, normalizations = [], []
    for old_id, mentions in enumerate(raw["vertexSet"]):
        if not mentions:
            raise ValueError("empty entity cluster")
        types = Counter(m["type"] for m in mentions)
        # Re-DocRED sometimes gives one coreference cluster conflicting types.
        # Keep every document, choose majority type deterministically, and audit.
        chosen_type = sorted(types, key=lambda t: (-types[t], t))[0]
        if len(types) != 1:
            normalizations.append({"original_entity": old_id, "type_counts": dict(types),
                                   "chosen_type": chosen_type})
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
    entities, mapping, cluster_ids = [], {}, {}
    for _, old_id, etype, mentions in groups:
        key = (etype, tuple((m["sentence"], m["start"], m["end"]) for m in mentions))
        if key in cluster_ids:
            mapping[old_id] = cluster_ids[key]
            normalizations.append({"original_entity": old_id, "duplicate_cluster_merged_into": cluster_ids[key]})
            continue
        eid = f"e{len(entities)}"
        cluster_ids[key] = eid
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
    return {"id": "redocred-" + fingerprint, "title": raw["title"],
            "text": text, "sentences": sentences, "target": target,
            "annotation_normalizations": normalizations}


def prepare(source, output):
    source, output = Path(source), Path(output)
    relations = json.loads((source / "rel_info.json").read_text())
    raw = {split: json.loads((source / filename).read_text()) for split, filename in SOURCE_FILES.items()}
    types = sorted({m["type"] for d in raw["train"] for entity in d["vertexSet"] for m in entity})
    rows = {split: [convert_document(d, relations, types) for d in docs] for split, docs in raw.items()}
    seen, seen_titles, dropped = set(), set(), []
    # Protect held-out documents; remove overlapping training articles rather
    # than letting the same source article appear on both sides of evaluation.
    for split in ("test", "validation", "train"):
        retained = []
        for doc in rows[split]:
            if doc["id"] in seen or doc["title"].casefold() in seen_titles:
                dropped.append({"split": split, "id": doc["id"], "title": doc["title"],
                                "reason": "duplicate content or casefolded title; priority test > validation > train"})
                continue
            seen.add(doc["id"])
            seen_titles.add(doc["title"].casefold())
            retained.append(doc)
        rows[split] = retained
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"schema": "redocred-extraction-v1", "prompt_version": PROMPT_VERSION,
                "dataset_revision": REDOCRED_REVISION, "relation_dictionary_revision": RELATION_REVISION,
                "relation_dictionary_source": "https://github.com/ridiculouz/TaG/blob/" + RELATION_REVISION + "/data/docred/rel_info.json",
                "source_sha256": {name: sha(source / name) for name in [*SOURCE_FILES.values(), "rel_info.json"]},
                "relations": relations, "entity_types": types, "files": {},
                "episode_text": "Source tokenized sentences joined with spaces and newlines; original tokens retained.",
                "type_policy": "Majority mention type per cluster; alphabetical tie break; exact typed-span duplicate clusters merged; every normalization recorded.",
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
                                    "facts": sum(len(d["target"]["facts"]) for d in docs),
                                    "annotation_normalizations": sum(len(d["annotation_normalizations"]) for d in docs)}
    write_json(output / "manifest.json", manifest)
    return manifest


def load_split(data, split):
    data = Path(data)
    manifest = json.loads((data / "manifest.json").read_text())
    if manifest["schema"] != "redocred-extraction-v1" or manifest["prompt_version"] != PROMPT_VERSION:
        raise ValueError("incompatible extraction dataset")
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
