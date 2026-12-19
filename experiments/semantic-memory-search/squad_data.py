"""Whole paragraphs and all questions from official SQuAD TRAIN, split by article.

No answer-conditioned cropping, field extraction or future questions at write time.
Official dev is not used. A bank is a stream of unrelated unmodified paragraphs,
not evidence of temporal-update competence.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random

SOURCE_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json"


def prepare_squad(source, output, seed=42, bank_size=4, max_articles=0):
    source, output = Path(source), Path(output)
    if bank_size < 1:
        raise ValueError("bank size must be positive")
    if "dev" in source.name.lower():
        raise ValueError("use official TRAIN, not the previously inspected official dev")
    raw_source = source.read_bytes()
    articles = json.loads(raw_source)["data"]
    titles = sorted({a["title"] for a in articles})
    if len(titles) != len(articles):
        raise ValueError("duplicate article titles")
    rng = random.Random(seed)
    rng.shuffle(titles)
    if max_articles:
        titles = titles[:max_articles]
    if len(titles) < 3:
        raise ValueError("at least three articles are needed for disjoint splits")
    heldout = max(1, len(titles) // 10)
    splits = {"validation": titles[:heldout], "test": titles[heldout:2 * heldout], "train": titles[2 * heldout:]}
    by_title = {a["title"]: a for a in articles}
    seen_contexts, seen_ids = set(), set()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"schema": "squad-stream-v1", "source": SOURCE_URL,
                "license": "CC BY-SA 4.0", "source_sha256": hashlib.sha256(raw_source).hexdigest(),
                "seed": seed, "bank_size": bank_size, "article_splits": splits,
                "official_dev_used": False, "files": {}, "duplicate_paragraphs_dropped": 0}
    for split in ("train", "validation", "test"):
        paragraphs = []
        for title in splits[split]:
            for paragraph in by_title[title]["paragraphs"]:
                text = paragraph["context"]
                digest = hashlib.sha256(text.encode()).hexdigest()
                if digest in seen_contexts:
                    manifest["duplicate_paragraphs_dropped"] += 1
                    continue
                seen_contexts.add(digest)
                if not paragraph["qas"]:
                    continue
                for qa in paragraph["qas"]:
                    if qa["id"] in seen_ids:
                        raise ValueError("question id reused across paragraphs")
                    seen_ids.add(qa["id"])
                    for answer in qa["answers"]:
                        start = answer["answer_start"]
                        if text[start:start + len(answer["text"]) ] != answer["text"]:
                            raise ValueError(f"bad answer offset: {qa['id']}")
                paragraphs.append((title, paragraph))
        rng.shuffle(paragraphs)
        worlds = []
        for offset in range(0, len(paragraphs), bank_size):
            bank = paragraphs[offset:offset + bank_size]
            episodes, questions = [], []
            world_id = f"squad-{split}-{offset // bank_size}"
            for index, (title, paragraph) in enumerate(bank, 1):
                episodes.append({"id": index, "text": paragraph["context"], "writes": [],
                                 "source_title": title})
                for qa in paragraph["qas"]:
                    aliases = sorted({a["text"] for a in qa["answers"]})
                    questions.append({"id": qa["id"], "prefix": len(bank), "question": qa["question"],
                                      "answer": qa["answers"][0]["text"] if aliases else "Unknown",
                                      "aliases": aliases or ["Unknown"], "source": "squad", "kind": "natural_qa",
                                      "group": None, "sources": [index] if aliases else [],
                                      "support_sets": [[[index]]] if aliases else [],
                                      "addresses": [], "address_labels": False})
            worlds.append({"schema": "squad-stream-v1", "id": world_id, "family": world_id,
                           "split": split, "has_annotations": False, "episodes": episodes, "queries": questions})
        raw = "".join(json.dumps(w, ensure_ascii=False) + "\n" for w in worlds).encode()
        (output / f"{split}.jsonl").write_bytes(raw)
        manifest["files"][split] = {"sha256": hashlib.sha256(raw).hexdigest(), "worlds": len(worlds),
                                    "articles": len(splits[split]), "paragraphs": len(paragraphs),
                                    "questions": sum(len(w["queries"]) for w in worlds)}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True, help="official train-v1.1.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bank-size", type=int, default=4)
    p.add_argument("--max-articles", type=int, default=0, help="software smoke subset only")
    manifest = prepare_squad(**vars(p.parse_args()))
    print(json.dumps(manifest["files"], indent=2))
