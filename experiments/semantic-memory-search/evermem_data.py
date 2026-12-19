"""Import whole EverMemBench topic histories, without question-conditioned writes.

One inspected topic is development data, not a held-out benchmark. Questions are
asked after the complete supplied history; reference dates never select input.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re


def indices(value):
    result = set()
    for part in str(value).split(","):
        match = re.fullmatch(r"\s*(\d+)(?:\s*-\s*(\d+))?\s*", part)
        if not match:
            raise ValueError(f"invalid reference index: {value}")
        start, end = int(match[1]), int(match[2] or match[1])
        if start < 1 or end < start:
            raise ValueError(f"invalid reference range: {value}")
        result.update(range(start, end + 1))
    return result


def convert(dialogues, questions):
    topics = {str(day["topic_id"]) for day in dialogues}
    if len(topics) != 1:
        raise ValueError("one complete topic per import is required")
    topic = next(iter(topics))
    messages = []
    seen = set()
    for day in dialogues:
        for group, rows in day["dialogues"].items():
            for row in rows or []:
                key = (day["date"], group, int(row["message_index"]))
                stamp = datetime.fromisoformat(row["time"])
                if key in seen or stamp.date().isoformat() != day["date"]:
                    raise ValueError(f"duplicate message or inconsistent date: {key}")
                seen.add(key)
                messages.append((stamp, key, row))
    messages.sort(key=lambda x: (x[0], x[1]))
    episodes, addresses = [], {}
    for step, (_, key, row) in enumerate(messages, 1):
        addresses[key] = step
        episodes.append({"id": step, "text": f"[{row['time']}] [{key[1]}] {row['speaker']}: {row['dialogue']}",
                         "writes": [], "source_reference": list(key)})
    queries, seen_q = [], set()
    for q in questions:
        if str(q["topic_id"]) != topic or q["id"] in seen_q:
            raise ValueError("question topic mismatch or duplicate ID")
        seen_q.add(q["id"])
        sources = set()
        for ref in q["R"]:
            for index in indices(ref["message_index"]):
                key = (ref["date"], ref["group"], index)
                if key not in addresses:
                    raise ValueError(f"unresolved reference for {q['id']}: {key}")
                sources.add(addresses[key])
        options = q.get("options")
        question = q["Q"]
        if options:
            if q["A"] not in options:
                raise ValueError("correct choice missing from options")
            question += "\nOptions:\n" + "\n".join(f"{k}: {v}" for k, v in sorted(options.items()))
            question += "\nReturn only the option letter, or Unknown if the evidence is insufficient."
        queries.append({"id": q["id"], "prefix": len(episodes), "question": question,
                        "retrieval_question": q["Q"], "answer": q["A"],
                        "answer_format": "choice" if options else "text",
                        "source": "evermem", "kind": "_".join(q["id"].split("_")[:2]),
                        "group": None, "sources": sorted(sources), "addresses": [],
                        "address_labels": False, "reference_coverage_is_answerability": False})
    return {"schema": "evermem-stream-v1", "id": f"evermem-{topic}", "family": f"evermem-{topic}",
            "split": "validation", "has_annotations": False, "episodes": episodes, "queries": queries}


def prepare(dialogue, qa, output):
    dialogue, qa, output = Path(dialogue), Path(qa), Path(output)
    world = convert(json.loads(dialogue.read_text()), json.loads(qa.read_text()))
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"schema": "evermem-stream-v1", "source": "https://huggingface.co/datasets/EverMind-AI/EverMemBench-Dynamic",
                "source_sha256": {"dialogue": hashlib.sha256(dialogue.read_bytes()).hexdigest(),
                                  "qa": hashlib.sha256(qa.read_bytes()).hexdigest()},
                "purpose": "inspected topic for development only; no training or held-out test split",
                "question_time_policy": "after whole history; no inferred query timestamps",
                "files": {}}
    for split in ("train", "validation", "test"):
        data = (json.dumps(world, ensure_ascii=False) + "\n").encode() if split == "validation" else b""
        (output / f"{split}.jsonl").write_bytes(data)
        manifest["files"][split] = {"sha256": hashlib.sha256(data).hexdigest(),
                                    "worlds": int(split == "validation")}
    manifest["episodes"] = len(world["episodes"])
    manifest["questions"] = len(world["queries"])
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dialogue", required=True, type=Path)
    parser.add_argument("--qa", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    print(json.dumps(prepare(**vars(parser.parse_args())), indent=2))
