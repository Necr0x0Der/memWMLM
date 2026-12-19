"""Read-only structural audit; no model evaluation or semantic repeat scoring."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--history", type=Path)
    args = parser.parse_args()
    with args.csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    updated = [r for r in rows if r["updated"].lower() == "true"]
    counts = collections.Counter(r["persona_id"] for r in rows)
    result = {
        "sha256": hashlib.sha256(args.csv.read_bytes()).hexdigest(),
        "rows": len(rows),
        "personas": len(counts),
        "questions_per_persona_min": min(counts.values()),
        "questions_per_persona_max": max(counts.values()),
        "updated_rows": len(updated),
        "updated_forget_prefix_rows": sum(
            r["preference"].startswith("Do not remember") for r in updated
        ),
        "updated_non_forget_prefix_rows": sum(
            not r["preference"].startswith("Do not remember") for r in updated
        ),
        "unique_32k_history_links": len({r["chat_history_32k_link"] for r in rows}),
        "semantic_repetition_measured": False,
    }
    if args.history:
        history = json.loads(args.history.read_text())["chat_history"]
        result["sample_history"] = {
            "sha256": hashlib.sha256(args.history.read_bytes()).hexdigest(),
            "messages": len(history),
            "roles": dict(collections.Counter(m["role"] for m in history)),
            "explicit_forget_user_messages": sum(
                m["role"] == "user" and m["content"].lower().startswith(
                    ("please forget", "forget that")
                ) for m in history
            ),
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
