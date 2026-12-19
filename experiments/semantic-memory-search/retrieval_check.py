"""CPU BM25 evidence diagnostic, NOT answer accuracy or a memory comparison.

Matches store.py's BM25 formula and FIFO/token-ID storage accounting. Builds a
transient index after ingestion; counts no persistent unbudgeted text index.
Options are excluded from retrieval queries in this explicitly separate probe.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

from store import Episode, words


def rank(rows):
    docs = [Counter(words(text)) for _, text in rows]
    df = Counter(term for doc in docs for term in doc)
    avg = sum(sum(doc.values()) for doc in docs) / len(docs) if docs else 1
    index = defaultdict(list)
    for (row, _), doc in zip(rows, docs):
        for term, freq in doc.items():
            index[term].append((row.id, math.log(1 + (len(docs) - df[term] + .5) / (df[term] + .5))
                               * freq * 2.5 / (freq + 1.5 * (.25 + .75 * sum(doc.values()) / (avg or 1)))))
    def search(question, k):
        scores = defaultdict(float)
        for term in set(words(question)):
            for row_id, score in index.get(term, []):
                scores[row_id] += score
        return sorted(scores, key=lambda x: (scores[x], x), reverse=True)[:k]
    return search


def main():
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budgets", default="65536,1048576,0", help="0 = full-history diagnostic")
    parser.add_argument("--read-tokens", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=4)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B",
        revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", local_files_only=True)
    args.output.mkdir(parents=True, exist_ok=False)
    summaries = []
    with (args.output / "retrieval.jsonl").open("w") as log:
        for line in args.data.read_text().splitlines():
            world = json.loads(line)
            if any(q["prefix"] != len(world["episodes"]) for q in world["queries"]):
                raise ValueError("this diagnostic supports end-of-history questions only")
            texts = [e["text"] for e in world["episodes"]]
            tokens = tokenizer(texts, add_special_tokens=False)["input_ids"]
            all_rows = [(Episode(e["id"], ids), text) for e, ids, text in zip(world["episodes"], tokens, texts)]
            sizes = {r.id: r.size() for r, _ in all_rows}
            rendered = {r.id: f"\nEpisode [{r.id}]: {text}\n" for r, text in all_rows}
            for budget in map(int, args.budgets.split(",")):
                if budget < 0:
                    raise ValueError("negative budget")
                start, size = 0, sum(sizes.values())
                while budget and size > budget:
                    size -= sizes[all_rows[start][0].id]
                    start += 1
                rows = all_rows[start:]
                available = {r.id for r, _ in rows}
                search = rank(rows)
                results = []
                for q in world["queries"]:
                    selected, used, evidence = [], 0, ""
                    for rid in search(q.get("retrieval_question", q["question"]), args.top_k):
                        candidate = evidence + rendered[rid]
                        length = len(tokenizer(candidate, add_special_tokens=False)["input_ids"])
                        if length <= args.read_tokens:
                            selected.append(rid)
                            used, evidence = length, candidate
                    gold = set(q["sources"])
                    result = {"question": q["id"], "kind": q["kind"], "budget": budget,
                              "retrieved": selected, "read_tokens": used,
                              "reference_count": len(gold),
                              "reference_recall": len(gold & set(selected)) / len(gold) if gold else None,
                              "reference_available": len(gold & available) / len(gold) if gold else None,
                              "any_reference_hit": bool(gold & set(selected)) if gold else None}
                    results.append(result)
                    log.write(json.dumps(result) + "\n")
                def aggregate(rs):
                    return {key: sum(r[key] for r in rs if r[key] is not None) /
                            max(1, sum(r[key] is not None for r in rs))
                            for key in ("reference_recall", "reference_available", "any_reference_hit")}
                summaries.append({"world": world["id"], "budget": budget, "stored_bytes": size,
                                  "stored_messages": len(rows), "questions": len(results),
                                  **aggregate(results), "by_kind": {
                                      kind: aggregate([r for r in results if r["kind"] == kind])
                                      for kind in sorted({r["kind"] for r in results})}})
                print(json.dumps({k: v for k, v in summaries[-1].items() if k != "by_kind"}), flush=True)
    report = {"diagnostic_only": True, "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "read_tokens": args.read_tokens, "top_k": args.top_k,
              "query_policy": "question without options; not the existing answer-generation runner",
              "note": "reference spans include surrounding context; recall is NOT answer accuracy",
              "results": summaries}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
