#!/usr/bin/env python3
"""Issue #16 stage 2, data check D fix: answer targets in the model's own output format.

The first LoRA control (README "Stage 2", data check D) was trained on the gold strings (median two
words, with a leading space after the assistant prefix) and lost 20 points against the untrained
model; its validation accuracy never reached the untrained model's at any checkpoint. The targets
here are full answers of the kind the model produces itself, with content verified by the judge:

  1. the untrained Qwen3-1.7B's own stage-0 full-context answer, when judged correct;
  2. otherwise the Qwen3-4B's stage-0 answer, when judged correct;
  3. otherwise the question is dropped from the answer loss (it stays in the split).

An answer that hit the 256-token generation limit ("finished": false, mostly preference questions)
is kept as a target without the end-of-sequence label, so the model learns its content but is not
taught to stop mid-sentence. Only train-partition questions are used, so nothing from validation or
test enters the targets.
Writes ``train_targets_v1.json`` next to this script.
"""

from __future__ import annotations

import json
from pathlib import Path

from run_generation import sha256
from stage1_common import ROOT, load_jsonl
from stage2_common import SPLIT

RUNS = ROOT / "runs/issue-16"
OUT = Path(__file__).with_name("train_targets_v1.json")


def main() -> None:
    train_ids = json.loads(SPLIT.read_text())["partitions"]["train"]
    sources = {}
    for model in ("Qwen3-1.7B", "Qwen3-4B"):
        gen = {r["question_id"]: r for r in load_jsonl(RUNS / f"gen-{model}-plain.jsonl")}
        lab = {j["question_id"]: bool(j["label"]) for j in load_jsonl(RUNS / f"judgments-{model}-plain.jsonl")}
        sources[model] = (gen, lab)
    targets, counts = {}, {"Qwen3-1.7B": 0, "Qwen3-4B": 0, "dropped": 0, "unfinished_kept": 0}
    for qid in sorted(train_ids):
        chosen = None
        for model, (gen, lab) in sources.items():
            r = gen[qid]
            if lab.get(qid) and r["hypothesis"].strip():
                chosen = (model, r["hypothesis"].strip(), bool(r["finished"]))
                break
        if chosen is None:
            counts["dropped"] += 1
            continue
        counts[chosen[0]] += 1
        counts["unfinished_kept"] += not chosen[2]
        targets[qid] = {"source": chosen[0], "target": chosen[1], "finished": chosen[2]}
    out = {"split": SPLIT.name, "split_sha256": sha256(SPLIT), "partition": "train",
           "inputs": {f"gen-{m}-plain.jsonl": sha256(RUNS / f"gen-{m}-plain.jsonl") for m in sources},
           "rule": "1.7B own answer if judged correct, else 4B answer if judged correct, else dropped; "
                   "unfinished answers kept without the EOS label",
           "counts": counts, "targets": targets}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(counts, "->", OUT.name, sha256(OUT))


if __name__ == "__main__":
    main()
