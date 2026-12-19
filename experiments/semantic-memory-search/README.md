# Supervised extraction and source-linked semantic memory

The active first-stage experiment uses Re-DocRED to train an LLM to extract
entities, their mentions, and relations from text. It sees no downstream question
and no gold entity list. Original tokenized source text is retained as episodic
memory; predicted entities and facts are stored with episode references.

Start with [RUNBOOK.md](RUNBOOK.md): all commands use `.venv/bin/python` and GPU
selection uses `CUDA_VISIBLE_DEVICES`. Training is performed by the user on the
GPU machine. Local work runs data checks and software tests only.

## Active implementation

- `prepare_extraction.py`: validates and converts source splits; records hashes,
  relation vocabulary, annotation quarantine, and overlap removal.
- `extraction_schema.py`: question-free input schema, output validation, custom
  end-to-end precision/recall/F1, and SQLite episode/entity/fact storage.
- `extract.py`: response-only LoRA training of the extractor, validation checkpoint
  selection, frozen-base and trained evaluation, and prediction-to-memory writes.
- `test_extraction.py`: input/target separation, annotation conversion, scoring,
  memory provenance, response-only supervision and adapter gradient checks.

`run.py`, `neural.py`, `store.py`, `search.py`, the synthetic generators and older
retrieval utilities belong to the previous vector-memory pilot. They are retained
for compatibility, but are not the training route for this experiment.

## Input and target

The input contains the fixed relation/type schema and the document's tokenized
sentences. No entity boundaries, entity IDs, title, labels, QA or evidence indices
are supplied. Token positions are ordinary positions in source text, not gold
entity addresses. The model predicts which spans are mentions and which mentions
refer to the same entity.

```json
{
  "entities": [
    {"id": "e0", "type": "PER", "mentions": [{"sentence": 0, "start": 0, "end": 1}]},
    {"id": "e1", "type": "ORG", "mentions": [{"sentence": 0, "start": 3, "end": 4}]}
  ],
  "facts": [{"subject": "e0", "relation": "P108", "object": "e1"}]
}
```

This is an output-format illustration for the tokenized sentence
`["Anna", "works", "at", "Acme", "."]`, not a quoted dataset example.
Sentence/token positions are zero-based; `end` is exclusive. Names are recovered
from predicted spans. Mention positions distinguish different entities with the
same surface name. Dates and numbers use the dataset's entity types.

## Training and evaluation

Qwen3-1.7B is frozen except for LoRA on attention q/k/v/o projections. The adapter
is active in extraction training and inference. There are no learned memory
vectors, record-address supervision or writer/projector objectives here.
Training minimizes cross-entropy on the extraction JSON and EOS only.

Evaluation generates before accessing targets and stores only validated
predictions. Malformed/truncated outputs are counted as failures with zero recall,
not replaced with gold facts. Metrics include exact typed mention spans, exact
entity clusters, strict relations, and relations aligned through unambiguous
shared typed mentions. These are custom end-to-end metrics, not official DocRED
scores that assume supplied gold entities.

The SQLite file has `episodes`, `entities`, `facts`, and `extraction_status`.
Every entity and fact is scoped to its source document. The original source token
arrays and their space/newline-joined rendering are stored even when extraction
fails. No automatic merging across documents or destructive fact updates occur.

## Prepared data and limits

The v2 prepared subset contains 3,019 train documents, 490 validation and 490 test,
with 85,079 / 16,918 / 17,109 facts. One training article overlaps validation by
title and is excluded from training. Another 33/10/10 documents are quarantined
for conflicting entity types or exactly duplicate typed-span clusters. No types
are guessed and no entity clusters are merged. `quarantine.jsonl` preserves their
full source annotations and reasons; the manifest records counts and its hash.
Held-out documents remain reserved against training overlap even if quarantined.

These checks address known defects, not every possible annotation error. Results
apply to the filtered subsets, not the original 500-document evaluation splits.
Old `data-v1` files and checkpoints are incompatible: regenerate into `data-v2`
and train a fresh adapter using the runbook. Do not mix results across versions.

Entity matching across messages, updates, retrieval, and QA comparison against
RAG remain subsequent stages. Successful extraction and database writes do not
establish those capabilities. The current record is maintained in this README and
runbook under the scope of issue #33; no new model-quality result is claimed.

## Local verification

All 15 extraction tests pass, including the end-to-end evaluation/storage path
with controlled model output and a tiny random-model gradient-path check without
an optimizer step. Full train/validation tokenization preflight passes at 8,192
tokens (maximum lengths 5,796 / 5,167). Prepared data and reports are under
`runs/semantic-memory-search/redocred/`. No extraction training or real-model
evaluation has run locally; the GPU instructions remain to be executed by the user.
