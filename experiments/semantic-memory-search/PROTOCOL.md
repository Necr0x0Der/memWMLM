# #33: automatic fact memory versus budgeted BM25

Implementation pilot on branch `experiment/semantic-memory-oracle`. Parent discussion:
https://github.com/Necr0x0Der/memWMLM/issues/33. This is a local experiment record;
no issue comment, new issue, PR or remote branch is published by this implementation.

## Question fixed before model evaluation

Can a frozen Qwen3-1.7B, using automatically extracted entity/relation addresses
and learned vector values, answer current-fact and same-employer questions after
updates better than BM25 over the same observed messages at the same persistent
byte ceiling and evidence-token ceiling? This synthetic pilot tests mechanics,
not general semantic memory or a claim of superiority on real conversations.

Main system: frozen Qwen JSON extraction and question routing (fixed prompts,
greedy decoding), a trainable #22-style writer/projector, an explicitly keyed
current-value table, and a FIFO text-token buffer. Extraction uses only the
current observation, the retained buffer and retained entity aliases. It never
gets future questions, gold values, state, operations or routing labels at eval.
It can copy a retained vector for an explicit relational reference ("joined
Ivan's employer"). Plans/negations must not replace actual facts. Exact identity
is currently a canonical name; entity disambiguation is an empirical failure
mode, not a solved external service. Relations: employer, city, role.

Semantic value = m × Qwen hidden width bf16 scalars. No answer string/value ID
is saved in semantic metadata. Keys, aliases, evidence IDs, write time and
confirmation count are included in byte cost. Episodic text = uint32 token IDs
plus episode ID. Previous values, event-time arithmetic and aggregate counts
are NOT implemented. Repeats recognized as confirm update metadata only.
The writer uses all tokens of a key-labelled observation and its extracted
literal value span, plus learned memory tokens (the existing #22 writer).
The main pilot does not assert that this is the optimal writer layer.

## Data and training

Deterministic generated English streams with disjoint split-specific people,
companies, cities and roles; original/counterfactual twins stay in one split.
Includes direct updates, repeats, plans, aliases, pronouns, copy references,
multi-fact messages, distractors, unknown questions, single-fact questions and
same-employer yes/no questions. Questions occur before and after updates and
after distractors. All conditions see the identical prefixes and questions.
The manifest records hashes and generator seed. This is a new domain-specific
generator; it does not modify the #20 world simulator.

Training uses only train annotations to encode current fact records and answer
single- and two-record questions. Gold routing is teacher supervision during
writer/projector training, not the main inference condition. Both paired worlds
are in the train pool. LoRA is writer-only; the frozen answer model has no
application adapter. CE covers answer + EOS. One question per optimizer update;
questions with no available record cannot send gradients to the interface and
are excluded from optimizer sampling (count logged), but retained in validation
and every evaluation condition. Their abstention behavior is the frozen core's.
sample with replacement, fixed seed, clipped gradients, AdamW. Checkpoints are
selected by mean CE over a fixed validation subset, including step 0. No early
stopping based on test. Default 2,000 steps is a runnable pilot budget, not a
claim of convergence; learning curves and parameter counts must be reported.

The JSON extractor/router is the pretrained frozen Qwen, NOT a trained-on-this-
dataset entity recognizer. Parsing failures are logged and do not silently fall
back to gold labels. Learned extraction fine-tuning is a possible amendment.

## Conditions and budgets

- `combined`: automatic extraction/routing, vector table + FIFO episodes.
- `semantic`: automatic extraction/routing, vector table alone.
- `symbolic`: same automatic parser/router, literal values instead of vectors;
  a simpler representation control, not a gold-value reference.
- `rag`: FIFO budgeted original episodes + BM25; no simulator labels.
- `oracle`: combined vector memory with annotated writes/addresses, DIAGNOSTIC.
- `null`: no records or episodes, same answer model.
- `shuffled`: combined automatic addresses/metadata but values cyclically
  shifted at read across retained rows; episodes disabled. Compare against
  `semantic` with the same allocation when interpreting this control.

Default total capacity 65,536 bytes, combined semantic fraction 0.75, total
evidence budget 256 tokens, BM25 top-k 4. Run all variants and a declared sweep
of capacity (16/64/256 KiB) and combined fractions (0.25/0.5/0.75) on validation
before choosing test settings. Count *all* stored payload and canonical JSON
metadata bytes. BM25 is rebuilt from retained text at query time (no persistent
index); report its compute, not a free unaccounted external archive. These are
logical serialized bytes, not Python process RSS or shared model parameters.
Transient model KV, workspace, logs and outputs are not queryable memory.
Rows use FIFO eviction by last actual write; confirming does not refresh it.
Queries do not rewrite memory. Both budgets are enforced before answering.

Qwen is shared, but RAG has no trained memory interface: trainable capacity and
training compute are unmatched. Report this explicitly; any observed advantage
is an end-to-end system result, NOT an isolated architecture comparison.
No decoder fine-tuning or hidden gold extraction is granted to RAG.

## Metrics and decisions

Primary: fraction of query groups with both a changed answer and its unaffected
companion correct, after update and after delay. Also report EM by question type,
same-employer accuracy, unknown accuracy, complete evidence recall (semantic
provenance and/or actually read episodes), address-set exact match, stale
answers, extraction operation errors, occupancy/evictions, write/read latency,
and prompt/generation tokens for parser, router and answer calls separately.
All outputs retain raw predictions, selected keys and evidence IDs. Coverage is
diagnostic: a correct source ID does not imply a correctly encoded value.

Pilot seed 42. A model-quality conclusion requires seeds 42/43/44, a validation-
selected budget policy frozen before test, and paired bootstrap 95% intervals
over world families (both twins and all questions travel together; 10,000
resamples, seed 42). A candidate gain requires a lower bound above zero on the
primary paired difference versus RAG, no >5 pp degradation of unknown accuracy,
and both byte/read ceilings met. A single seed/smoke run is exploratory only.
Oracle success + automatic failure points to extraction/routing. Oracle failure
requires inspecting content writing/reading before interpreting search quality.
No tuning on test and no automatic escalation to larger training budgets.

## Status

No model-quality result yet. CPU tests and tiny random-model smoke runs establish
software behavior only. Real Qwen training/evaluation requires the GPU runbook.

## 2026-12-19 amendment: universal-memory objective

The user clarified that a fixed employer/city/role task is not the target. Runtime
validation and Qwen prompts now accept observation-derived relation names and an
unbounded-by-count address list; known relation names are passed from retained
metadata to reduce synonymous duplicate addresses. Generation/read/storage budgets
remain finite and logged. Prompt version: `semantic-search-v2-open-relations`.
This changes extraction/routing conditions: do not compare previous prompt scores
as if unchanged. The generator and writer training are still narrow diagnostics.
No claim of universal memory, group traversal or a computable world model follows.
Design of the next experiment awaits clarification of whether state-transition
computation is part of the immediate task, rather than only storage and retrieval
for previously unspecified questions. Do not treat adding group-specific rules
to the existing schema as implementing a universal world model.

## 2026-12-19 clarification: repeated observations, not static paragraph QA

The requested scope is organization of information and links for questions not
known at write time; automatic physical/world-state consequence computation is
not required. The main experiment must contain recurring, paraphrased facts,
genuine changes and unaffected knowledge, and measure storage growth as history
grows. SQuAD is not the selected primary data source: static multi-question
paragraphs do not establish this integration/update claim. Its importer remains
an auxiliary data-format utility; no model training/evaluation on SQuAD was run
in this work. Selecting and auditing a real repeated-observation stream is open.

Implemented software support: domain-independent repeated address reads, dynamic
relation names, decoded-value observations for choosing the next read, iterative
BM25 as an additional baseline, cumulative intermediate+answer evidence budget,
explicit stalled/truncated/error traces, and JSON list scoring. `graph_data.py`
is a synthetic mechanism test with held-out domains/group sizes, not a substitute
for the primary data. No quality result or superiority claim follows from it.
Prompt v3 and auxiliary full-value decoding CE change the protocol relative to
v1/v2. Old checkpoints/scores cannot be described as the new trained experiment.
