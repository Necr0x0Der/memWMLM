# EverMemBench development retrieval diagnostic — 2026-12-19

Scope: one inspected synthetic project, 10,222 messages, 488 questions. No model
training or answer generation. No semantic-memory-versus-RAG result exists yet.

Importer preserves the complete dated stream and asks questions after the whole
history. All references resolve. The inspected topic is development-only; empty
train/test files do not constitute an official split.

Configuration: existing BM25 formula (k1=1.5, b=0.75), top 4 positive-score
messages, whole-message packing within 256 evidence tokens, pinned Qwen3-1.7B
tokenizer. Queries exclude answer choices. Persistent storage counts uint32 token
IDs and episode metadata, matching the runtime FIFO convention. Full history is
an unbounded-storage diagnostic, not a budget-matched competitor. Index is
transient and rebuilt from retained messages.

| Storage cap | Actual bytes | Retained messages | Questions with any reference hit | Mean reference recall |
| --- | ---: | ---: | ---: | ---: |
| 64 KiB FIFO | 65,112 | 193 | 0.82% | 0.064% |
| 1 MiB FIFO | 1,048,426 | 2,983 | 18.65% | 1.241% |
| Complete history | 3,683,439 | 10,222 | 52.05% | 3.045% |

The reference annotations include surrounding conversation, not just minimal
answer evidence. Thus low recall does not establish low answer accuracy. One
reference hit also does not establish a correct answer. The full history result
shows that storage availability alone does not ensure lexical retrieval succeeds.
No conclusion about learned memory superiority follows.

Reproduce using README commands. Artifacts and hashes:
`runs/semantic-memory-search/evermem-retrieval-v2/{summary.json,retrieval.jsonl}`.
v1 is a superseded diagnostic using different episode-label token accounting;
v2 uses the runtime episode rendering and retokenizes the assembled evidence.
The data manifest records source and converted dataset hashes; the diagnostic
summary records data and script hashes.

Validation: 30 pilot/search/import tests passed, including question-independent
input construction, cross-group chronological order, strict reference validation,
and equivalence of diagnostic ranking to runtime BM25. CUDA remains unavailable.
The next substantive step needs question-blind training annotations, an independently
partitioned training corpus and a trained value interface; random tiny checkpoints
must not be used to claim model quality. Determine answer scoring and paired
comparison metrics before model evaluation; the old synthetic joint-pair metric
does not apply to this corpus.
