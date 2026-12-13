# Compressed content and independent address memory on SQuAD

This pilot implements the next architecture discussed in
[issue #26](https://github.com/Necr0x0Der/memWMLM/issues/26). It tests whether
independent address keys help retrieve compressed content from natural text.

Each token block yields eight 1024-dimensional content vectors and two
256-dimensional search keys. A separate attention pooler creates one question
query from all question tokens. Exact cosine-based scoring and a smooth maximum
over keys select four records. Four learned readers after Qwen blocks 0–3 use
those records to modify answer hidden states. The backbone is frozen. Content
and addresses are stored in bf16, and trainable modules use fp32.

The first benchmark is SQuAD 1.1. Groups of up to eight adjacent paragraphs in
one article provide many facts and multiple questions for a shared memory.
Each paragraph is split independently into token blocks. The writer has no
question input. Memory starts empty for each independent group. Questions have
access to that group's records only. Storage persists for all questions during
evaluation, while sampled training questions recompute their group's memory.

Training combines answer CE with retrieval supervision from the source
paragraph. A gold-paragraph warmup precedes a mixture of gold and predicted
reading. Validation chooses checkpoints. The primary metrics are answer EM/F1,
paragraph hit@1/hit@4, and actual storage bytes relative to bf16 input embeddings.
Controls include full memory, oracle memory, BM25 selection, null and foreign
memory, full-group text and oracle-paragraph text. Full oracle-versus-learned
comparisons diagnose selection; oracle memory-versus-text comparisons probe
compression and reader adaptation together.

The default protocol uses seed 42, 128-token blocks and 10,000 optimizer steps.
These are initial design choices. New keys, query pooler, content representation
and data change together, so this pilot evaluates their combined behavior.
Results require replication across seeds before strong conclusions.

The runbook specifies exact commands, curriculum, split policy, storage precision,
resume semantics and control limitations. Fact swaps, answer-disjoint evaluation,
long-term persistence, updates and graph indexing are pending. This initial
original-text experiment is insufficient for claims of faithful storage under
conflict with model weights. Prior issue #24 results motivate those later checks.

CPU tests cover end-to-end preparation, gradient flow, source isolation, training,
resume and evaluation using tiny random Qwen weights. Full-scale quality and
GPU resource use are measured on the user's GPU machine.
