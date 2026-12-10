# Research directions

This is a map of the **big directions**, not a list of experiments or results.
Individual experiments live inside these directions and should still have their
own issues, controls, and artifacts. Update this file when results change the
picture.

## Starting point: preliminary memory sanity check (not a direction)

The current `memWMLM` work is best read as a preliminary investigation, not as a
finished big direction.

It tested a small, resettable memory around a frozen LLM:

```text
source → writer → memory → reader → application
```

What it showed:

- source can be moved out of the application context, written into memory, and
  read back by the reader;
- with a frozen LLM, the reader must actually feed information into the model's
  input/processing path;
- in that setting, memory should be positionally ordered;
- the resulting memory is not obviously very different from a KV cache in terms
  of what it contains;
- nevertheless, the model can learn to solve specific tasks better, potentially
  better than LoRA, which is not very surprising given the larger capacity;
- when memory capacity is sufficient, the model does not try to memorize the
  training-set content in its own weights; it learns task-specific use of
  memory/context.

This is a sanity check. It establishes that the source → memory → application
channel can work and that positional memory is important. It does **not**
establish general semantic memory, durable memory, or a big architectural claim.

It leads to a fork between two directions below.

## Direction A — Modular skill extension: smaller LLM + learned modules

**Core question:** can a smaller LLM acquire skills at the level of a larger LLM
through modular extensions rather than through a uniformly larger parametric
body?

Possible modules:

- a pool of sidecar memory cells;
- a pool of sidecar experts;
- hierarchical or segmented memory;
- adapters/LoRA or other interface modules;
- combinations of memory and task-specific modules.

The current memory sidecar is an early instance of this direction. The open
question is not only "memory vs LoRA" but **which modular extension gives which
skill**, and whether the extension is reusable across tasks or merely adapts the
model to a particular task.

This direction is about learning/adaptation with gradients or trained side
parameters. It is distinct from Direction B's content storage without gradient
descent.

Open issues:

- what should be a module: memory, expert, adapter, routing/controller?
- how to match parameter and exposure budgets when comparing modules to a larger
  model or to LoRA;
- how to separate task adaptation from reusable skill acquisition;
- whether a module can generalize to novel instances rather than memorize the
  training set.

## Direction B — Internalized knowledge memory: writable memory without gradient descent on content

**Core question:** can knowledge that is absent from the smaller model's weights
but present in the larger model's weights be made **internal** to the model
through writable memory — more internal than RAG — without gradient descent on
the stored content, especially when the content cannot fit in context?

"External" here is only relative to the frozen LLM's weights: the knowledge is
outside those weights, but the target is not an external database or retrieval
tool. It should become internal runtime memory. The goal is therefore
**internalization**, not RAG-like external retrieval.

This direction separates:

- **content storage** — writing facts/episodes into memory;
- **interface/retrieval** — how a writer/reader queries that memory;
- **task adaptation** — whether the model learns to use the stored content.

The content itself is not learned by optimizer steps; it is written once or
updated by explicit operations. The **writing/reading procedure can still be
trainable**: writer/reader projections, routing, and task adaptation may require
gradient training. The DeltaNet variant is one attempt to minimize interface
training, but it does not completely avoid it; the frozen Qwen heads may need
adaptation, and retrieval still needs a learned or calibrated interface.

Initial experiments inside this direction:

- model-size / factual-knowledge comparisons (issue #5): whether 1.7B vs 4B
  gains are concentrated in factual recall rather than uniform reasoning;
- delta-rule / associative memory on TriviaQA (issue #6): write-once KV-like
  associative memory with a minimally trained interface, compared with RAG and
  full-context. *Status (2026-11-16): negative for Qwen3-1.7B and Qwen3-4B
  at a 4,342-passage memory.* Neither Qwen's own heads (frozen, gated, LoRA,
  expanded keys) nor a writer/reader trained on general text made the model
  use written facts. Every gain was adaptation that did not depend on the
  content: equal with an empty or an answer-swapped memory, while BM25@1 RAG gained +34 points. On small banks, 32× more key space did not
  extend the content signal, so the frozen read itself is limiting; open
  are the interface objective and, at corpus scale, capacity (see
  `experiments/issue-6-delta-rule-memory/RESULTS.md`). *Update
  (2026-11-26): on small banks the memory works once the read is trained:
  Qwen's own heads + LoRA and learned per-token β reach 54 / 41 / 27 EM at
  1 / 4 / 16 passages (closed-book 20); a writer/reader on Qwen's heads
  trained only on WikiText retrieves (48.5 at one passage). Still far below
  passages in context, and not useful at 64 passages. Update (2026-12-02):
  trained on SQuAD only, a separate reader that starts from Qwen's own
  query plus 16 routed delta-rule slots reaches 57.5 / 45.6 / 32.3 / 21.6
  EM at 1 / 4 / 16 / 64 passages, above plain Qwen (17.1) at every size.
  The remaining gap to context is the linear read. It lacks the sharp,
  positional selection that softmax attention gives, and Qwen relies on
  an attention sink inside the memory. Next candidate: routing plus a
  small per-passage softmax store (a hybrid);*
- *Status (2026-12-10), #18, #19, #22, #24:* delta-rule memory written per
  token is closed as a large memory: interference grows with the passages in
  one state, and any per-token memory is too large (see `decisions.md`). Open:
  one record per passage. A compact record was read as a pointer into the
  weights (#22); #24 tests what makes a record carry content. Storing such
  records in one matrix has not been tested.
- *Status (2026-12-11), #24 closed:* the pointer behaviour of #22 came mainly
  from the training signal. Trained with swapped facts, a frozen Qwen3-1.7B
  follows unseen swaps through a 64 KB passage record (74 / 81%) and through
  a per-token memory (81 / 86%), almost never answering from the weights.
  Such training teaches extraction from the given passage, so the follow
  rate overstates reading; on original passages the record trails (EM 45 vs
  60, text + LoRA of the same shape 71). With a frozen base it is hard to
  separate the memory's limits from Qwen's limited ability to use a new
  memory after limited training; how to organise such memory at scale is
  still open, so moving to training from scratch (#25) is not yet a settled
  step.
- RAG/full-context baselines with matched corpus, top-k, and prompt.

Important caveats:

- delta-rule state `S` is an associative KV memory, not a structured world state;
- capacity, decay, key collisions, positional binding, and interference;
- contamination and novel-instance leakage;
- matching RAG/full-context baselines and exposure budgets.

This direction is not "train a memory module" in the sense of learning the facts.
It is "write knowledge into internal runtime memory and retrieve it". The
knowledge is not injected by gradient descent, but the interface that writes and
reads it may be trained.

## Direction C — Content representations and computable world models

**Core question:** are LLM hidden states adequate as content/world state, or are
they mainly predictive features that are not suitable for semantic memory?

The critique:

- LLMs do not build descriptions of their input/context;
- they build features/embeddings useful for predicting subsequent tokens;
- these features are discriminative for next-token selection, not necessarily
  representative of the previous context;
- therefore they may be poor as a stable world state and poor as the content of
  semantic memory;
- a real system may need to change the training principle: learn **content
  representations**, not only predictive embeddings. Predictive embeddings do not
  have to be abandoned, but they should not be the only objective.

Related observations:

- `agimaze-predict` added a large state with explicit computational structure and
  improved spatial tasks. That is a hand-designed, fixed 2D workspace, not a
  learned content representation.
- DeltaNet/delta-rule state `S ← αS + βk⊗v` is closer to a working-memory content
  state than an embedding-per-token representation, but it is still a narrow,
  compressed KV/associative memory — not a world or problem state.
- Issue #6 is one data point for the critique: an interface trained on Qwen
  layer-14 hidden states to write and read a delta-rule state learned a
  content-independent prior, not retrieval. Those states are dominated by one
  massive-activation dimension, and the raw keys were nearly collinear (mean
  cosine 0.46). This is consistent with predictive features being poor memory
  keys, but it does not separate representation from objective or training
  budget. *Update (2026-11-26):* a writer/reader built on Qwen's own
  attention heads (LoRA on k/v/q/o, all layers), trained on the same
  WikiText cloze, does retrieve, so the layer-14 interface's failure was
  not caused by the general-text training data alone.
- JEPA predicts in latent space instead of reconstructing the input. A proposed
  extension is a **gated predictive autoencoder**: keep reconstruction loss but
  gate it, so the model learns content state rather than only predictive features.
  This idea is not yet documented or tested in the repository.
- External: [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
  (Hazy Research, 2026-11-25). A rotated subject-token vector transfers factual
  recall between LLMs (median 41% vs 55% self-swap), but only at layers found
  by transfer, not by representational similarity (4.5%); what transfers is a
  retrieval key into the recipient's weights. The authors read it as support
  for PRH; here it is read as support for the critique above.
- *Status (2026-12-10):* the diagnostic part of C is closed (#12, #20, the
  work above): on frozen Qwen a world state is decodable only in a familiar
  form and was not shown to be causally used. Open is the constructive part:
  training content representations that memory can carry (the minimal
  intervention below, not run). See `decisions.md`.

Direction C is connected to A and B:

- A needs a representation that modules can use;
- B needs content representations that can be stored and queried;
- neither is solved by adding capacity alone.

What this direction needs:

- a diagnostic probe: can frozen predictive hidden states be decoded into a
  known world state, and is that information causally usable?
- a minimal intervention: train a small model with an auxiliary content-state
  objective (explicit state reconstruction, structured entity slots, or a gated
  predictive autoencoder) and compare with next-token-only training;
- controls: shuffled/permuted state, null state, counterfactual state, novel
  instances, matched parameter/exposure budgets;
- evaluation of representation quality and downstream use, not only
  reconstruction accuracy.

## Cross-cutting principles

- Keep storage, retrieval, and task adaptation separate.
- Do not claim general semantic memory from a task-specific gain.
- Use `null_memory`, `shuffled_memory`, novel-instance splits, counterfactual
  source/state swaps, and matched exposure budgets where applicable.
- Record prompt and dataset provenance; do not silently relabel historical
  results.
- Frozen backbone is an experimental constraint, not a final architecture.
- Decodability is not the same as causal use.

## Relationship between directions

The preliminary memory work suggests a fork:

1. **A — modular skill extension**: a smaller model learns skills through
   modules/sidecars.
2. **B — internalized knowledge memory**: facts/knowledge are written into
   runtime memory without gradient descent on the content.

Direction C is not a third unrelated branch; it is the representation question
that underlies both. If predictive hidden states are poor content, then both
modular memory and internalized factual memory may be limited by representation,
not only by capacity or retrieval.

The current repository documents the preliminary memory work and fragments of
A, B, and C. It does not yet establish a complete big direction.
