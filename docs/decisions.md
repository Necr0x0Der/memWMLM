# Architecture decisions

Concise record of decisions that govern experiments in this repository.

## 2026-10-09 — Axial backbone family

Start with dense Qwen3, not Qwen3.5 or later hybrid backbones.

- First end-to-end development backbone: `Qwen/Qwen3-1.7B`.
- First meaningful replication: `Qwen/Qwen3-4B`.
- Rationale: Qwen3 is a conventional dense causal decoder with an easily controlled KV cache and injection points. Qwen3.5's Gated DeltaNet/full-attention hybrid introduces unrelated questions about where and how to insert memory.
- Constraint: memory code consumes/returns hidden states through an axial-model interface; do not hard-code Qwen3 attention implementation throughout the project.

## 2026-10-09 — v0 memory protocol

Use a resettable two-episode meta-learning pair:

```text
source → commit → application
```

- Runtime memory resets before every pair.
- The source is processed by normal causal attention and cannot read memory.
- The application cannot see source tokens; it can only access the committed state through a memory reader.
- Only application loss is supervised.
- Axial model weights are frozen.

This is a writer/reader plumbing sanity check, not evidence of persistent semantic memory.

## 2026-10-09 — v0 memory representation

Begin with a pool of writable embedding-memory segments, not nonlinear experts.

- Writer emits source-derived keys and values.
- Reader uses additional learned query/key/value projections to attend to segments.
- Returned features enter selected upper axial layers through a zero-initialized gated residual path.
- Nonlinear mutable experts are a later substitute behind the same writer/read interface, to be tested on multi-commit interference/composition tasks.

## 2026-10-09 — first task and axial-model control

Use bAbI Tasks v1.2, English 10k Task 1:

```text
tasks_1-20_v1-2/en-10k/qa1_single-supporting-fact_{train,test}.txt
```

First establish frozen Qwen performance with source plus application in ordinary context. Use one fixed bAbI instruction, no-thinking mode, and candidate likelihood over the finite location vocabulary. Do not initially add LoRA or a task-format adapter; that would be a separately declared experiment if the frozen prompt interface proves inadequate.

## 2026-10-12 — Result: pooled embedding-memory reset-pair baseline

The first implementation used a Perceiver-style writer and late residual reader:

```text
source final Qwen states
→ 32 learned write queries attend over all source positions
→ one 512D key/value cell per query
→ application-only reader cross-attends to cells
→ gated residual injection into the final 1–4 Qwen layers
```

- bAbI Task 1 full-context frozen Qwen: about 82% accuracy; application-only: 0%.
- Pooled memory plateau: about 60% training / 55% test accuracy; candidate likelihood slightly exceeded free generation after output formatting/EOS was fixed.
- `null_memory` and `shuffled_memory` were both about 17%, so the learned runtime state is source-specific and necessary, but this does not establish an adequate episodic/world/semantic representation.
- Increasing cell count, memory width, attention-head count, or injection layers did not materially change the plateau; one injection layer was close to four. Training loss remained noisy and did not converge to a near-zero train solution.
- Separate source-side and application-side rank-8 LoRA adapters made optimisation more stable and raised both train and test by only about 2.5 percentage points. This confirms a small interface-adaptation effect but does not solve the bottleneck. Both adapters proved effectively **necessary** rather than optional: the v0 run started with neither LoRA, and without them the model trained only slightly while test accuracy did not improve (see the 2026-10-14 run), even though this interface adaptation does not by itself close the gap to frozen full-context.

Interpretation: the limitation is structural rather than simple capacity. The writer recomputes query-agnostic global summaries; it has no sequential allocation, fact/entity slots, overwrite operation, explicit positional/event trace, or direct cell supervision. The reader also enters late through a new residual channel rather than Qwen's native layerwise attention K/V path.

**Decision:** stop hyperparameter scaling of this pooled-cell branch. Preserve it as a source-specific-channel baseline. Next implement an episodic-attention control that transfers raw source cache/layerwise K/V in Qwen's native attention format across the source/application boundary. This is an episodic-memory control, not the target semantic-memory architecture. Subsequent memory representations remain open for discussion; compression is a possible experiment, not a settled objective.

## 2026-10-13 — First KV control: frozen native continuation

Implement the first, **non-training** control: tokenize the complete full-context prompt once, prefill the native Qwen KV cache through the story, then continue with the question/answer and score candidates using that cache. Compare logits and candidate predictions with a single-pass full-context computation on exactly the same tokens, including position handling. No trainable writer, reader or adapter is involved. This verifies the processing boundary, not a learned memory interface or semantic knowledge acquisition. The later learned-memory experiments also measure task learning; frozen full-context accuracy is not an upper bound on an adapted model.

Alex's full bAbI Task 1 test: frozen `full_context` candidate accuracy 81.9%, native-KV continuation 82.4% across 1,000 examples; 15 predictions differ. These are two candidate-likelihood evaluations, not free-generation versus candidate scoring. A checked disagreement already shows source logits differ between full and short-prefix passes, consistent with numerical/kernel differences, while exact equivalence remains unproven. Treat this as approximate performance parity, not a statistically meaningful KV improvement or a semantic-memory result.

## 2026-10-13 — Learned uncompressed episodic side-path (experimental design)

Next test a separate trainable reader over all source-token per-layer Qwen K/V without pooling or compression. The source is encoded with frozen Qwen and is not present in the application context; the application starts its own positional context and may access source only through gated cross-attention side paths in the last four layers. Train reader plus optional application-side rank-8 LoRA, while keeping Qwen base/source encoder frozen. Measure candidate accuracy on train/test and shuffled/null-memory controls. Alongside it, train a frozen-base full-context rank-8 LoRA task control on the same bAbI task, answer+EOS loss, train examples/optimizer steps and upper q/o projection placement. These are not identical parameter budgets: the side reader has additional parameters and sees a separate source prompt. A result above frozen 82% can reflect task adaptation, not memory quality alone. The exact future representation beyond this episodic upper-bound probe remains open.

## 2026-10-14 — Test early and spaced injection in pooled-cell memory

Alex reports that episodic KV-reader memory reached about 33% after 2,000
single-example steps, then about 55–56% with more intensive training; it is
**not** a 56% result after only 2,000 steps. The task-adapted full-context LoRA
reached about 98% train / 94% test. These are reported runs, not evidence that
the episodic model has converged. Both learned memory variants so far inject
only at late layers. A late-one versus late-four comparison does not test
whether early memory access lets the model combine the question and source.

Add explicit zero-based `injection_indices` to the original *pooled embedding
memory* experiment; retain `injection_layers` as the old last-N default. Keep
the number of reader positions equal for late-four versus spaced-four
(`0,9,18,27` when those layers exist) and possibly early-four; compare with
the same training budget and shuffled/null-memory controls. Hooks add memory
**after** the selected block. A later run will determine whether placement,
as opposed to writer/representation or training, explains the gap.

### Reported spaced-injection ablations (2026-10-14; interpretation open)

Alex trained the pooled-cell model with injection after blocks `[0,9,18,27]`, a larger batch and longer run. With both source- and application-side LoRA, training accuracy reached ~99.99% and test accuracy ~54%. Without LoRA, training improved only slightly versus earlier runs and test did not improve. With application-side rank-8 LoRA, training reached ~77% at the compared step count and test began to decline. Source-only rank-8 LoRA rapidly fit the training set but reached ~52.5% test. The task-adapted ordinary full-context LoRA control previously reached ~98% train / ~94% test. These are user-reported measurements under differing optimization conditions, not a controlled attribution of the gain to an early reader or a proof that the model memorizes examples in weights.

**Naming note (spaced).** The `spaced` label originated here for the widely-apart placement `[0,9,18,27]`, but it stuck after we switched to the consecutive early placement `[0,1,2,3]`. The later `spaced` results — the six-task table below and the `babi_memory_spaced.yaml` config — use `[0,1,2,3]`, not `[0,9,18,27]`; read `[0,9,18,27]` above as the initial, quickly-superseded attempt.

Working hypotheses to distinguish next: source LoRA may make source states easier to write and increase effective task capacity, while the train–test gap may arise from memorizing training patterns instead of a reusable source/question algorithm. Test whether predictions causally depend on the *correct* runtime memory (train and test shuffled/null controls), and probe counterfactual source swaps and novel recombinations of names, facts and questions with a held-out generator split. Compare learning curves and matched budgets before selecting layer placement or regularization as the cause.

## 2026-10-15 — Early-only pooled result and episodic-reader placement test

Alex reports that pooled-cell injection after `[0,1,2,3]` achieved up to **72.3% test**, with memory width 2048; the effect of width was not isolated. More or fewer early injection blocks somewhat reduced test accuracy, but remained better than other tested placements. Spaced `[0,9,18,27]` with LoRA reached nearly 100% train yet only 50–60% test; upper-only injection had not materially exceeded ~60% even on train. Early access appears important **in these runs**. A plausible interpretation is that early-only reading forces more downstream processing of memory, whereas a late injection plus LoRA allows short-circuit fitting; this is not established as a mechanism or a universal constraint. The remaining gap from ~82% frozen full-context could reflect event-order loss in pooled memory or other interface/data effects. Do not spend further effort tuning pooled-memory hyperparameters now.

Next ablation: allow explicit post-block `injection_indices` in the separate episodic source-token K/V reader, retaining last-N defaults and checkpoint compatibility. Test early-four placement with the same source representation and training protocol as the earlier late-four episodic run. This is not native Qwen cache continuation and still trains one example per step. Compare matched exposure budgets and causal source controls before interpreting accuracy differences. Alex reports no improvement from this episodic early-layer variant on GPU.

## 2026-10-20 — Same-task training-volume probe

Alex reports that the best pooled early-layer model can reach exactly 100% train while test is ~72.3%. This is insufficient to establish an architectural test ceiling; he requests an extra 10k Task 1 training questions concatenated to the unchanged original 10k. Use a separately labeled, reproducible *approximate* QA1 generator, not a different reasoning task: same four actors, six places, movement phrases, 15-line episodes, five questions and latest-location support. The public Lua/Torch generator is itself a rewrite that does not exactly reproduce the released v1.2 distribution, cannot run on this host, and has no straightforward fixed seed; the Python generator also is not the unpublished original. Preserve the original test verbatim and label the mixed-source 20k train. Store the generated files and hash/stats manifest in `datasets/qa1-extended-20k/`; report distribution shift and train/test overlaps. Compare the existing architecture at matched settings and explicit numbers of presented examples, without treating a gain or loss from mixed-origin training as clean proof of capacity or insufficiency. Do not change the writer's question-blind protocol.

Alex reports ~77% accuracy on the unchanged published test after training with the mixed 20k train (versus up to 72.3% with 10k). To extend the same volume probe, generate 40k total train with the same seed and generator: original 10k + 30k synthetic, with the previously published 20k as an exact byte prefix. Keep the original test unchanged, store the incremental 20k and provenance under `datasets/qa1-extended-40k/`, and compare against the 20k run with the same model configuration. The increase to 77% is user-reported, not a controlled proof that the architecture will reach 82% at larger sizes.

### 2026-10-20 — 40k run: reported results and handoff

**Correction from Alex:** after training on the mixed 40k train, the model reached **99.7% accuracy on the unchanged published test**, not on train. He stopped before fully completing training; 40k-run train accuracy was not reported. The same reported evaluation gave **16.7% for `shuffled_memory`**. The earlier early-only 10k run could reach exactly 100% train and up to 72.3% published test; the 20k mixed-origin run reached ~77% published test. Thus the 40k result is a strong improvement on this held-out split, but these measurements alone do not disentangle dataset coverage, memorization in trainable weights, and a transferable memory mechanism. The shuffled control shows source-specific runtime state matters for the reported checkpoint, not *how* the learned solution generalizes.

Alex proposes discussing a new dataset in a fresh conversation because this QA1 task may be saturated, while deferring architectural changes to a later stage. This is a proposed direction, not yet a selected dataset or architecture. In the next discussion, use this file plus `topics/llm-alternatives.md` as the starting context; do not confuse the **99.7% 40k-run test** result with train accuracy.

## 2026-10-20 — First QA2 probe (user-reported)

On the original bAbI v1.2 `en-10k/qa2_two-supporting-facts` files, frozen Qwen3-1.7B with the full story and candidate-likelihood scoring reached **49.6% test**. The pooled-memory model trained on the original **10k QA2 train**, using Alex's successful QA1 settings without an intended architecture change, reached **99.4% train / 81.6% test**; Alex stopped the initial training run early. These are not matched frozen-versus-trained capacity controls: the memory writer/reader (and any configured adapters) learned the task, whereas the 49.6% full-context baseline did not. Exact run config, checkpoint step, exposure count and QA2 shuffled/null-memory results have not been recorded here; do not infer them.

QA2 requires linking possession and movement, rather than only looking up a person's latest location, and this 10k result does not saturate its test. A task-adapted full-context LoRA control was subsequently run (below); shuffled/null-memory QA2 controls are not a priority for Alex. More QA2 data remains an open option rather than ruled out.

## 2026-10-20 — QA2 full-context LoRA and QA1+QA2 mixture (user-reported)

Full-context Qwen3-1.7B with trained LoRA on the original QA2 10k scored **69.1% train / 56.1% test**. This implementation adapts q/o projections of the last four blocks, indices `[24,25,26,27]`; the source and question still share native attention. Compared with QA2 pooled early-access memory's **99.4% train / 81.6% test**, the result is consistent with the writer/reader providing useful trainable task capacity, but does not establish that LoRA is intrinsically too small: placement, optimization, parameter count and presented-example budgets are not matched/recorded here.

Alex also trained the pooled-memory model on a combined **original QA1 10k + QA2 10k** dataset. Training was harder but reached **100% train on each task**; test fell to **61% QA1 / 57% QA2** (Alex's corrected task-to-score assignment). Do not confuse this with QA1's synthetic 40k extension. Before attributing this to sequential task learning: `scripts/train_babi_memory.py` loads all examples in a single list and uses `rng.choices(examples, k=batch_size)` at every step; a literal 10k+10k concatenation of valid bAbI files is sampled uniformly with replacement across both tasks, including within a batch. This is not sequential batching. Verify the actual merged file, answer vocabulary, exact config, checkpoint, exposures and per-task evaluation paths before attributing the generalization regression to interference, overfitting or a loader bug. No mixed-training protocol change or data expansion has yet been selected.

## 2026-10-21 — Six-task evaluation and mixed checkpoint (user-reported)

Alex evaluated the pooled-memory variant with post-block injection `[0,1,2,3]` and the same hyperparameters on six original bAbI `en-10k` tasks. In the table, `Spaced` is Alex's label for **separately trained per-task checkpoints**; the placement is early-only, not `[0,9,18,27]`. Entries are train/test accuracy where both were supplied; a lone frozen-Qwen value is test accuracy. `Mixed` is one checkpoint trained across all six tasks; its reported metrics are from a checkpoint **before** a loss spike after 40,000 steps, and are not fully converged.

| Task | Frozen full-context Qwen 1.7B/4B | Per-task memory (`Spaced`, pooled) | Six-task memory (`Mixed`, pooled) | Six-task pos-memory | Six task pos-mem underfit+repro | Six task pos-mem 4096cell+repro |
| --- | --- | --- | --- | --- | --- | --- |
| `qa1_single-supporting-fact` | 0.82 / 0.83 | 1.0 / 0.723 | 0.7733 / 0.572 | 0.995 / 0.549 | 0.956 / 0.915 | 0.999 / 0.984 |
| `qa2_two-supporting-facts` | 0.5 / 0.5 | 0.994 / 0.816 | 0.9181 / 0.718 | 0.997 / 0.572 | 0.906 / 0.669 | 0.998 / 0.824 |
| `qa16_basic-induction` | 0.77 / 0.77 | 1.0 / 0.522 | 0.752 / 0.477 | 0.999 / 0.636 | 0.658 / 0.528 | 0.990 / 0.894 |
| `qa4_two-arg-relations` | 0.34 /  0.6 | 1.0 / 0.994 | 0.989 / 0.979 | 1.0 / 0.981 | 0.807 / 0.780 | 1.0 / 1.0 |
| `qa12_conjunction` | 0.67 / 0.7 | 0.997 / 0.698 | 0.8032 / 0.708 | 0.996 / 0.670 | 0.923 / 0.890 | 1.0 / 0.964 |
| `qa11_basic-coreference` | 0.68 / 0.61 | 1.00 / 0.814 | 0.8697 / 0.759 | 0.999 / 0.713 | 0.987 / 0.972 | 1.0 / 0.994 |

**Table provenance.** `Per-task memory (Spaced)` and `Six-task memory (Mixed)` are historical **pooled-memory** results: the fixed ~32-cell bag with a Perceiver-style writer. They are retained for comparison but are not the current position-aligned memory. The `Spaced` label is Alex's early-only placement name (`[0,1,2,3]` in these rows), not the earlier `[0,9,18,27]` attempt. `Six-task pos-memory`, `Six task pos-mem underfit+repro`, and `Six task pos-mem 4096cell+repro` are position-aligned results.

Against the **1.7B** frozen full-context baseline, per-task memory beats it on **four of six tests** (QA2, QA4, QA12, QA11), but not QA1 or QA16. Against the **4B** baseline, memory clearly wins on QA2, QA4 and QA11; QA12 is approximately tied/slightly lower (0.698 vs 0.70), and QA1/QA16 remain below. Mixed is lower than the corresponding per-task checkpoint on **five of six tests**; QA12 improves slightly (0.698 → 0.708). Mixed is above the 1.7B frozen baseline on QA2, QA4, QA12 and QA11, and below on QA1 and QA16. The QA1 40k synthetic-extension result (99.7% unchanged test) is a *different* per-task training regime from this 10k comparison.

The six-task run learned more slowly; Alex reports a sharp loss increase after 40,000 steps that did not recover, so only a pre-degradation checkpoint was evaluated. This does not yet establish lack of a task-general memory mechanism: joint optimization may be incomplete/unstable, and the evaluation uses a shared prompt that asks for a "location word" even on QA16, whose answer vocabulary contains colors. Check exact mixed data construction, per-task answer vocabularies and evaluation paths, learning-rate/gradient-norm trajectories and checkpoint provenance before attributing the gap to architecture. Alex plans to test training settings; his proposed milestone is a *single* six-task memory checkpoint at least matching frozen full-context Qwen on each test. No architecture change has been selected.

Updata 1: "position-memory" version learns faster. Being trained on one qa1 dataset, it has 1.0 / 0.914 train/test score, which is much better than the initial "bag" memory. On the six-task run, it also (over)fits faster resulting in ~100% accuracy on test. Test scores are comparable to the "bag" memory (with somewhat more uniform results across the tasks, but with more overfittin). This may suppose that the "bag" memory is weaker, and positional information is essential (a bag of memory cells is insufficient), but the architecture itself doesn't automatically learn general memory mechanisms, but rather fits to tasks in these settings.

## 2026-10-21 — Prompt versions for six-task comparison

The **historical six-task table above uses the legacy application instruction, exactly**: `This is a bAbI question-answering task. Answer with exactly one location word from the story. Do not explain your answer.` The source instruction remains `Read and retain the following story for a later question.` The word `location` is mismatched to QA16 (colors). These recorded measurements must retain their prompt provenance and not be silently relabeled after code changes.

The alternative `general_one_word` application instruction is: `This is a bAbI question-answering task. Answer with exactly one word. Do not explain your answer.` It is now the **default for new** frozen full-context Qwen evaluations, memory training, and full-context LoRA training; pass `--prompt-version legacy_location` to reproduce historical frozen evaluations or train a new model under the old instruction. New checkpoints record the prompt version, and memory/LoRA evaluation defaults to the checkpoint's version (old checkpoints without metadata mean `legacy_location`). An explicit conflicting version in evaluation is rejected. A change of instruction creates a **new experiment**: compare frozen full-context and newly trained memory with the same new instruction, same split/scoring protocol, while leaving the old table intact. The original fixed source instruction, tasks and labels are unchanged.

## 2026-10-22 — Completed lower-LR six-task run (user-reported)

Alex completed the six-task pooled-memory training with a lower learning rate, avoiding the earlier irreversible loss spike. Train accuracy reached near 100% across tasks, while test results mostly worsened versus earlier checkpoints; exact per-task test scores, learning rate, checkpoint steps and prompt version for this run were not supplied. This is a train–test overfitting pattern, not evidence that joint-training convergence alone closes the gap. In the separate QA1 volume probe, adding *same-task* examples had raised published-test accuracy nearly to 100%; adding related-task examples in joint training has not helped so far. Alex plans to try reducing capacity. This leaves open whether the writer/reader learns broadly reusable memory semantics, task-specific memory coding, or a trainable aid for Qwen's task-solving computation. A two-arbitrary-prompt inference probe is requested to explore behavior beyond bAbI; it will be exploratory, not a calibrated general-language benchmark.

## 2026-10-31 — From pooled to position-aligned memory, and repro→bAbI transfer

**Why the change.** With the pooled "bag" memory (a fixed pool of ~32 learned cells, Perceiver-style query-agnostic writer), whole-text reproduction trained poorly: train loss stayed high, and ablations showed that increasing the number of cells did not help while increasing the cell width helped only slowly — pointing to the representation, not capacity, as the bottleneck. The same limitation appeared on bAbI: near-100% train accuracy but test well below frozen full-context on the induction/relation tasks, and it (over)fit faster than it generalized. The suspected cause is a bag of global summary cells with no per-position allocation, so it loses the positional/event structure the tasks rely on. Positional information, not merely a compressible bag, appears essential.

**Repro Stage A (whole-text reproduction).** A whole-text *reproduction* task was added to stress the memory on denser, position-rich input (WikiText-103; `datasets/repro/train.jsonl`, 120k windows, avg 149 / max 713 tokens; `datasets/repro/heldout.jsonl`, 3092 windows). Same reset-pair protocol (source → commit → reset → application reproduces), but the target is the whole passage, not one location word. This is where the **position-aligned** memory was adopted: the writer emits **one cell per source position** (`cell[i]` ≈ normalized projection of `source[i]`), so the number of cells equals the source length (`src_len`) and grows with the passage instead of being a fixed pool. Full run report in `runs/repro_stageA/RESULTS.md`.

**Abandoning pooled in bAbI.** The position-aligned writer was carried back to bAbI, replacing the fixed cell pool. Two consequences: (1) the fixed `memory_cells` count became vestigial and was removed — the cell count is now dynamic (`src_len`); (2) batched training right-pads sources, so pad positions had to be masked to keep train and eval memory identical (writer zeroes pad cells and carries a `mask`; reader excludes them via `key_padding_mask`). Single-task qa1 then reached **1.0 train / 0.914 test**; the six-task position-aligned run (table above, `Six-task pos-memory`) is comparable to the pooled bag but overfits faster and is more uniform across tasks.

**repro→bAbI transfer.** bAbI training was then *initialized* from a repro checkpoint (`--init-checkpoint`: weight init only, fresh optimizer, not gradient continuation). Results are the `Six task pos-mem underfit+repro` column. Test accuracy versus the from-scratch position-aligned run: memory/lookup tasks improved (qa1 0.549→0.915, qa11 0.713→0.972, qa12 0.670→0.890, qa2 0.572→0.669), while inference-heavy tasks regressed (qa16 0.636→0.528, qa4 0.981→0.780); integral accuracy is roughly unchanged. Interpretation (open): a repro-trained sidecar writes cleaner per-position memory, but its reader and application-side LoRA were never adapted to QA, so induction/relation tasks that depend on that adaptation pay the price. This is a weight-init transfer, not a mixed-curriculum run — the two protocols differ in prompt/format and task set.

**Repro cell width: 2048 vs 4096 (the capacity finding).** The `underfit+repro` column above used a repro checkpoint trained with **memory width 2048**. That width plateaued: repro train loss did not fall below ~0.2–0.3 even with extended training — not undertraining, but a *capacity* limit of the position-aligned cells for exact whole-text reproduction. On the same setup at **width 4096** the loss fell nearly to zero. The repro eval moved accordingly (`--mode full`): `running_exact` rose from ~0.005 to ~0.2 and `running_mean_chain_len` from ~16 to ~82 tokens. So 2048 was capacity-bound, not step-bound; why exactly 2048 saturates remains open.

**4096 checkpoint → bAbI transfer.** Fine-tuning the 4096 repro checkpoint on the six bAbI tasks (same `--init-checkpoint` weight-init protocol) gave the last table column, `Six task pos-mem 4096cell+repro`, and it is markedly stronger and more uniform than the 2048 `underfit+repro` column: test qa1 0.984, qa4 1.0, qa12 0.964, qa11 0.994, with qa2 (0.824) and qa16 (0.894) the two not-quite-ideal tests. Notably the two inference-heavy tasks that regressed under 2048 recover (qa16 0.528→0.894, qa4 0.780→1.0). The whole point of repro pretraining — a well-filled per-position memory — now pays off downstream.

**Training-character change and interpretation.** With 2048 cells the test score plateaued and even dipped slightly while train loss kept falling toward zero (classic overfitting). With 4096 cells train and test improved *together* nearly to the end. Interpretation (open): once memory capacity is exhausted the model has little choice but to specialize its own (frozen-base, LoRA-adapted) weights for the training set — that lowers train loss but does not raise eval score; with enough capacity it keeps offloading to memory instead, so generalization keeps improving. The memory sidecar is itself large, so driving repro loss near zero is not by itself surprising; the notable facts are (1) repro loss *stuck* at 2048 (it is genuinely hard to indirectly memorize all texts in the weights and steer Qwen to generate them), and (2) a *bigger* memory did not overfit *more* — the model learns to use memory when the opportunity exists and only falls back to its own parameters when capacity is insufficient, without extra test gain. On one hand this is good: memory carries the load instead of the parametric body. On the other, the context is stored largely *without compression*, so how it scales and what the win is versus ordinary full context stay open. The resulting model is substantially stronger than frozen Qwen + task-LoRA (on full context), though this should be checked more carefully on the six tasks and is not fully apples-to-apples (the LoRA control is much smaller).

**Planned next stage (open): Stage B — dense no-reasoning QA.** Stage A here is whole-text reproduction; the intended follow-on, once repro is confirmed, is a *dense no-reasoning QA* stage (a fixed prompt over a memorized corpus, minimal explicit reasoning chain). This is a forward-looking direction carried over from the Stage A run report (`runs/repro_stageA/RESULTS.md`), not yet run, and a change of task format is a new experiment under the same writer/reader memory interface.

## 2026-11-01 — Frozen-base reproduction baseline and Qwen3-4B comparison

A separate no-memory baseline was added: `scripts/evaluate_repro_baseline.py` with `evaluation/repro_baseline.py`. It uses the same source/application rendering as the memory evaluator, with `full_context` placing the passage in ordinary Qwen context and `application_only` omitting it; both `chain` and `full` modes are supported. This fills the missing full-context reference for Stage A.

User-reported full-context chain results on `datasets/repro/heldout.jsonl`:

- **Qwen3-1.7B:** `running_exact` 0.08, `running_mean_chain_len` 21.
- **Qwen3-4B:** `running_exact` 0.06, `running_mean_chain_len` 18.

Interpretation (open): the base model can copy only a short prefix (~20 tokens) and rarely reproduces the whole window exactly; the larger 4B model is not better on this reproduction task. This makes Stage A non-trivial and gives a proper full-context reference. It also reframes the memory result: the 2048 repro memory was around `mean_chain_len` ~16 and exact ~0.005, i.e. not above the 1.7B full-context baseline; the 4096 memory reached `mean_chain_len` ~82 and exact ~0.2, which is a real improvement over base full-context. The Stage A gain is therefore primarily a capacity/representation effect, not merely "the trained model is stronger because it was trained." Exact match should not be the only metric: chain length and teacher-forced likelihood separate storage from greedy-generation stability.

The bAbI table now records both frozen full-context Qwen 1.7B and 4B. Reported values:

| Task | 1.7B | 4B |
|---|---:|---:|
| `qa1_single-supporting-fact` | 0.82 | 0.83 |
| `qa2_two-supporting-facts` | 0.50 | 0.50 |
| `qa16_basic-induction` | 0.77 | 0.77 |
| `qa4_two-arg-relations` | 0.34 | 0.60 |
| `qa12_conjunction` | 0.67 | 0.70 |
| `qa11_basic-coreference` | 0.68 | 0.61 |

This is not a uniform capability gain: only QA4 shows a substantial improvement, QA12 a small improvement, and QA11 a small regression; the other tasks are essentially unchanged. Plausible interpretations (open): 4B adds competence in particular cognitive skills and possibly factual knowledge, rather than general reasoning; a single-task gain may matter for compound activity but does not establish a global size effect. These are single reported evaluations, not matched multi-seed controls, and prompt/scoring provenance should be recorded before drawing a strong conclusion.

**Proposed follow-up (not selected):** a short-answer factual-knowledge quiz across domains (for example MMLU-style broad knowledge, TriviaQA / NaturalQuestions / SimpleQuestions / Wikidata facts) could separate parametric factual knowledge from reasoning. With memory, such a test would probe a *large factual memory* rather than a small episodic context: whether facts stored in rewritable memory can substitute for facts frozen in model weights. This is a different claim from Stage A reproduction and must be declared as its own experiment.

## 2026-11-02 — Selective-reproduction evaluation and repro pause

Selective reproduction (ask for one *full* sentence, mixed with whole-text) was evaluated on `datasets/repro/heldout.jsonl` with `--whole-prob 0.0` (sentence targets only), `--max-new-tokens 128`, `--mode chain`. Reported numbers:

| Model | `running_exact` | `running_mean_chain_len` |
| --- | ---: | ---: |
| Frozen full-context Qwen3-1.7B (baseline) | 0.02 | 2 |
| Memory sidecar (4096 cell width, trained at `whole_prob 0.3`) | 0.42 | 17 |

The memory sidecar clears the no-memory baseline by a wide margin on this single-sentence setting — exact ~0.42 vs ~0.02 (**~21×**) and chain ~17 vs ~2. On **exact match** the gap is much larger than on whole passages (2026-11-01: memory exact ~0.2 / chain ~82 vs baseline exact ~0.08 / chain ~21), but this is largely a **target-length effect**, not evidence that sentences are *easier* for the memory: the memory reproduced *fewer* tokens in absolute terms (chain ~17 vs ~82), and its higher exact (0.2 → 0.42) comes mostly from the shorter targets being reproduced verbatim more often. Selective reproduction is therefore **harder overall** than whole-passage reproduction — for both models — even though the memory still clearly leads the baseline; the per-position addressing helps the memory *locate* a specific sentence rather than making the task itself cheap.

Caveats (open): (1) the sentence targets are shorter than whole passages, so `mean_chain_len` 17 is *relatively* higher (a larger fraction of the target) than the ~82 of the whole-passage eval; absolute chain length is not directly comparable. (2) Exact match depends on the regex sentence split, which fragments quotes/abbreviations (`" … ? "`, `M.O.P.`, `@-@`) into short, sometimes odd pieces. (3) Training was hard: the selective-repro loss dropped initially then **plateaued and varied strongly across batches** — gradients were similarly noisy — and never cleanly converged, so these checkpoints are not fully-converged. selective reproduction proved **harder** than whole-passage reproduction for **both** the baseline and the memory model. The task itself is a weak instrument here: WikiText-103 windows are heterogeneous and cluttered with section headers, editors' notes and markup (`= = Title = =`, `@-@`), which muddies both the target and the split.

**Decision (forward, open): pause repro.** Two options are on the table: (a) stop the reproduction line for now and move to the semantic-memory / quiz direction (the 2026-11-01 follow-up), or (b) keep reproduction but switch from WikiText to *cleaner* texts (pre-processed, header-stripped) that better fit the dense per-position reproduction target. No architecture change is decided; the position-aligned writer/reader, the selective-repro modes added to training/eval/baseline, and the `--init-checkpoint` transfer all stay as-is. The selective-repro eval (`evaluate_repro_memory.py` / `evaluate_repro_baseline.py` with `--sentence-mode random --whole-prob 0.0`) remains the way to score any future repro checkpoint on matched per-position questions.

## 2026-11-16 — Issue #6 (delta-rule memory on TriviaQA): negative for both variants (updated 2026-11-18 with the code review and capacity test, before commit)

Issue: https://github.com/Necr0x0Der/memWMLM/issues/6. Experiment: `experiments/issue-6-delta-rule-memory/` (protocol and dated amendments in its `README.md`, raw log `NOTES.md`, summary `RESULTS.md`). A write-once delta-rule memory over 4,342 TriviaQA passages (183,667 tokens) does not let frozen Qwen3-1.7B answer held-out questions better than closed-book (dev_in 18.2 %), while BM25@1 RAG over the same corpus reaches 52.3 % (+34.2 [+29.3, +39.3]).

- **Variant 1 (existing Qwen W_Q/W_K/W_V):** a small answer-dependent signal exists for 1–4 written passages (shrinking with N) and is gone at 16. At corpus scale the frozen delta read destroys generation (0 %); Hebbian is neutral. Adaptation is required but does not suffice: trained gates and LoRA r8 gains (up to +6.4) are identical with an empty or answer-swapped memory, i.e. plain fine-tuning. Expanding keys with DPFP to D = 512–4096 (4–32× the state) changes nothing at corpus scale (also when D = 4096 is rerun with both fixes below: below closed-book on both models); a small-bank test (after fixing a dropped first token and uncentred expanded queries) shows 32× more key space does not extend the content signal beyond N = 1, though it makes the read far less harmful. So the frozen read itself is limiting; capacity is not ruled out at corpus scale (184k written tokens exceed every tested key size).
- **Variant 2 (new writer W_K/W_V and reader W_Q trained on WikiText cloze, never on TriviaQA):** at d ∈ {512, 1024, 2048, 4096} it learned a content-independent prior (same loss with right or unrelated memory), not retrieval. Pre-declared development fixes (shifted values, small banks, learned S0, input standardisation against the layer-14 massive activation, few-shot format) produced a small content effect for 1–4 stored sentences only; the pre-declared decision rule failed at N = 64, so V2 is reported negative.
- **Qwen3-4B (optional check, criterion fixed before results):** same at corpus scale (closed-book 35.2 %, BM25@1 60.5 %; no frozen, adapted, expanded-key or V2 (d 512–4096) memory beats its answer-swapped memory; LoRA's +1.8 is matched with `S = 0`). Two differences: on small banks the frozen answer-dependent signal is stronger at N = 1 (+10 vs shuffled); a first run also met the criterion at 16 passages, but this did not replicate after the first-token fix, and the read lowers EM from 33.8 to about 5 % at N = 16; and the final V2b configuration passes its WikiText rule but scores 8.4 % on TriviaQA dev_in (closed-book 35.2 %).
- No memory condition ever reproduced a counterfactual (swapped) answer (follow ≤ 0.1 %; 25–32 % with the same passage in context). Gains of every memory condition are equal on dev_in (passage written) and dev_out (not written).

**Decision (forward, open):** do not build on these delta-rule memories as a factual store. Reusable: the exact chunk-parallel delta rule (`memwmlm.memory.delta_rule`), the global-memory protocol with dev_in/dev_out/counterfactual groups, and the right-vs-wrong-memory probe as a cheap positive control for any trained memory interface. Untested: other training objectives (contrastive right-vs-wrong, retrieval pre-training), multi-layer reads, V2b trained at large N.

## 2026-11-26 — Issue #6 follow-up: delta-rule memory works on small banks once the read is trained (revises the 2026-11-16 entry for small memories)

Experiment: `experiments/issue-6-delta-rule-memory/` (`RESULTS.md` "Answer" and "Follow-up: small banks with training"; every step pre-registered as a dated `README.md` amendment, 2026-11-19 → 2026-11-25). Qwen3-1.7B, banks of N TriviaQA passages (1,024 eval questions), one seed. The 2026-11-16 corpus-scale conclusion (4,342 passages) is unchanged.

- **Variant 1 + trained reader:** rank-8 LoRA on q/o, gates and a learned per-token write strength β, trained on TriviaQA-train banks (disjoint from eval); memory written by frozen Qwen. Memory EM 54.1 / 41.4 / 26.5 at N = 1 / 4 / 16 vs 20.2 closed-book with the same LoRA; beats shuffled and answer-swapped memories and a control LoRA trained with unrelated memory (CIs > 0). With 4,096-wide keys it still retrieves at N = 64 but is no better than closed-book there. Swapped memory removes the right answer but is rarely repeated (follow ≤ 4%).
- **Variant 2, step B:** writer = Qwen's own k/v projections + rank-8 LoRA, reader = q/o LoRA, trained on WikiText cloze only. Retrieves at N = 1–64 (memory > shuffled and swapped); 48.5 / 25.0 at N = 1 / 4 vs plain Qwen closed-book 17.1; follows swapped answers (27.6% at N = 1). Its reader lowers closed-book recall to 7.8.
- **Passages in context** beat every memory (LoRA: 67.3 at N = 1, 64.7 at N = 64); memory reaches ~80% of context at N = 1, ~40% at 16.
- Frozen-read sanity checks: storage works (near-lossless with whitened + DPFP keys up to 64 passages); the untrained linear read cannot pick the answer out of a passage.

**Decision (forward, open):** a trained delta-rule read is a working memory for a few passages, not a factual store. Building on it needs: scaling past 16–64 passages, a V2 reader that does not damage closed-book recall, more seeds and Qwen3-4B.

## 2026-12-02 — Issue #6 follow-up: what limits the delta-rule read; slotted memory (adds to the 2026-11-26 entry)

Experiment: `experiments/issue-6-delta-rule-memory/` (`RESULTS.md` "Update 2026-12-02" and the follow-up sections from 2026-11-26; every step pre-registered as a dated `README.md` amendment). Qwen3-1.7B, banks of N TriviaQA passages (1,024 eval questions), one seed. Trained only on SQuAD (no TriviaQA in training, calibration or selection).

- **The read, not the write, limits memory.** A lossless (least-squares) write gives no gain at the primary point (D 4,096, N 1: −1.7 [−4.7, +1.4]) and does not slow the drop with N.
- **A separate reader must start from Qwen's own query.** One with queries learned from scratch (Variant R) learned a content-free prior. One starting from Qwen's query (reader v2) equals a SQuAD-trained LoRA + β control (59.0 / 39.8 / 25.0 / 11.2 at N 1 / 4 / 16 / 64) at N 1–16 and keeps closed-book recall.
- **Slots fix part of the drop with N.** 16 delta-rule slots (same size as one D 4,096 state) with learned routing, plus an empty-slot mask at read, give 57.5 / 45.6 / 32.3 / 21.6. That is better than one state at N 4–64 (+5 to +6, CIs > 0) and above plain Qwen (17.1) at every N. It is the best memory without TriviaQA training. Routing (72–81% right at N ≥ 4) is the main remaining loss there.
- **The gap to context at N 1 (~13 EM) is the linear read.**
  - Order in the keys (key shift) and learned keys (width-4 key network) give no gain; the learned keys overfit SQuAD.
  - A no-training diagnostic over an uncompressed store gives 68.3 for Qwen's own read. Removing positions costs 8.3, and removing key lengths another 10.5. A linear-like kernel loses ~47; a degree-2 polynomial is no better.
  - Qwen keeps an attention sink inside the memory (the passage's first token) that a read must preserve.

**Decision (forward, open):** stop tuning the linear read and the keys. A fixed-size linear state cannot provide the sharp, positional read that context gets. The proposed next design is a two-level memory: learned routing selects the passage, then a small softmax store of that passage's own Qwen keys/values (with positions and the sink) is read by normal attention. To be tested first, without training: how few stored tokens per passage keep most of the 68.3. Reusable: `memwmlm.models.delta_reader` (`QueryReader`, `SlotRouter`, agreement/balance losses) and the `--knn-kernel` sharpness diagnostic.
## 2026-11-25 — Multi-commit versioned-fact probe (branch pushed; PR #17)

A new branch `multicommit-memory` tests whether the position-aligned
memory can answer facts from earlier commits, not only the last commit. This
is a separate synthetic task, not a bAbI or reproduction rerun.

- **Single-entity, three-commit test** (`simple3.pt`, 1500 steps): memory
  accuracy 99.75% on 1,200 held-out examples with unseen entity names;
  `last_commit_only` 50.25% overall and 3.25% on the original-location
  question; `full_context` 86.08%; `null_memory` 16.83%; `no_source` 17.33%;
  counterfactual follow 99.83%, resist 0.0. This supports a narrow, causal
  multi-commit claim for ordered single-entity facts. The task's `previous` and
  `original` facts are in documents 3 and 2, so document 1 is not required; the
  claim is "more than the last document", not full-history reconstruction.
  Memory blocks are concatenated, not overwritten, so update/eviction semantics
  are not tested. The `full_context` baseline is the original Qwen while the
  memory model uses application-side LoRA; the 99.75% vs 86.08% gap is not an
  isolated architecture comparison and needs a matched full-context LoRA baseline.
- **Complex three-person task**: 1,000-step run gave memory 9.0%,
  last-commit-only 9.0%, corrected shuffled 8.93%, full context 60.3%; a 3,000-step lr
  3e-4 run hit `NaN` at step 1600. A lower-LR/source-LoRA/clipped rerun gave
  memory 11.0% versus last-commit-only 8.0% and corrected shuffled 8.67%. This is a boundary result, not a
  refutation of storage.
- **Two-entity probe**: `two.pt` (1500 steps, 400 examples) is undertrained:
  memory 15.25%, last-commit-only 15.0%, corrected shuffled 15.75%, null 16.75%,
  no-source 16.0%, full context 80.0%. `two_long.pt` (3000 steps, 2000 examples)
  reaches memory 53.75% (original 99.75%, current 38.125%, previous 46.375%),
  last-commit-only 26.25%, corrected shuffled 16.25%, full context 81.45%; counterfactual
  follow 55.5%, resist 9.85%. The earlier row-adjacent shuffle values (9.0%, 15.5%,
  47.35%) were invalid and are retained only as historical measurements. This is a partial/boundary result: the current
  reader does not bind two independent entity histories, so the single-entity
  claim must not be extended to multi-entity memory without a new mechanism.

The experiment is committed on branch `multicommit-memory` and pushed to
`origin`; PR #17 is open against `main`. No separate GitHub issue was created.
Datasets are generated locally by
`experiments/multicommit-memory/generate_datasets.py` and are not committed.
Reusable code and documentation are under `experiments/multicommit-memory/`;
checkpoints under `runs/` remain local/ignored.

## 2026-12-02 — Issue #19: concept-sharded delta memory (branch `issue-19-concept-sharded-memory`, builds on PR #15)

Issue: https://github.com/Necr0x0Der/memWMLM/issues/19 (design, amendment 2026-12-02), discussion in #18. Experiment: `experiments/issue-19-concept-sharded-memory/` (`README.md` with the protocol lock, `RESULTS.md`). Qwen3-1.7B frozen, PR #15 Variant 1 per-token-beta reader (retrained; reproduces PR #15's N = 1 / 4 / 16 / 64 numbers within about 1.5 points), TriviaQA fact passages, k = 1 state read.

- One global delta state collapses with corpus size (EM 27.1 / 14.9 / 9.9 / 0.6 / 0.0 at 16 / 64 / 256 / 1,024 / 4,342 passages; closed-book 19.5). Concept-sharded states with concept-key routing keep 43.5 / 40.3 / 37.0 / 33.1 / 29.3. The pre-declared success criteria (beats G, random states, shuffled/gold-ablated and answer-swapped corpora with CIs > 0; retention 0.60 > 0.5 at 64 passages) are met.
- The gain comes from small states, not from concept grouping: random partitions with the same state sizes read through the same gold-gated routing score the same (concept - random grouping: -0.7 to +3.3, CI above 0 in one of five sizes). EM with the gold passage in the read state falls with the number of passages in the state (about 55 for 1, 40 for 2-4, 25-35 for 5-16, 15-20 for 17-64, below 15 for 65 or more).
- Concept routing (spaCy mentions, Qwen layer-9 mention keys) is a separate loss of 10-13 points that does not grow with corpus size, and is worse than BM25 over per-passage states at every size (-7 to -13). Sharing states in concept nodes costs nothing relative to per-passage states under the same routing.
- Memory: 9,677 states of 14.7 MB (142 GB) for 4,342 short passages, about 3 times the raw K/V of those passages (estimate). Not a practical memory in this form.

**Decision (forward, open):** concept addressing over delta states is not shown to help beyond partitioning; the open parts are the keys (learned or KG-linked) and the reader (several states, larger states). Single seed in the lock, three seeds for the main differences; Qwen3-1.7B only.

## 2026-12-03 — Issue #19 closed: concept-sharded delta memory is a diagnostic, not a memory (corrects the interpretation of the 2026-12-02 entry above)

The 2026-12-02 entry for #19 reports the pre-declared success criteria as met. They compared with the global state and the controls but contained no memory budget, so that entry must not be read as support for concept sharding. Verdict and tables: `experiments/issue-19-concept-sharded-memory/RESULTS.md` ("Verdict"); discussion in #18; closing comment in #19.

- **Not supported:** a concept index over delta-rule states keeping small-bank accuracy as the corpus grows. EM 43-54 appears only when each state holds about one passage and the right state is handed to the reader (oracle cells); with real concept-key routing EM falls from 43.5 to 29.3 (16 to 4,342 passages), BM25 over per-passage states is better at every size (7-13 points), and grouping by concept is no better than random grouping of the same sizes. The check against the passage-support labels of PR #15 does not change this (on passages that answer, BM25 is 1-4 points below the ceiling and concept keys 8-19 points below it).
- **Size:** 4,342 passages are 0.78 MB of text. A delta state is 14.7 MB regardless of content, so a state per passage is 64 GB (37 times Qwen3-1.7B at 8 bit) and the concept nodes 142 GB (84 times); raw K/V of all layers is 21.6 GB (13 times). Any per-token memory, and per-passage delta states, is the wrong unit (see #18).
- **Established as a diagnostic:** interference grows with the number of passages in a state (EM about 55 for 1 passage, below 15 for 65 or more, with the gold passage in the read state); routing and the read are separate losses; in this setup the two failure modes of #18 are separable.

**Decision (forward):** do not extend this experiment (more seeds, k > 1, KG keys, other models) and do not use per-node or per-passage delta states as a memory. Follow-ups belong to #18 (trained passage-level writer, index over a position-aligned cell memory) and must state a memory budget in their success criteria.

## 2026-12-07 — Issue #22 (interim): a trained record of a passage is read as a pointer, not as content

Issue: https://github.com/Necr0x0Der/memWMLM/issues/22 (first part of #18: record fidelity with oracle selection, no store, no index). Experiment and tables: `experiments/issue-22-record-fidelity/` (`README.md` with protocol and amendments, `RESULTS.md`). Qwen3-1.7B frozen at read time; ICAE-style writer (LoRA + m memory tokens) → m final hidden states → projector → soft tokens in place of the passage; 1,024 TriviaQA banks-v2 questions; closed-book 16.9, passage in context 70.8.

- Trained on SQuAD (20,000 steps): record EM 20.6 / 26.0 / 44.5 at m = 1 / 4 / 16 (4 / 16 / 64 KB per record), F = 0.07 / 0.17 / 0.51. The proceed threshold (F ≥ 0.6 on all and answerable) is not reached.
- With the answer swapped in the passage, the reader gives the swapped answer in at most 4.4% of questions.
- Trained on TriviaQA-train (disjoint from the test): the same as SQuAD (43.1, −1.5 [−4.8, +1.9]).
- Trained and tested on the same passages: 99.8, but swapped-answer passages still give the original answer (74.4%), never the swapped one. The record then acts as a key to answers in the trained weights.
- The null and shuffled record controls do not separate reading the content from pointing; the swapped-answer passage does.

**Decision (forward, open):** the next step of #18 (storage test) is not taken. First, writer and reader have to be made to use the record's content; this needs a change of architecture or training protocol, to be discussed in #22 / #18. Single seed; Qwen3-1.7B only; no hyperparameter search.

## 2026-12-10 — Issue #12 (Direction C): frozen hidden states as world state, decodable only in a familiar form

Issue: https://github.com/Necr0x0Der/memWMLM/issues/12. Experiments: `experiments/issue-12-hidden-state-probes/` (`RESULTS.md` and the `RESULTS.md` of its sub-experiments). Synthetic spatial situations (rooms, people, left/right), 24 layouts (4 test layouts).

- **Linear probes (frozen Qwen3-1.7B, situation only):** with facts in canonical order the spatial state is decodable (macro 93.0%, exact state 72.1%); with the same facts permuted it is not (48.4% / 9.6%, at the random reference, also with probes trained on permuted inputs).
- **Question-conditioned states:** how readable a relation is depends on the concrete question; a general instruction to prepare the state ("think about who is where") gives no gain over neutral continuations (−0.94 points [−2.88, +0.40]).
- **Source-free pilot (Qwen3-4B, situation vector → 4-slot adapter, source removed):** 55.1% vs 47.6% balanced accuracy for the question alone; all seven answers right in 4 of 96 situations; no swap, null or oracle controls.

**Decision (forward):** the series ends here. Not established: a stable, order-invariant or causally used world state in frozen hidden states. The features look like a trace of the text's surface form from which the state is assembled at question time; the experiments cannot tell this apart from a state that the tested readouts miss. Continued in #20. Closed 2026-12-10 together with #20; the maintainer cites [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (cross-model transfer of a subject-token retrieval key works only at behaviourally found layers, not at the most similar ones) as external support, and no further work to prove the thesis is planned.

## 2026-12-10 — Issue #20 (Direction C): auxiliary state supervision with LoRA does not give a causally used state; protocol did not test the comparison

Issue: https://github.com/Necr0x0Der/memWMLM/issues/20. Experiment and tables: `experiments/issue-20-content-supervision/` (`README.md`, `RESULTS.md`; PR #27). Qwen3-4B frozen, rank-8 q/v LoRA trained on generated stories: LoRA-only (next-token) vs Aux (next-token + decoder of entity states and events from the sentence-end vector after block 31). Seed 0 only; the question prompt was changed after `test_combined` had been inspected, so test numbers are exploratory; general-text NLL not measured.

- **The primary comparison (Aux − LoRA swap effect at block 31) is not interpretable:** with either adapter clean two-choice accuracy on `test_combined` falls from 98.05% (base) to 36.0% / 32.8%, with a strong bias toward one answer letter. The protocol's own condition that clean answers stay interpretable is not met. Measured effect −0.002 [−0.009, +0.005].
- **Base model:** replacing the last story token's vector after block 31 with the counterfactual story's vector changes no answer; after block 17 it shifts the margin toward the donor but flips 20 of 1,961 answers. The story stays in context, so Qwen can read it again at question time.
- **Aux decoder:** exact final state 79.8% (validation) and 91.7% (new names), 0% on the held-out event composition, where the transferred object's room is right in 1 of 1,000 stories (815 times it gives the object's initial room). Decodable for trained compositions, does not generalize to a new one; whether the state is missing or the decoder fails to read it is not separated.

**Decision (forward):** close #20 without further runs. Reusable: the story generator with the world state after each sentence, counterfactual pairs, and held-out name and composition splits. Together with #12: frozen-model probes and adapters do not settle Direction C. *Proposed, not decided:* test its question (an auxiliary content objective vs next-token only) in the from-scratch testbed of #25, measured by the follow rate on swapped content (#24) and on held-out compositions.

## 2026-12-10 — Issue #18 closed: delta-rule memory written per token cannot be a large memory

Issue: https://github.com/Necr0x0Der/memWMLM/issues/18 (discussion; experiments in #6, #19, #22). Its question: how to overcome write interference, the capacity of one associative state and the mismatch between statement keys and question queries.

- **Interference and capacity (#6, #19):** with the gold passage in the read state, EM falls from about 55 (one passage per state) to below 15 (65 or more). Small states remove the loss only if the right state is read.
- **The two failure modes are separable** (the sub-question of #18): routing and the read are separate losses. Grouping by concept was no better than random grouping, and BM25 routed better than keys built on Qwen's representations.
- **Size:** any per-token memory is the wrong unit: 4 KB per token for one hidden vector, 112 KB for K/V of all layers, 14.7 MB per delta state. A memory has to be per passage, per fact or coarser; raw tokens belong in a cold store. Any proposal states a memory budget and is compared with text + BM25 at equal bytes.
- **Not tested:** one matrix holding per-passage records (capacity about the key dimension; needs trained, nearly orthogonal keys, while frozen Qwen keys have an effective rank of about 18). The plan was fidelity → storage → addressing. Fidelity (#22) found a compact record read as a pointer into the weights, so the storage test was not run.
- **Key/query mismatch:** not resolved; whether a trained passage-level writer produces keys that questions match is open.

**Decision (forward):** close #18 and do not use the delta rule as a token-level memory. Per-passage records continue in #24 (a record that carries content); storing them in one matrix waits for such a record.

## 2026-12-11 — Issue #24 closed: with swaps in training, a compact record and a per-token memory both carry swapped content; trained models learn extraction; a gap to text + LoRA remains

Issue: https://github.com/Necr0x0Der/memWMLM/issues/24 (follow-up of #22: a record that carries content, not a pointer). Results: https://github.com/Necr0x0Der/memWMLM/issues/24#issuecomment-7591449290 (text baselines, LoRAs, per-token sidecar) and https://github.com/Necr0x0Der/memWMLM/issues/24#issuecomment-7602834324 (the #22 record on the same mix; corrected summary). Code: `experiments/issue-24-sidecar-comparison/`, `experiments/issue-22-record-fidelity/` (`--mix counterfactual`, `--data counterfactual`). Qwen3-1.7B frozen; counterfactual TriviaQA: each passage has the original, a same-type swap and a nonsense swap (answer categories by Qwen3-4B); eval = the 1,024 banks-v2 passages, swaps never seen in training. Follow = the swapped answer is named. Models trained on the mix see 4 versions of each passage per batch. Single seed.

| eval, 1,024 questions | EM original | follow same type | follow nonsense |
|---|---:|---:|---:|
| text, frozen Qwen | 70.8 | 38.5 | 28.0 |
| text + LoRA r16, 28 layers, mix | 75.8 | 92.9 | 95.1 |
| text + LoRA r8, layers 0–3, mix | 70.8 | 87.6 | 87.7 |
| per-token sidecar, ≈ 1.1 MB per passage, 445 M params, mix | 60.3 | 81.0 | 85.6 |
| #22 record m = 16, 64 KB, 14.85 M params, mix | 45.0 | 73.9 | 81.2 |
| #22 record m = 16, SQuAD only | 44.5 | 4.4 (banks-v2 swaps) | — |

- **The pointer behaviour of #22 came mainly from the training signal:** with swaps in training the same 64 KB record follows unseen swaps and almost never gives the original answer (≤ 0.1%). Architecture matters less: the matched SQuAD-only comparison gave sidecar 24% vs record 4%; on the mix the sidecar leads by 7.0 [3.9, 10.1] and 4.5 [1.9, 7.2] points of follow at 17 times the bytes. On original passages the record is far behind (45 vs 60 EM) and the record holds no reconstructable text.
- **Models trained on the mix learn to extract the inserted answer from the passage rather than to answer the question:** every trained model follows swaps more often than it answers original passages, ordered nonsense ≥ same type > original, while frozen Qwen shows the opposite order. Original-passage EM is also stricter (TriviaQA aliases vs a copied inserted string). Follow shows content use and the absence of answers from the weights but overstates reading quality; original-passage EM has to be read with this in mind.
- **Memory trails text + LoRA, less at equal LoRA size:** against LoRA of the sidecar's shape the sidecar is −6.6 / −2.1 on follow and −10.5 on original EM, the record −13.7 / −6.5 and −25.8.
- More training saturated: the sidecar after 56k steps, the record after about 42k; lr decay, regularisation and seeds not tried.

**Decision (forward):** close #24: a record can carry content when trained for it. Report both follow and original-passage EM for any memory; follow alone is not a measure of reading. Not established: why the record is weak on original passages (a likely reason, untested: the writer does not see the question and nothing marks the fact to be asked, while a swap marks itself); whether a record keeps a passage or one salient span (needs a swap of a fact that is not asked; the dataset has one question per passage); where the remaining gap to text + LoRA comes from. The sidecar is a reference, not a design (#18: per-token memory is the wrong unit).

## 2026-12-20 — Replace the extraction/database detour with a recurrent vector-memory pilot

The user clarified that issue #33's target is internal runtime memory with a
trainable source-to-state-to-reader path, not a JSON extractor followed by a
SQLite fact store or RAG. The extraction-only code and previous retrieval pilot
were removed from `experiments/semantic-memory-search/`; old checkpoints and
local run artifacts were preserved. Extraction scores are not memory results.

The replacement pilot jointly trains a recurrent writer/update, a question-free
fact decoder and question-conditioned readers injected inside frozen Qwen. New
messages enter a persistent fixed-size latent bank; questions, gold entities,
addresses and fact labels never enter the writer. Answer and reconstruction
losses propagate through the bank and earlier writes. An independent episode
record/FIFO variant provides a matched persistent-state-byte control.

Generated bounded worlds supply explicit updates, repeated facts, current-state
labels, group/multi-company/compositional questions, unchanged-fact probes and
counterfactual streams. The episodic archive stores raw messages/tokens and is
not read by memory-only answers. This implements an experimental computation
path, not established semantic organization, selective update quality, learned
source-pointer allocation, compression or natural-language generalization.
Short worlds, a four-relation ontology and shared templates limit the claim.

Local verification is restricted to data/tokenizer checks and tiny random-model
gradient/software tests. No GPU training or model-quality result is claimed.
The English runbook starts with a two-step smoke and a 100-step pilot, then small
validation with null/shuffled/full-context/no-source and counterfactual controls.
Scaling is conditional on inspecting those results; no full benchmark generation
or long training run is automatically scheduled.

## 2026-12-20 — Main recurrent-memory training data and complete-world epochs

The user requested an actual training setup rather than stopping at the small
128-world/100-step smoke. The generator now prepares 10,000 train / 500 validation
/ 500 test worlds with varied sizes, new-entity additions, repeated confirmations,
changes of all four properties, multiple phrasings and group/history/chain/pair
questions. Test has four equal profiles: standard unseen names, reserved
four-update relation orders, 80-96-message histories and reserved wordings.
This is a specific controlled generalization test, not general world modeling.

The main budget is four shuffled world epochs (40,000 steps), rotating through
all four state checkpoints of every world. A two-step smoke remains before it.
Each visit samples QA plus probes and reconstructs the complete current state.
Validation CE uses 32 fixed worlds every 500 steps, not full answer generation.
A most-frequent-answer audit exposed a 93% false-answer shortcut in the initial
expanded Boolean questions; group construction was adjusted before training.
The final train majority fraction for that type is approximately 53%.

Data remains in the single ignored `runs/semantic-memory-search/worlds/data`
directory. Explicit `--replace` regenerates only the four known dataset files;
other files/weights cause refusal. Input/checkpoint manifests reject incompatible
previous data. No GPU training or model-quality result is claimed by this change.
