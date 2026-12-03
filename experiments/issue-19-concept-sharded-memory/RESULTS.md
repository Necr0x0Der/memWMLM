# Issue #19: results

Date: 2026-12-02, verdict revised 2026-12-03. Issue: https://github.com/Necr0x0Der/memWMLM/issues/19 (design and
amendment), #18 (discussion), PR #15 (delta-rule memory, merged into this branch as a dependency). Protocol and
the choices fixed before any evaluation run: `README.md`, `choices.json`. Full tables: `analysis_seed0.md`,
`analysis_seeds.md`, `analysis_answerable.md`, `stage0_calibration.json`, `stage0_alignment.json`.

## Verdict

**The hypothesis is not supported, and the experiment is a diagnostic, not a step towards a memory.** The claim
was that splitting the delta-rule memory into concept nodes, reached through a growing concept index, keeps the
small-bank accuracy as the corpus grows.

- With the state that holds the gold passage handed to the reader (oracle cells), small states keep EM at 39-54;
  with real concept-key routing EM falls from 43.5 to 29.3 between 16 and 4,342 passages. One global state falls
  from 27.1 to 0.0.
- Concept routing (spaCy mentions, Qwen mention keys) is worse than BM25 over per-passage states at every size
  (7-13 points), and grouping passages by concept does no better than random grouping of the same sizes. The issue's
  own refutation clause (the concept index adds nothing over text selection) applies.
- **Size makes it moot.** For 0.78 MB of text the layouts need 64 GB (a state per passage, 37 times Qwen3-1.7B at
  8 bit) or 142 GB (concept nodes, 84 times). The pre-declared success criteria (better than the global state,
  random states and the controls; retention above 0.5) were met, but they contained no memory budget, so "met"
  is not support for concept sharding or for per-passage states as a memory. See #18 for why no memory should be
  per-token and why per-passage delta states are the wrong unit.
- What the experiment does establish: interference grows with the number of passages in a state; routing and the
  read are separate losses; in this setup these effects are separable (the sub-question of #18).

The tables and details below are unchanged from the first version of this file; only this verdict, the
interpretation lines marked with the date and the handoff were revised.

Setting: Qwen3-1.7B frozen, PR #15 Variant 1 reader (per-token-beta LoRA, retrained here), TriviaQA fact passages,
exact match (EM), k = 1 state read, 1,024 eval questions (512 for global-v1 dev_in), seed 0 unless stated, paired
bootstrap 95% CIs (10,000 resamples, seed 20261111). Closed-book with the same reader: 19.5 (20.1 on dev_in).

| EM | M = 16 | 64 | 256 | 1,024 | global 4,342 |
|---|---:|---:|---:|---:|---:|
| **G** one global state | 27.1 | 14.9 | 9.9 | 0.6 | 0.0 |
| **C.K** concept nodes, concept-key routing | 43.5 | 40.3 | 37.0 | 33.1 | 29.3 |
| **P.K** one state per passage, concept-key routing | 43.3 | 40.8 | 37.0 | 34.0 | 28.1 |
| **P.T** one state per passage, BM25 routing | 50.8 | 49.7 | 47.8 | 45.3 | 42.6 |
| C.T concept nodes, BM25 routing | 50.7 | 49.6 | 47.3 | 44.6 | 40.6 |
| C.OK / R.OK gold-gated concept routing, concept / random nodes | 53.3 / 53.5 | 52.1 / 52.7 | 49.4 / 48.4 | 46.1 / 43.2 | 42.4 / 39.1 |
| P.O the gold passage's own state (ceiling) | 54.0 | 54.0 | 54.0 | 54.0 | 54.5 |
| C.Z / P.Z random states | 18.3 / 19.6 | 16.8 / 17.9 | 16.6 / 17.9 | 16.7 / 17.2 | 18.2 / 18.9 |

Cells and variants are defined in `README.md`. M = number of passages in the corpus a question is asked against
(banks of consecutive eval questions); global = the 4,342-passage corpus of PR #15 (dev_in questions).

## Pre-declared success criteria (README "Protocol lock"; met, but without a memory budget)

| criterion | M = 64 | global dev_in |
|---|---|---|
| C.K - G, CI > 0 | +25.4 [+22.4, +28.4] | +29.3 [+25.4, +33.2] |
| C.K - C.Z (random states), CI > 0 | +23.5 [+20.6, +26.5] | +11.1 [+7.4, +14.8] |
| C.K vs shuffled corpus (M) / gold-ablated corpus (global) | +24.0 [+21.1, +26.9] | +12.3 [+9.0, +15.6] |
| C.K vs answer-swapped corpus | +23.2 [+20.5, +26.0] | +11.1 [+8.0, +14.5] |
| retention rho = (EM - CB) / (P.O - CB) > 0.5 | 0.60 | 0.27 (not part of the criterion) |

At global scale no unrelated corpus of the same size exists, so the "shuffled" control was replaced by a paired
**gold-ablated** control (same dev_in questions, corpus without their own passages); this variant was added after
the first results (see README "Post-lock additions"). The swapped answer is followed in at most 2.9% of
questions in any cell (PR #15 saw the same: the reader does not repeat swapped answers).

## What drives the gain (decomposition, seed 0; EM points [95% CI])

| difference | M = 16 | 64 | 256 | 1,024 | global |
|---|---|---|---|---|---|
| R.OK - G (random small states + gold-gated routing vs one state) | +26.4 [+23.4, +29.3] | +37.8 [+34.7, +40.9] | +38.6 [+35.4, +41.7] | +42.6 [+39.6, +45.6] | +39.1 [+35.0, +43.4] |
| C.OK - R.OK (concept grouping vs random grouping) | -0.2 [-1.0, +0.6] | -0.7 [-2.1, +0.7] | +1.0 [-0.9, +2.7] | +2.9 [+0.5, +5.4] | +3.3 [-0.6, +7.0] |
| P.O - C.OK (interference left in the states concept routing reads) | +0.7 [+0.2, +1.3] | +2.0 [+1.2, +2.8] | +4.6 [+3.2, +6.1] | +7.9 [+6.1, +9.8] | +12.1 [+8.8, +15.6] |
| C.K - C.OK (routing gap, concept keys) | -9.9 [-11.7, -8.0] | -11.7 [-13.8, -9.7] | -12.4 [-14.5, -10.4] | -13.0 [-15.2, -10.8] | -13.1 [-16.4, -9.8] |
| C.K - P.T (concept index vs BM25 passages) | -7.3 [-9.2, -5.5] | -9.4 [-11.6, -7.2] | -10.7 [-13.1, -8.5] | -12.2 [-14.6, -9.7] | -13.3 [-17.2, -9.6] |
| P.K - C.K (no sharing vs concept nodes, same routing) | -0.2 [-1.3, +0.9] | +0.5 [-0.8, +1.8] | +0.0 [-1.6, +1.6] | +0.9 [-1.0, +2.7] | -1.2 [-3.9, +1.6] |

1. **Partition into small states removes the collapse of the global state, provided the right state is read.** The
   cells R.OK, C.OK and P.O are given the state that holds the gold passage (an oracle: the routing is told where it
   is). They stay at 53-54 EM for 16 passages; at 4,342 passages the one-passage state still gives 54.5, while the
   shared concept and random states give 42.4 and 39.1 (hub states grow large). With real routing the same layouts
   give 43.5 -> 29.3 (C.K, concept keys) and 50.8 -> 42.6 (P.T, BM25) from 16 to 4,342 passages. One global state
   falls from 27.1 to 0.0 as the corpus grows.
2. **Concept grouping adds little over random grouping.** C.OK - R.OK is within +-1 at M <= 256 and +2.9 / +3.3 at
   M = 1,024 / global (CI excludes 0 only at 1,024; seeds 1 and 2 give +1.5 / +2.6 and +2.1 / +4.9). The C.O and R.O
   cells (oracle: smallest state holding the gold passage) are almost identical to P.O because that state is nearly
   always a singleton; they are reported but are not evidence about shared states. C.OK / R.OK (concept routing
   restricted to states that hold the gold passage) are the informative pair.
3. **Interference inside shared states is real and grows with state size.** Among reads whose state contains the
   gold passage, EM falls with the number of passages in the state (gold-gated routing, passages per state):

   | passages in state | 1 | 2-4 | 5-16 | 17-64 | >= 65 |
   |---|---|---|---|---|---|
   | M = 1,024, C.OK | 54.3 (n=667) | 41.9 (179) | 26.7 (86) | 14.9 (47) | 11.1 (45) |
   | M = 1,024, R.OK | 51.4 (574) | 41.3 (179) | 35.7 (126) | 20.4 (93) | 17.3 (52) |
   | global, C.OK | 57.4 (237) | 40.4 (99) | 35.5 (76) | 20.4 (54) | 6.5 (46) |
   | global, R.OK | 55.7 (194) | 46.1 (102) | 35.6 (73) | 19.7 (76) | 6.0 (67) |

   The buckets are not randomised (questions are assigned by routing), and the reader was trained on states of
   <= 16 passages. The concept and random layouts show similar curves at equal size.
4. **Routing is a separate loss of 10-13 points that does not grow with corpus size** (C.K - C.OK), while the
   loss against the ceiling grows (C.K - P.O: -10.5, -13.7, -17.0, -20.9, -25.2). The gold passage is in the read
   state for 73 / 67 / 61 / 55 / 44% of questions (C.K) against 91 / 87 / 82 / 76 / 64% for BM25 (P.T).
5. **Concept routing is worse than BM25 at every size** (C.K - P.T from -7.3 to -13.3) and no better than routing
   to per-passage states with the same keys (P.K - C.K within +-1.6). The reading of "concept index shows no
   advantage over text selection on this benchmark" is therefore the one the data supports. Passage selection in
   banks-v2 maximises overlap with the question, which favours BM25 (PR #15 documents the effect; the question-blind
   `first` selection was not built here).

## Stage 0 (calibration corpus of 1,024 passages)

BM25 passage recall@1 / 2 / 4: 0.78 / 0.84 / 0.89; random 0.001 / 0.002 / 0.004. Concept routing at the chosen
setting (layer 9, z-scored keys, tau 0.5): recall@1 / 2 / 4 = 0.56 / 0.63 / 0.67 with coverage 6.7 / 13.3 / 25.1
passages (enrichment over equal-coverage random: 86 / 49 / 27); questions with a named mention 0.67 and questions without one (fallback mention or none)
0.34 at k = 2. The layout has 3,044 nodes for 1,024 passages (2,646 singletons, p90 size 2, max 63; replication 4.3
states per passage; surface purity 0.93). Alignment of statement and question keys (question mention vs the nearest
corpus mention, 1,094 question mentions with a same-surface mention in the corpus): the nearest mention has the
same surface for 78% (layer 9 z-scored; 90% at layer 6, 62-73% at layers 15-21), and the mean cosine to the best
same-surface mention is 0.70 against 0.0 for random pairs. Un-scaled (centred only) keys collapse into a few giant
nodes because of Qwen's large shared activation components (layer 9: 84 nodes, max 937). The keys of a mention
encoded alone (no context) were worse at the best setting (recall@2 0.557 at coverage 11.5 vs 0.632 at 13.3), so
context helps; exact-surface linking reaches recall 0.45 over all questions (64% have a question mention whose surface occurs in the corpus).
Exact mention strings explain much of the key agreement, so these keys are closer to surface identity than to
concepts: the extractor and keys, not the concept-sharding idea, limit routing here.

Calibration QA for k (C.K, M = 1,024): EM 35.8 / 35.4 / 30.7 at k = 1 / 2 / 4 (closed-book 22.3); k = 1 was used.
With k = 1 the composition rule (mean of the k reads) is not exercised, and Phase D (interface adaptation to
multi-state reads) was not run.

## Controls and costs

- **Shuffled corpus** (unrelated calibration passages, same corpus size): C.K - shuffled = +26.7 / +24.0 / +17.9 at
  M = 16 / 64 / 1,024, all CIs > 0; the K-routed random-content layout R.K and random routing C.Z / P.Z are at
  closed-book level (16-20 EM). The read of a wrong state is not free: on dev_out questions (gold not written) C.K
  scores 14.6 vs 18.9 closed-book (-4.3 [-7.4, -1.2]).
- **Answer-swapped corpus:** memory - swapped ranges from +37.6 (P.O, M = 64) to +10.0 (P.K, global); the swapped
  answer is followed in at most 2.9% of questions.
- **Memory:** a delta state of Qwen3-1.7B is 28 x 8 x 128 x 128 fp32 = 14.7 MB regardless of content. Global corpus:
  G 14.7 MB total; P 4,342 states = 64 GB; C 9,677 states = 142 GB (replication 4.3; median size 1, p90 2, max 255). For these
  short passages (43 tokens on average) the raw K/V of a passage would be about 5.0 MB in bf16 (estimate from the
  dimensions, not measured), so the per-passage delta state is about 3 times larger than uncompressed K/V. Sharding
  in this form buys retrieval quality, not memory efficiency.

## Seeds (reader retrained, layouts and random choices redrawn; `analysis_seeds.md`)

Seeds 0 / 1 / 2, same locked choices. Absolute levels move by up to 4 points with the reader seed (P.O at M = 64:
54.0 / 49.8 / 50.3), the differences move by 1-3 points:

| difference (mean of 3 seeds) | M = 64 | M = 1,024 | global |
|---|---|---|---|
| C.K - G | +21.7 | +31.5 | +28.8 |
| R.OK - G | +32.7 | +41.3 | +37.5 |
| C.OK - R.OK | +0.3 | +2.3 | +3.5 |
| P.O - C.OK | +1.4 | +7.6 | +11.8 |
| C.K - C.OK | -11.2 | -12.1 | -12.2 |
| C.K - P.T | -8.9 | -12.5 | -12.6 |
| P.K - C.K | +0.2 | -0.3 | -1.6 |

## What this supports and does not support

Supported (this setup, Qwen3-1.7B, TriviaQA passages, one reader recipe, k = 1):
- Splitting a corpus into small delta states keeps much of the small-bank level at corpus sizes where one global
  state collapses, but the level depends on reading the right state: with the right state given (oracle) 39-54 EM,
  with real routing 29-43 EM at 4,342 passages (concept keys 29.3, BM25 42.6); the gain is content-specific.
- The two effects raised in #18 behave separably here: state-size-dependent interference (point 3) and a roughly
  constant routing loss (point 4). Partitioning removes the first; it does not touch the second. This is a statement
  about this experiment, not a proof that the two are independent causes.

Not supported:
- That grouping by concept helps beyond partitioning: C.OK - R.OK is small and CI-positive in one of five sizes.
- That Qwen mention keys with this extractor are a competitive index: BM25 over passages is better at every size.
- Anything about learned keys, multi-state reads (k > 1), other extractors or KG linking, Qwen3-4B, question-blind
  passage selection, or scale beyond 4,342 passages.

## Caveats

- Cells C.OK / R.OK and the gold-ablated variant were added after the first memory results (M = 16) were seen; they
  do not change any locked choice. All other cells and variants were planned in the amendment.
- One extractor (spaCy `en_core_web_sm`), one key construction (layer 9, z-scored), tau and k chosen on the
  calibration split. Hubs (nodes up to 255 passages) are out of the reader's training range (<= 16 passages).
- The M = 16 ... 1,024 sizes use the same 1,024 eval questions (paired across sizes, not independent).
- States are written in bf16-forward batches of up to 64 passages; batch composition changes the written state by
  ~4% of the largest entry (README). Seeds 1 and 2 did not re-run Z cells, the shuffled / swapped / ablated variants,
  or M = 16 / 256.
- Runs were made at commit `0c8968a` plus the uncommitted edits listed in the README (run_qa.py cells / variants,
  analysis scripts); the committed code contains them. Per-question predictions are local (`runs/`, ignored).

## Passages that contain the answer but do not answer (check added 2026-12-03)

PR #15 labelled every banks-v2 eval passage by whether it answers its question on its own (yes 573, partial 272, no
179; `experiments/issue-6-delta-rule-memory/data/passage_support.jsonl`). Oracle cells count a hit whenever the gold
passage is in the state, also for the "no" passages. `answerable.py` splits the results (`analysis_answerable.md`);
EM, seed 0:

| subset (n) | closed-book | P.O (ceiling) | P.T (BM25) | C.K (concept keys) |
|---|---:|---:|---:|---:|
| M = 64, passage answers (573) | 20.9 | 55.5 | 54.6 | 47.6 |
| M = 64, does not answer (179) | 18.4 | 48.6 | 36.3 | 28.5 |
| M = 1,024, passage answers (573) | 20.9 | 55.5 | 52.7 | 40.3 |
| global, passage answers (284) | 22.2 | 54.9 | 50.7 | 35.9 |

The ceiling is little affected (the reader extracts an answer string that is in the passage), and the ordering
BM25 > concept keys holds on the answering passages: BM25 gets close to the ceiling (1-4 points below), concept keys lose 8-19 points (M = 64 to global).

## Relation to the PR #15 update of 2026-12-02

After the runs above, PR #15 added a slotted memory with learned routing, a second reader, and diagnostics (see its
`RESULTS.md` "Update 2026-12-02" and `docs/decisions.md`). That work reports the same two limits from another angle:
a lossless write does not help, and routing to the right slot/passage is the main remaining loss. This experiment
adds corpus-size curves for the state-size interference and for concept versus text routing on a fixed reader. The
two use different readers (SQuAD-trained reader v2 and slots there; the PR #15 TriviaQA LoRA reader here), so their
absolute numbers are not comparable. Merging PR #15 at `9ce1d82` into this branch left the outputs of the cells
G, C.K and P.O at M = 16 unchanged (1,024 of 1,024 predictions identical on rerun).

## Handoff

- Do not build on: delta-rule states per concept node or per passage as a memory (37-84 times the model for 0.78 MB
  of text), and do not read the oracle cells (C.O, C.OK, R.O, R.OK, P.O) as memory performance: they are given the
  right state.
- Reusable: `concept_index.py` (index, layouts, routing, gated routing, bootstrap), `shard_writer.py` (streaming
  state writer, tested against one-shot `build_state`), the cell/variant harness in `run_qa.py`, the gold-gated
  routing control, per-cell byte reporting in `layouts.jsonl` / `analysis_seed0.md`, and `answerable.py`.
- Open and not tested here, to be handled in follow-ups of #18 if at all: learned or KG-linked keys, a trained
  passage-level writer (one record per passage), an index or router over a position-aligned cell memory, multi-state
  reads (k > 1), Qwen3-4B, question-blind passage selection. Any successor should carry a memory budget in its
  success criteria (bytes per passage against text plus BM25 at about 180 bytes per passage).
