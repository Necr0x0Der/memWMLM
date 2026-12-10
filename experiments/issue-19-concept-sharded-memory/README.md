# Issue #19: concept-sharded delta memory

Issue: https://github.com/Necr0x0Der/memWMLM/issues/19 (design and the 2026-12-02 amendment, which supersedes
parts of the original text). Context: #18 (interference / key-query mismatch), PR #15 (delta-rule memory,
issue #6). This folder is the experiment record; results go to `RESULTS.md`.

Branch `issue-19-concept-sharded-memory` contains PR #15 (merged in as a dependency) plus:

| path | content |
|---|---|
| `src/memwmlm/memory/concept_index.py` | online concept clustering (`build_index`), layouts G / C / R / P, routing, paired bootstrap |
| `src/memwmlm/models/shard_writer.py` | streaming delta-rule writer for one state (equals one-shot `build_state`; tested) |
| `tests/test_concept_index.py`, `tests/test_shard_writer.py` | unit tests (no GPU, no data) |
| `mentions.py` | spaCy mentions of all passages, answer-swapped passages and questions |
| `mention_keys.py` | Qwen hidden states at mention ends (6 layers) + isolated-surface keys |
| `stage0.py` | Stage 0 on the calibration corpus: node recall / coverage / enrichment, layout statistics, key alignment |
| `select_k.py` | k from calibration QA, writes `choices.json` |
| `run_qa.py` | QA for every layout x routing cell and variant |
| `analyze.py` | tables with paired bootstrap CIs |

## Design (as amended)

Layouts decide which passages share a delta-rule state: **G** one state, **C** concept nodes (a passage is
written into every node it mentions), **R** random partition with C's node sizes and passage degrees, **P**
one state per passage. Routing decides which states a question reads: **O** oracle (the k smallest states
holding the gold passage; for P the gold passage), **K** concept keys, **T** BM25, **Z** random. A question
reads the **mean** of its k states (equal to the mean of the k reads, because the read is linear in the
state). Cells: G, C.O, C.K, C.T, C.Z, R.O, R.K, P.O, P.K, P.T, P.Z. Variants: `memory`, `shuffled`
(unrelated calibration passages, same corpus size), `counterfactual` (every passage answer-swapped).

Concept index: mentions are spaCy named entities (no numeric labels; dates only with a year) and
proper-noun chunks; question without any such mention fall back to common-noun chunks (marked `fallback`,
`named = false`). Key of a mention = Qwen3-1.7B hidden state at the mention's last token (passage or
question encoded alone, sink token first), per-dimension z-scored with calibration-passage mention statistics and
L2-normalised. A mention joins the nearest node if the cosine is at least `tau`, otherwise opens a node; the
node key is the normalised mean of its mentions. Passages without a mention get a singleton node keyed by
their last-token state.

Reader: the PR #15 Variant 1 per-token-beta LoRA recipe (`train_lora_banks.py --learn-beta token --lr-beta
1e-4 --control none`), **retrained here** because the PR's checkpoint is not in the repository. Frozen Qwen
writes every state.

## Reproduction

```bash
export PYTHONPATH=src
# data: artifacts/triviaqa/triviaqa-rc (archive, see issue-5 RUNBOOK), then
python3 experiments/issue-6-delta-rule-memory/prepare_banks.py --output runs/delta-rule/banks-v2
python3 experiments/issue-6-delta-rule-memory/prepare_global.py --output runs/delta-rule/global-v1
python3 experiments/issue-6-delta-rule-memory/train_lora_banks.py --learn-beta token --lr-beta 1e-4 \
  --control none --output runs/delta-rule/lora-banks/1.7b/lora-tbeta-none.pt
E=experiments/issue-19-concept-sharded-memory
python3 $E/mentions.py && python3 $E/mention_keys.py
python3 $E/stage0.py                      # calibration only
python3 $E/stage0.py --source isolated --output runs/concept-sharded/stage0_calibration_isolated.json
for k in 1 2 4; do python3 $E/run_qa.py --lora <reader.pt> --layer 9 --norm zscore --tau 0.5 --k $k \
  --split calibration --sizes 1024 --cells C.K --closed-book --output-dir runs/concept-sharded/calib-k$k; done
python3 $E/select_k.py --stage0 runs/concept-sharded/stage0_calibration.json --runs 1=... 2=... 4=... --output $E/choices.json
# evaluation (after the lock below)
python3 $E/run_qa.py --lora <reader.pt> --layer 9 --norm zscore --tau 0.5 --k 1 --closed-book \
  --sizes 16,64,256,1024 --global-corpus --variants memory,shuffled,counterfactual --output-dir runs/concept-sharded/eval
python3 $E/analyze.py --results-dir runs/concept-sharded/eval
```

## Protocol lock (written before any evaluation run; `choices.json`)

Chosen on the **calibration** split only (1,024 train questions of banks-v2 `calibration.jsonl`, never used
for reader training):

- Stage 0 rule: maximise recall@2 subject to a mean coverage <= 32 passages among all
  (layer in {6, 9, 12, 15, 18, 21}) x (norm in {center, zscore}) x (tau in {0.3 ... 0.95}); chosen
  **layer 9, zscore, tau 0.5** (recall@2 0.632, coverage 13.3 passages, 3,044 nodes for 1,024 passages).
- k: calibration QA of C.K at M = 1,024 gave EM 35.8 / 35.4 / 30.7 at k = 1 / 2 / 4 (closed-book with the same
  reader 22.3); chosen **k = 1**.
- Corpus sizes M in {16, 64, 256, 1024} (banks of consecutive banks-v2 eval questions) and the global-v1
  corpus (4,342 passages; asked: dev_in = gold passage written, dev_out = not written).
- Success criteria: C.K beats G, C.Z, and its shuffled and counterfactual corpus with paired 95% CIs > 0 at
  M = 64 and on global-v1 (dev_in), **and** retention rho = (EM - closed-book) / (P.O - closed-book) > 0.5 at
  M = 64. Primary metric: exact match; seed 0 (single seed). Seeds 1 and 2 only if the primary result is
  positive.
- The test set did not influence tuning. The isolated-surface key arm exists only as a Stage 0 diagnostic.

## Deviations from the issue text and the amendment

- The reader was retrained locally. Check against PR #15 (`run_banks.py`, eval split): closed-book 19.6 (PR 20.2);
  memory N = 1 / 4 / 16 / 64: 53.9 / 42.9 / 27.2 / 14.9 (PR 54.1 / 41.4 / 26.5 / 15.9); shuffled memory 18.0 / 16.8 /
  15.7 / 14.5.
- BM25 text routing uses the question text only and passages as indexed documents (`rank_bm25`, answer-normalised
  tokens, as in `run_banks.py`).
- Passage selection in banks-v2 (`overlap`) favours BM25 (see PR #15); a question-blind selection (`first`) was not
  built here.
- States are written in batches of up to 64 passages in bf16; the batch composition changes the written state by a
  small numerical amount (max |diff| ~4% of the largest entry between batch sizes 1, 5 and 64 in a check; identical
  for identical batching). This is noise of the base pipeline, not specific to sharding.

## Post-lock additions (declared; no locked choice changed)

- Cells **C.OK / R.OK** (concept routing restricted to the states that hold the gold passage) were added after the
  memory-variant results at M = 16 showed that the oracle cells C.O / R.O pick the smallest state holding the gold
  passage, which is nearly always a singleton, so they equal P.O and say nothing about shared states.
- Variant **ablated** (global only: dev_in questions against the corpus without their own passages) replaces the
  shuffled corpus, which does not exist at 4,342 passages.
- `meta-*.json` names carry the variants; `seeds.py` and `analysis_*.md` were added.
- Seeds 1 and 2 (reader retrained with `--seed`, `run_qa.py --seed`) ran the memory variant for sizes 64, 1,024 and
  global with cells G, C.O, C.OK, C.K, C.T, R.O, R.OK, R.K, P.O, P.K, P.T.

## Status

Finished and closed. Evaluation done for seed 0 (all sizes, variants and cells) and seeds 1 and 2 (subset above).
The 2026-12-03 verdict (hypothesis not supported; diagnostic only; memory sizes of 37-84 times the model) is in
`RESULTS.md` "Verdict"; `answerable.py` / `analysis_answerable.md` were added with it.
