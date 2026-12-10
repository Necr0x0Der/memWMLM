# Issue #22: record fidelity (#18, part 1)

Issue: https://github.com/Necr0x0Der/memWMLM/issues/22 (protocol below is the issue body; later changes are dated
amendments at the end of this file). Discussion: #18. Status: **run; interim results in `RESULTS.md` (2026-12-07).**

How much of a TriviaQA fact passage does a question-blind record of m vectors (m ∈ {1, 4, 16}) keep, when the
right record is handed to the reader (oracle selection, no store, no index)?

## Files

| file | role |
|---|---|
| `record_model.py` | writer (LoRA + m memory tokens, frozen Qwen), projector, soft-token prompts, greedy decoding |
| `train.py` | training on SQuAD only (answer CE + reconstruction CE), checkpoint by validation CE; `--lambda-qa 0` and `--init … --freeze-writer` for the two-stage control |
| `eval.py` | banks-v2 or SQuAD eval: `record`, `null_record`, `shuffled_record`, `counterfactual_record`, `no_record`, in-harness `closed_book` / `text_passage`; `context_tokens` per question; `--reconstruct K` |
| `analyze.py` | EM, paired bootstrap CIs, F(m) on all / answerable, budget columns, the decision rule; `--pair` for controls |
| `run.sh` | runbook: `data`, `baselines`, `smoke`, `train`, `controls`, `eval`, `analyze`, `ablations` |
| `prepare_trivia_train.py` | ablations: TriviaQA-train rows disjoint from the banks-v2 eval (no shared ids or answer aliases); `--eval-as-train` = the eval rows as train = val |
| `test_record.py` | CPU tests on a tiny random Qwen3 (padding invariance, LoRA scope, decoding = HF `generate`, gradients, checkpoint) |

## Runbook (repository root)

```bash
experiments/issue-22-record-fidelity/run.sh data        # SQuAD v1.1 -> runs/delta-rule/squad/{train,val}.jsonl (#6 rule)
experiments/issue-22-record-fidelity/run.sh baselines   # closed-book + passage in context, frozen Qwen (run_banks.py)
experiments/issue-22-record-fidelity/run.sh smoke       # 20 steps, 32 questions: pipeline check only
experiments/issue-22-record-fidelity/run.sh train       # m = 1, 4, 16 (SIZES="..." to change), seed 0
experiments/issue-22-record-fidelity/run.sh controls    # m = 4: lambda_rec = 0; two-stage (rec-only writer, then projector on answers)
experiments/issue-22-record-fidelity/run.sh eval        # TriviaQA + SQuAD dev for every run (grid and controls)
experiments/issue-22-record-fidelity/run.sh analyze     # -> runs/record-fidelity/analysis*.md
OUT=runs/record-fidelity-20k experiments/issue-22-record-fidelity/run.sh train   # amendment 2: 20k steps (default now); same for controls/eval/analyze
experiments/issue-22-record-fidelity/run.sh ablations   # m = 16: train = test on eval passages; TriviaQA-train -> dev
python -m pytest experiments/issue-22-record-fidelity/test_record.py -q   # CPU, needs the Qwen3 tokenizer in the HF cache
```

Outputs go to `runs/record-fidelity/` (local). `banks-v2` must exist (`runs/delta-rule/banks-v2`, built by
`experiments/issue-6-delta-rule-memory/prepare_banks.py`).

## Implementation notes

- Writer input: `<|endoftext|>` + passage tokens + m memory-token embeddings, left-padded, so the m outputs are the
  last m positions of every row. Every Qwen call gets `position_ids` from the attention mask (padding-invariant;
  tested).
- Writer LoRA (`WriterLoRA`, float32 adapters on q/k/v/o of all layers) is switched on only inside
  `RecordMemory.write`; reading uses plain frozen Qwen (tested).
- Record = post-norm final hidden states at the memory positions; `eval.py` casts it to bf16 before reading (the
  stored precision). Bytes per record = m × 2,048 × 2.
- Reader prompt `record_context_v1` = #6 `triviaqa_short_answer_context_v1` with the passage replaced by the soft
  tokens directly after `[1]` (no space token in between). `no_record` drops the soft tokens (empty slot).
- Decoding: own greedy loop with a KV cache over input embeddings (matches HF `generate` on token input; tested),
  ≤ 32 new tokens, stop at `<|im_end|>`.
- Scoring: issue #5 `score_prediction` (TriviaQA normalisation, aliases). Prediction files have the #6 format.
- `shuffled_record` uses calibration passage i for eval question i (as `shuffled_memory` at N = 1 in #6).
- `closed_book` / `text_passage` in `eval.py` use prompts byte-identical to `run_banks.py` (tested) and the
  writer-free path, so they are plain frozen Qwen whatever the checkpoint.
- A full CPU smoke run (tiny random Qwen3 saved locally, `--model DIR --device cpu`) went through train (also both
  stages of the two-stage control: writer unchanged in stage 2), eval on banks-v2 and SQuAD, and analyze.
- Not in `src/`: nothing shared was changed.

## Protocol (issue body)

### Claim

A question-blind writer that turns one TriviaQA fact passage into a **record of m vectors** (m ∈ {1, 4, 16}, one Qwen3-1.7B hidden width each: 4 / 16 / 64 KB in bf16) keeps enough of the passage for frozen Qwen3-1.7B to answer the passage's question when the right record is handed to the reader (oracle selection, no store, no index).

Refuted at a given m if the record does not beat a shuffled record and a null (content-free) record with paired-bootstrap CI > 0. Judged insufficient for the next steps of #18 if the record closes less than half the gap between closed-book and passage-in-context at every m ≤ 16 (decision rule below).

### Strategic context

Part 1 of the split proposed in #18 (comment of 2026-12-03 and the reply to it): the loss of a per-passage memory splits into **record fidelity** (how much a record keeps), **storage** (what is lost when many records share one matrix) and **addressing** (whether a question finds its record). Fidelity comes first: if one record per passage already loses most of the answer, neither a shared matrix (direction 1) nor an index over cells (direction 2) can recover it. #18 also concluded that no memory should be per-token; this experiment tests the smallest per-passage unit that may still be readable.

It also settles the size question at this corpus size: a record is 4-64 KB, against 14.7 MB for a delta-rule state per passage (P.O of #19, reader v2 of #6) and about 180 bytes for the passage text.

### Experiment

- **Task / protocol:** reset pair, one passage → one record → one question. Oracle selection: the question is read with the record of its own passage (banks-v2, N = 1). The writer never sees the question.
- **Model / backbone:** `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, BF16, frozen, no-thinking chat template, greedy decoding, ≤ 32 new tokens.
- **Writer (trained):** ICAE-style. Input = `<|endoftext|>` + passage tokens + m learned memory-token embeddings; Qwen runs with a writer-only LoRA (rank 16, α 32, on q/k/v/o of all 28 layers, active only in the write pass). Record = the final-layer (post-norm) hidden states at the m memory positions, `[m, 2048]`, stored in bf16.
- **Reader (trained part = projector only):** a projector (LayerNorm → Linear 2048→2048 → GELU → Linear 2048→2048, output scaled to the RMS of Qwen's token embeddings) maps each record vector into the input-embedding space; the m soft tokens replace the passage text in the existing context prompt (`triviaqa_short_answer_context_v1`: `Passages:\n[1] <m soft tokens>`). Qwen itself is frozen at read time, with no application LoRA, so an empty prompt gives plain Qwen.
- **Training objective:** `L = CE_answer(question | record) + λ_rec · CE_reconstruct(passage | record)`, λ_rec = 1. Reconstruction prompt: `Passages:\n[1] <soft tokens>\n\nRepeat passage [1] exactly.` with the passage as the answer.
- **Prompt versions:** `record_context_v1` (QA with soft tokens), `record_reconstruct_v1`; closed-book and passage-in-context baselines use the issue #5/#6 prompts unchanged.
- **Split:** training on SQuAD v1.1 only; evaluation on TriviaQA banks-v2 `eval.jsonl` (1,024 dev questions). No TriviaQA data in training, calibration or checkpoint selection.

### Data and config

- **Training data:** SQuAD v1.1 rows from `experiments/issue-6-delta-rule-memory/prepare_squad.py` (answer sentence or two-sentence window, 6-64 words, answers ≤ 5 words, rows whose answer matches any banks-v2 eval/calibration alias dropped). Same rows as reader v2 / slots in #6.
- **Validation (checkpoint selection):** 512 rows of the SQuAD dev split; selected checkpoint = lowest validation CE_answer.
- **Eval data:** `runs/delta-rule/banks-v2/eval.jsonl` (manifest sha256 recorded by the eval script); answerable subset from `experiments/issue-6-delta-rule-memory/data/passage_support.jsonl` (label `yes`, 573 questions).
- **Optimisation:** AdamW, lr 2e-4 (LoRA, memory tokens, projector), 100 warm-up steps then constant, grad clip 1.0, batch 16 rows, 4,000 steps, validation every 250 steps. Trainable parameters in float32.
- **Seed:** 0 (one seed for the grid; differences that decide the next step rerun with seeds 1 and 2).
- **Checkpoints / outputs:** `runs/record-fidelity/m{1,4,16}/` (local, gitignored).

### Controls and baselines

All on the same 1,024 questions, paired:

- **closed-book** (plain frozen Qwen, prompt of #5) — lower reference.
- **passage in context** (`oracle_passage`, frozen Qwen; 70.9 in #6) — upper reference.
- **`null_record`:** record written from an empty passage (memory tokens only); same length and read path.
- **`shuffled_record`:** record of another passage (the calibration passage at the same index, as `shuffled_memory` at N = 1 in #6).
- **`counterfactual_record`:** record of the answer-swapped passage; report EM on the original answer and the follow rate on the swapped one.
- **References from other runs (different readers, not paired comparisons):** P.O of #19 (delta state per passage, TriviaQA-trained reader: 54.0 EM, 14.7 MB per passage); reader v2 D 128 at N = 1 in #6 (SQuAD-trained: 56.9; slots: 57.5; 14.7 MB).
- **Matched exposure:** all m use the same rows, steps and batch; the difference between m is the record size only. Reported next to EM: bytes per record, soft tokens in the reader's context vs passage tokens, writer passes per passage (1).

### Expected result / falsification

Fixed before any run:

- **Carries content at m:** `record − shuffled_record > 0` and `record − null_record > 0`, both with 95% CI above 0 (paired bootstrap, 10,000 resamples, seed 20261111).
- **Fidelity ratio** `F(m) = (EM_record − EM_closed) / (EM_context − EM_closed)` on all 1,024 questions, also on the answerable subset.
- **Sufficient to proceed to the storage test (#18 direction 1):** `F(m) ≥ 0.6` at some m ≤ 16 (with closed-book ≈ 17 and context ≈ 71, EM ≈ 49.5 or more).
- **Loses most of the answer:** `F(m) < 0.5` at every m ≤ 16. Then the writer or the record format must change before any matrix or index is built.
- **Record size for later stages:** the smallest m whose EM is within 3 points of the best m.
- **Expectation (not a criterion):** m = 1 well below context; m = 16 near the reader-v2 level (~57) at about 1/230 of its size.

Secondary, registered now: ablation λ_rec = 0 (QA only) at m = 4, to tell whether the reconstruction objective is needed; SQuAD-val EM per m as an in-domain sanity check.

### Artifacts

- Code and protocol: `experiments/issue-22-record-fidelity/` (`README.md` with protocol and dated amendments, `RESULTS.md` once run).
- Runs, checkpoints, per-question predictions: `runs/record-fidelity/` (local, gitignored).
- Decision entry: `docs/decisions.md` after the result.

### Compatibility / ownership

New experiment folder only. Reuses, without modifying, the #6 data scripts and helpers (`prepare_squad.py`, `prepare_banks.py`, `run_banks.py` for the closed-book / passage-in-context baselines, `analyze.bootstrap_diff`) and the #5 TriviaQA scorer. No changes to shared `src/` code.

### Result

_To be added after the runs._

### Caveats

- The reader puts soft tokens into Qwen's context (as gist tokens / ICAE / xRAG do). This measures what a record keeps under the strongest cheap read; it is not the internal cross-attention read of the bAbI sidecar, and a different reader may extract less. A cross-attention reader over the same records is a possible later amendment, not part of this protocol.
- Oracle selection: no storage or addressing loss is measured here.
- TriviaQA passages are single sentences or two-sentence windows (~43 tokens); fidelity on longer records is not tested.
- SQuAD questions are extractive and written from the passage, TriviaQA questions are not; the SQuAD → TriviaQA shift is part of the measurement.
- Budget at scale is not settled here (see #18: 4-64 KB per record is 9-150 GB at ~100M tokens).
- One model (Qwen3-1.7B), one seed for the grid.

## Amendments

- **2026-12-05 (before any run; after a code review by another developer).** No result has been seen.
  1. *Wording of the claim.* "Question-blind" holds for the write pass only: the writer is trained through the
     answer loss on SQuAD questions and applied to TriviaQA. The claim is read as "a writer trained on SQuAD
     (answers + reconstruction), applied to TriviaQA passages without seeing the question". Fidelity measured
     with the soft-token reader is an upper estimate for this record, not evidence that a memory works.
  2. *New secondary control: two-stage writer* (m = 4, seed 0): stage 1 trains writer + projector on
     reconstruction only (`--lambda-qa 0`, selection by validation CE_reconstruct); stage 2 freezes the writer
     (LoRA + memory tokens) and trains only the projector on answers (`--init … --freeze-writer --lambda-rec 0`,
     from the stage-1 projector, same steps and lr). Reported as record EM against the primary m = 4 (paired CI);
     if it is close, the writer's gain is not a SQuAD-question prior. Not part of the decision rule.
  3. *SQuAD in-domain F.* `eval.py` gets the in-harness baselines `closed_book` and `text_passage` (prompts
     byte-identical to `run_banks.py`); F(m) is reported on the 1,024 SQuAD dev rows after the validation subset,
     next to the TriviaQA F, to separate the record format from SQuAD → TriviaQA transfer. On TriviaQA the
     `run_banks.py` baselines stay the reference; the in-harness ones are a cross-check.
  4. *Budget columns.* Reader context tokens per query (record prompt vs passage-text prompt), mean passage
     tokens and bytes, and writer passes per passage (1) are reported next to bytes per record.
  5. *Decision rule tightened.* "Proceed to the storage test" now needs F(m) ≥ 0.6 on all questions **and** on
     the answerable subset (573) at the same m ≤ 16, with content. The other rules are unchanged (on all).
  6. `no_record` is an extra control (not in the original list).

### Amendment 2 (2026-12-05): training budget


The first grid (4,000 steps, batch 16, about one SQuAD epoch) is under-trained: validation CE_answer was still falling at the last step for m = 4 and 16. One exploratory run at m = 16 with 20,000 steps reached TriviaQA record EM 44.5 (F = 0.51), compared with 27.7 (F = 0.20) at 4,000 steps. The 4,000-step results are therefore not used for the decision rule.

Changes:
- The primary grid (m = 1, 4, 16) and the m = 4 controls are rerun with **20,000 steps**, validating every 1,000 steps. Checkpoint selection is unchanged: the lowest SQuAD validation CE_answer.
- Nothing else in the protocol changes: data, evaluation, controls and decision rule stay as they are. Results go to `runs/record-fidelity-20k`.
- Training hyperparameters (learning rate, dropout, gradient clipping, etc.) have not been tuned yet. Some of these mattered in the bAbI experiments, so tuning them is a possible follow-up.
- Fix in `train.py`: checkpoint selection for λ_qa = 0 compared ce_rec against a stored ce_qa. This did not change the rec-only checkpoint, because ce_rec decreases monotonically.
