# Issue #22: interim results (record fidelity)

Date: 2026-12-07. Issue: https://github.com/Necr0x0Der/memWMLM/issues/22 (protocol, amendments 2026-12-05).
Discussion: #18. Protocol and amendments: `README.md`. Full tables: `runs/record-fidelity-20k/analysis*.md`,
`runs/record-fidelity-trivia-overfit/analysis.md`, `runs/record-fidelity-trivia/analysis.md` (local, `runs/` is
not committed).

This is an interim result. It states a problem; it does not test a fix.

## Problem

**The trained record does not work as a store of the passage's content.** With the right record handed to the
reader (oracle selection), Qwen3-1.7B reads the content of passages it was not trained on only partly. The record
almost never overrides the model's own knowledge:

- On new passages, the best size (m = 16, 64 KB per record) recovers about half of the gain of the passage in
  context. Smaller records recover much less.
- When the record is written from a passage whose answer was swapped for another entity, the reader gives the
  swapped answer in 2-4% of questions.
- Trained and tested on the same passages, the reader answers 99.8%, but the swapped-answer passages still give
  the original answer (74%) and never the swapped one (0%). The record then works as a key to answers stored in the
  trained weights, not as a carrier of the passage.
- Training on TriviaQA instead of SQuAD (questions and answers disjoint from the test) gives the same result as
  SQuAD. The gap to the passage in context is not a dataset shift.

Writer and reader therefore have to be made to use the content of the record. With the current architecture and
training (answer CE + reconstruction CE, one passage per record), the easier solution is to store a pointer and
keep the answers in the weights. This holds even when the record is large enough to reconstruct the passage
almost word for word (80% exact on trained passages at m = 16).

Not established: whether the record can hold the content of a new passage at all. The overfit run shows only that
64 KB are enough to address a passage stored in the weights.

## Setting

Qwen3-1.7B frozen at read time. Writer = Qwen with LoRA (rank 16, q/k/v/o, all layers) + m learned memory tokens.
Record = m final hidden states (bf16, m × 4 KB). The reader projector puts them in place of the passage in the #6
context prompt. Evaluation: banks-v2, 1,024 TriviaQA dev questions (573 with an answerable passage), exact match
(EM). Each question reads the record of its own passage. Paired bootstrap 95% CIs (10,000 resamples, seed
20261111). Seed 0, one seed per run. 20,000 steps × batch 16 (amendment 2). Checkpoint = lowest validation answer
CE on the training source.

References (frozen Qwen, same 1,024 questions): closed-book 16.9, passage in context 70.8 (answerable: 17.8 /
78.4). F(m) = (EM_record − EM_closed) / (EM_context − EM_closed).

## Primary grid (trained on SQuAD, tested on TriviaQA)

| m | bytes / record | step | record | null record | shuffled record | F all / answerable | swapped passage: original / swapped answer |
|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 4,096 | 12,000 | 20.6 | 14.5 | 16.5 | 0.07 / 0.05 | 18.5 / 0.0 |
| 4 | 16,384 | 9,000 | 26.0 | 14.4 | 12.6 | 0.17 / 0.18 | 19.0 / 0.0 |
| 16 | 65,536 | 17,000 | 44.5 | 6.6 | 10.3 | 0.51 / 0.48 | 9.2 / 4.4 |

- The record is better than the null and the shuffled record at every m (CIs > 0). These two controls show that
  the record is used; they do not show that its content is read rather than used as a key.
- Decision rule (amended): proceed to the storage test (F ≥ 0.6 on all and answerable): **no**. "Loses most of the
  answer" (F < 0.5 on all at every m ≤ 16): **no**, only because m = 16 reaches F = 0.51. The smallest m within 3 EM
  of the best: 16.
- SQuAD dev, in-domain (1,024 held-out questions, in-harness closed-book 4.5 / context 73.2): record EM 7.1 / 10.9 /
  31.3, F 0.04 / 0.09 / 0.39.
- Reconstruction from the record: 0 of 64 passages exact at every m. Topic and some entities survive; names,
  dates and numbers are mixed up or replaced.
- The first grid with 4,000 steps (`runs/record-fidelity`) was under-trained (amendment 2) and is not used.

## Controls (m = 4, SQuAD)

| run | record | null | shuffled | record EM vs primary m = 4 |
|---|---:|---:|---:|---|
| no reconstruction loss (λ_rec = 0) | 23.4 | 18.8 | 17.5 | −2.5 [−4.8, −0.3] |
| two-stage (writer on reconstruction only, then frozen; projector on answers) | 24.5 | 22.9 | 15.7 | −1.5 [−3.8, +0.9] |

The two-stage record is not better than the null record (+1.7 [−0.8, +4.1]).

## Ablations (m = 16, 20,000 steps, TriviaQA test unchanged)

| training data | record | null | shuffled | F all / answerable | swapped: original / swapped | reconstruction exact (of 64) |
|---|---:|---:|---:|---|---|---:|
| SQuAD (primary) | 44.5 | 6.6 | 10.3 | 0.51 / 0.48 | 9.2 / 4.4 | 0 |
| TriviaQA-train, 53,449 rows, disjoint from the test (ids and answer aliases) | 43.1 | 18.0 | 10.4 | 0.49 / 0.48 | 14.8 / 2.4 | 0 |
| the 1,024 test passages themselves (train = test) | 99.8 | 19.0 | 14.0 | 1.54 / 1.35 | 74.4 / 0.0 | 51 |

- TriviaQA-train − SQuAD: −1.5 [−4.8, +1.9] (all), +0.0 [−4.5, +4.4] (answerable).
- Train = test: the swapped-answer passages are new to the writer. Their records still give the trained answer.
- The TriviaQA-train run selected its last step (20,000); its validation answer CE was still falling.

## Artifacts (local)

| run | checkpoint | data |
|---|---|---|
| primary grid, controls | `runs/record-fidelity-20k/{m1,m4,m16,m4-qa-only,m4-rec-only,m4-two-stage}/record.pt` | `runs/delta-rule/squad` (HF `rajpurkar/squad` regrouped to v1.1 JSON; the file hashes differ from the official files, the rows match #6) |
| train = test | `runs/record-fidelity-trivia-overfit/m16/record.pt` | `prepare_trivia_train.py --eval-as-train` |
| TriviaQA-train | `runs/record-fidelity-trivia/m16/record.pt` | `prepare_trivia_train.py` (manifest with hashes) |
| baselines | `runs/record-fidelity/baselines` (`run_banks.py`, closed-book / passage in context) | banks-v2 |

Each eval directory holds per-question predictions for every condition, `record.meta.json` and
`reconstructions.jsonl`. Each checkpoint has a `record.log.json` with the validation curve. The exploratory m = 16
20k run of 2026-12-05 (`runs/record-fidelity/m16-long`) is identical to the grid m = 16 (same seed and code).

## Caveats

- One seed per run; Qwen3-1.7B only; no hyperparameter search (learning rate, dropout, clipping fixed).
- The answerable labels come from #6 (`passage_support.jsonl`).
- The selection fix in `train.py` (amendment 2) did not change any checkpoint.

## Handoff

- Current state: the protocol grid, two m = 4 controls and two m = 16 ablations have been run. No run reaches the
  proceed threshold. The storage and addressing parts of #18 have not started.
- Do not assume that a record of m ≤ 16 holds a new passage's content, or that the null and shuffled controls
  show content use. The swapped-answer passage is the control that separates reading from pointing.
- Open: how to make the writer and reader use the record's content (architecture or training protocol). Not
  discussed or tested here.
