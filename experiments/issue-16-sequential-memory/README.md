# Issue #16: sequential memory on LongMemEval — stages 0–6 (gap check; per-session records; custom split, copy gate and the mean-pooling diagnosis; question answering with the cell memory; oracle spotlight; layer probes; the cell memory with the history in context; four runs from one initialization)

GitHub issue: https://github.com/Necr0x0Der/memWMLM/issues/16 (design by besSveta);
context: the 2026-12-03 comment on #16, the 2026-12-03 update on #18 (no per-token memory).

## Status and handoff (2026-12-11)

*Update 2026-12-14:* stage 7 (below) tested writers whose cells differ by
construction: one cell per turn (last layer and layer 7) and chunk-restricted
cells. All three failed gate G the same way as the pooled writer: own record
+6 points over null, another session's record also +6. The "Unproven" item
on such writers below is answered for these three; the rest of this section
is as written on 2026-12-11.

*Update 2026-12-15:* stage 8 (below) moved the readers and the LoRA to layers
0–3 and 12–15 with the turn writer from layer 7, whose cells a probe found to
hold their turn's content. Both runs failed G like the readers at 24–27 (own
+8.1 / +7.2 over null, another session's record the same). The pre-registered
stop rule ends the frozen-Qwen cell memory on this bench; the findings go
to #31.

*Update 2026-12-16:* two measurements requested by the author of #16 on
2026-12-15, answered from the existing checkpoints without training
("Post-stop diagnostics E and F" below): whether a turn cell keeps the exact
value of a number, and the gate with the readers switched off. The stop rule
stands.

**Verdict so far.** The oracle setting has a clear target (stage 0: 4B − 1.7B
= +17.6 [+13.2, +22.0] on all 500 questions; 78 vs 57 on the 100-question test
partition), but the `SessionWriter` cell memory never carried its session. In
every training regime tried, the record it writes is the same for every
session (cosine across sessions 0.992–0.9998), so it fails the reconstruction
gate (stage 2), answers 5–7 judged with the history only in memory (stage 2
step B, stage 6 run 4), and adds nothing session-specific when the history is
also in the prompt (stages 5–6: own records = another history's records, 60/60
and 62/62). With the history in the prompt every trained variant lands at
60–62 against the untrained 57 and the 262 K-parameter LoRA control's 61; no
difference is significant. #16's claim (a module that narrows the 1.7B–4B gap
and beats LoRA) is refuted for this writer and untested for any working
memory. An oracle pointer to the evidence adds +4 [−2, +11] (stage 3): the
1.7B's deficit on these histories is in using evidence it can see.

**Handoff** (fields from `for_agents/handoff.md`).
- Branch `issue-16` on `037371c5` (main after PR #23). The runs were made
  with this folder's code uncommitted; it was committed unchanged on
  2026-12-14 together with the `docs/decisions.md` entries dated
  2026-12-04 … 2026-12-11, and the scripts were then merged into fewer files
  with no change in behaviour (a second commit; "Files" has the mapping).
- Checkpoints and outputs: `runs/issue-16/` (gitignored, on the laptop that
  ran them); each stage's Reproduction block in `RESULTS.md` names its
  directories. Every small record of those directories (configs, per-epoch
  logs, model answers, Claude's labels, analysis tables, queue logs; 229
  files, 11 MB) is packed in `records/runs.jsonl`; `pack_records.py unpack`
  restores them under `runs/issue-16/`, and `run.sh analyze` then rewrites
  every table of `RESULTS.md` without a GPU (checked: all six analysis
  outputs come out byte-identical). Only checkpoints (3.8 GB), the stage-1
  generated dialogues and the dataset copy stay local. Stage 6: `stage6-{lora-ctx,mem-ctx,mem-lora-ctx,mem-noctx}/`
  (`last.pt` = step 1,060, `config.json`, `log.jsonl`), `…-eval/` (`gen-*.jsonl`,
  `judgments-*.jsonl`, `summary.json`), `stage6-analysis.md`.
- Data: `longmemeval_oracle.json` (SHA-256 `821a2034…`), `split_v1.json`
  (300/100/100, grouped ids, seed 20261207), `train_targets_v1.json`.
- Established, later stages may rely on: the stage-0 gap and its category
  profile; the split and the model-format targets (data path verified by the
  LoRA control, 61 vs 57); the test bench (gate G, null/shuffled controls,
  judged metric with the stage-0 rules, paired bootstrap, seed 20261111); the
  diagnosis that learned-query attention pooling over a whole session
  collapses to the session mean.
- Unproven: any benefit of a learned memory on LongMemEval; whether a writer
  that differs across sessions by construction (delta-rule state from #6,
  chunk- or position-tied cells) passes gate G; whether readers earlier than
  layer 24 (stage 4 points at layer 7) change anything. One seed, one model
  size, 100 test questions (CIs about ±10 points).
- Do not assume: that the 60–62 of the trained in-context variants is memory
  (it is a constant bias plus LoRA-like adaptation; the memory's own records
  and another session's give identical text on 67–79 of 100 questions); that
  the string metric means anything (never used for selection or reporting
  since 2026-12-09); that the failed copy checkpoint caused the collapse
  (stage 6 trained from scratch with the same result).
- Next step: a design decision by the maintainer; the options are in
  `RESULTS.md` "stage 6", "What this supports".

## Why a gap check first

Issue #16 asks whether a learned memory module can narrow Qwen3-1.7B's gap to
Qwen3-4B on LongMemEval. On the **oracle** histories every history fits in both
models' context (median 5.7k tokens, max 22k, Qwen3 tokenizer), so both models
see the same information when the history is in context. A module can only
help where 4B does better than 1.7B with the same full history. This stage
measures that gap, with no training, on all 500 oracle questions. If the gap is
not clear, the oracle setting gives no target for a module and the issue
should say so before any module is built.

## Protocol (pre-registered 2026-12-04, before any run)

**Data.** `longmemeval_oracle.json` from the `xiaowu0162/longmemeval-cleaned`
Hugging Face dataset, SHA-256
`821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c`, kept at
`runs/issue-16/` (gitignored). 500 questions: multi-session 133,
temporal-reasoning 133, knowledge-update 78, single-session-user 70,
single-session-assistant 56, single-session-preference 30; 30 of these are
abstention questions (`_abs` ids). All 500 are evaluation data; nothing is
trained in this stage.

**History order.** Sessions are sorted by their parsed `haystack_dates`
(`%Y/%m/%d (%a) %H:%M`), stable, original order for ties, as #16 §2 asks; 34 of
the 500 histories are not in date order in the file. `question_date` is kept
in the prompt as "Current Date". Gold answers, `has_answer` and
`answer_session_ids` never enter a model input.

**Prompt.** The official LongMemEval rendering (`src/generation/run_generation.py`,
`orig-session` + `nl` format): each session as
`### Session i: / Session Date: … / Session Content: / role: content …`,
inside the official answer template. Two variants, generated for both models:

- `plain` (primary): "… Please answer the question based on the relevant chat
  history. … Current Date: … Question: … Answer:"
- `cot` (secondary): the official step-by-step variant ("first extract all the
  relevant information, and then reason over the information").

The prompt is one user turn in the Qwen chat template with thinking disabled
(`QwenChatPromptFormatter`). No truncation is needed; the longest history is
22k tokens and the script refuses any prompt over 32,768 tokens.

**Models.** `Qwen/Qwen3-1.7B` revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`
and `Qwen/Qwen3-4B` revision `1cfa9a7208912126459214e8b04321603b3df60c`, frozen,
bf16, greedy decoding, batch size 1. `max_new_tokens` 256 for `plain`, 1,024
for `cot`; whether the output hit the limit is recorded.

**Judge.** The official per-type judge prompts from `src/evaluation/evaluate_qa.py`
(single-session / multi-session, temporal-reasoning with the off-by-one rule,
knowledge-update, single-session-preference rubric, abstention) are applied by
**Claude (Opus 5.5, in the Claude Code session), not by GPT-4o**, because no
API judge is available here. Each judgment is recorded with the id, label and
a one-line reason (`runs/issue-16/judgments-<model>-<prompt>.jsonl`). The
rubric text is reproduced in `judge.py` so the decision rule is explicit. The
`plain` outputs of both models are judged first (1,000 answers). The `cot`
outputs are judged only if the primary result is borderline (the criterion
below is met or missed by less than 3 points), and that is recorded. A 50-item
sample (stratified by type, both models) is re-checked by the human author;
agreement is reported. Absolute numbers are therefore not directly comparable
with the paper's GPT-4o-judged tables; the 1.7B vs 4B difference is the
quantity of interest and both models are judged the same way.

**Metrics.** Accuracy overall and per question type; abstention questions
also reported separately. 4B − 1.7B as a paired difference with a paired
bootstrap 95% CI over questions (10,000 resamples, seed 20261111), overall and
per type. Also reported: output length, share of outputs that hit
`max_new_tokens`, and prompt length.

**Pre-declared criterion for a "clear gap".** 4B − 1.7B ≥ 10 points overall
with CI > 0, **and** CI > 0 in at least two of `multi-session`,
`temporal-reasoning`, `knowledge-update` (the categories a memory module
targets). Met: the oracle setting has a target and the module design in #16
can be reformulated (per-session records, generated training data; see the
2026-12-03 comment). Not met: the oracle setting gives no target for a module;
#16 should be revised (e.g. toward the S histories, which exceed the 1.7B
context) or closed on that basis.

**Interpretation limits.** One prompt family, greedy decoding, one judge; no
training; oracle histories only (no distractor sessions). The gap measured here
is the gap under full in-context history, not under any memory interface.

## Stage 1: per-session memory records (amendment 2026-12-04, before any training)

Stage 0 found the target: +17.6 overall, +27 in multi-session and temporal
reasoning (`RESULTS.md`). Stage 1 tests whether a **memory module with one
record per session** can carry that information to the application instead of
the context. This is the prerequisite for #16's claim, not the claim itself: a
module that reads the history through memory can at best match the in-context
model; "narrowing the gap to 4B" would need a module that adds skill beyond
context, which is a later stage. What stage 1 establishes is retention at a
stated byte budget, with causal controls.

**Mechanism.** Frozen Qwen3-1.7B. Each session (its text with the `Session
Date` line, chat-formatted) is encoded once by the frozen model; a
`SessionWriter` (learned queries, cross-attention over the session's last-layer
states, as in the repo's first pooled writer) produces **R = 8 cells** per
session, plus a learned embedding of the session's ordinal position in the
history. Cells are 1,024 wide with separate key and value projections:
8 × 2 × 1,024 × 2 bytes = **32 KB per session** in bf16 (a median oracle
session is about 12 KB of text, so about 2.7× the text; reported next to the
results). The memory for a history is the concatenation of its sessions' cells
(8 N cells, N ≤ 6 on the oracle set); sessions are written independently and
never re-encoded, and the writer never sees the question. The reader is the
existing `MemoryReader` injected into the top 4 decoder layers, with
application-side LoRA rank 8 on q/o of those layers (declared; no source LoRA
in the primary run). The answer prompt is the official LongMemEval template
without the `History Chats` block.

**Training data: generated multi-session dialogues.** LongMemEval provides no
construction pipeline, so histories are generated here. The content (topic
domains, fact schemas, user-utterance phrasings, assistant replies in the
benchmark's style) is authored by Claude in `dialogue_content.py`; a simulator
(`gen_dialogues.py`) composes histories from it with exact labels: a persona's
facts across 1–6 dated sessions (session-count mix matched to the oracle set),
values that change between sessions, dated events, counts to sum, and entities
never mentioned (for abstention). Question types mirror LongMemEval's six;
answers are short strings; abstention targets are a fixed refusal sentence.
6,000 training histories and 500 validation histories, seed 0, with names and
values disjoint between the two. Records and hashes go in
`runs/issue-16/synth/`. LongMemEval's 500 questions are **evaluation only**.

**Training.** Answer-token cross-entropy after writing all sessions of a
history; gradient flows from the answer loss through the reader into the
writer cells (sessions written with the frozen model under no grad, the writer
and reader and LoRA trained). 3 epochs, AdamW, lr 1e-4, batch 4 histories,
sessions capped at 2,048 tokens, histories at 6 sessions. Checkpoint selected
on synthetic validation accuracy (automatic metric), never on LongMemEval.

**Conditions on LongMemEval oracle (500 questions, same prompt, greedy, 256
tokens):**

| condition | what is written | purpose |
|---|---|---|
| sequential memory (primary) | each session separately, all concatenated | the module |
| one-shot memory | the whole history as one source into 8 N cells (same bytes) | sequential vs one-shot writing |
| last-session-only | only the latest session | is earlier information needed |
| null memory | zero cells, same shape | closed-book floor through the module |
| shuffled memory | the records of another history (same session count) | content dependence |
| counterfactual update | knowledge-update questions whose gold string occurs verbatim in a session: that string replaced by another plausible value before writing | does the answer follow the written update (follow rate) |
| full-context LoRA control | no memory; LoRA rank 8 on the same layers, trained on the same histories with the history in context, same steps and batch | task adaptation without the module |
| full-context 1.7B / 4B | stage 0 | reference |

**Metrics.** Accuracy by the same judge and rules as stage 0 for sequential
memory, last-session-only and the LoRA control (1,500 judgments). For one-shot,
null, shuffled and counterfactual: an automatic metric (normalised gold-string
containment; for abstention, a refusal pattern) on all 500, plus a 100-item
judged sample per condition; the automatic metric is also reported for the
judged conditions so the two can be compared. Paired bootstrap CIs as in stage
0. Bytes per session, bytes per history and bytes read per question reported.

**Pre-declared criteria.**
1. *Memory works:* sequential − null ≥ +10 with CI > 0, sequential − shuffled
   CI > 0, and counterfactual follow rate > 50% on the editable subset.
2. *Sequential writing retains:* (sequential − null) ≥ 0.8 × (one-shot − null).
3. *Retention of in-context ability:* ρ = (sequential − null) /
   (full-context 1.7B − null) ≥ 0.5 overall, where full-context 1.7B is the
   stage-0 result (54.0) and null is this stage's null-memory accuracy.

All three met: the per-session record is a workable interface, and the next
stage can ask whether a module adds skill beyond context (the gap to 4B).
1 met but 2 or 3 not: report which; a failed 2 points at the sequential
protocol, a failed 3 at record capacity or the reader. 1 not met: the module
does not read its own records; stop and report.

**Limits stated in advance.** Generated training text differs in style from
LongMemEval's LLM-written chats; a transfer failure is not separable from a
mechanism failure without a second data round (noted, not run here). One seed,
one record size (8), one model size.

## Stage 2: custom split, a copy gate, in-distribution training (pre-registered 2026-12-07, before any run)

**Why.** Stage 1 (`RESULTS.md`) found two separate negatives: the pooled
per-session record memorised its training histories instead of copying
(13% on the generator's held-out split while the same data was learnable in
context at 70%), and the generated data itself lowered the in-context 1.7B
model's LongMemEval accuracy by 25 points. The issue's own protocol (#16 §1)
proposes training on part of the benchmark. Stage 2 adopts that split. It
removes the data-style problem; it does not by itself remove the mechanism
problem, because 300 questions are ten times less answer supervision than
stage 1 had. So stage 2 adds a **self-supervised copy objective on the
training sessions' text** with a pre-declared gate, and only a record that
passes the gate goes on to question answering. Results are reported as a
**custom LongMemEval-oracle split**, not the standard 500-question evaluation.

**Split** (`make_split.py` → `split_v1.json`, committed; question ids only).
Connected questions stay together: ids with the same stem (`_abs` stripped,
last character dropped: `0862e8bf`/`0862e8bf_abs`, `gpt4_e061b84f`/`…g`) and
questions sharing a session's text; 449 groups (398 singles, 51 pairs).
Groups are assigned per stratum (question type; groups containing an
abstention question form their own stratum) in a seeded order (20261207),
test 20%, validation 20%, train 60%. Result: **train 300 / validation 100 /
test 100** questions (571 / 183 / 194 sessions); each of validation and test
has 26 multi-session, 26 temporal-reasoning, 15 knowledge-update, 16
single-session-user, 11 -assistant, 6 -preference, and 6 abstention questions.
Stage-0 judged accuracies on the partitions (untrained, history in context):
train 1.7B 53.3 / 4B 72.3; validation 53.0 / 63.0; **test 1.7B 57.0 / 4B
78.0**; these are the stage-2 reference values. No optimizer step ever sees a
validation or test history; validation is used for checkpoint selection and
the gate; test questions are generated and judged once, at the end.

**Session handling.** Per-session cap **6,144 tokens** (the longest oracle
session is 6,125, so nothing is truncated; stage 1's 2,048 cap is withdrawn);
histories up to 6 sessions (the maximum in the data). The LoRA control
cannot train on prompts above 8,192 tokens on the 24 GB GPU: those histories
(45 of 300 train) are skipped in its training and the count is reported; it
is evaluated on all 100 test questions.

**Order of runs.** (1) LoRA control, train and test generation (the data
check). (2) Step A, record pre-training and the gate, primary record first,
secondaries only if the primary fails. (3) Step B, question answering, only
for a record that passed. (4) Test conditions. (5) Judging. Each step's
outcome is written before the next starts.

**LoRA control (run first).** LoRA rank 8 on q/o of the top 4 layers,
262,144 parameters, no memory, history in the official prompt, trained on the
300 train questions (answer-token loss), 1,500 steps at batch 4 (20 epochs),
AdamW lr 1e-4, checkpoint on the validation automatic metric every 150 steps.
*Data check D:* its judged test accuracy minus the untrained 1.7B's (57.0),
paired CI. If that difference is below −10 with CI < 0, the training format
(answer rendering or prompt) is defective and is fixed and the control rerun
before step B; the fix is recorded here. The control's result is reported
either way.

*Data check D, outcome (2026-12-07, after the first control run, before step
B).* The first control (`runs/issue-16/stage2-lora-context-gold`, trained on
the gold strings) scored 37.0 judged on test, −20.0 [−30.0, −11.0] against
the untrained 57.0; its validation automatic accuracy peaked at 33.0 (step
600) and never reached the untrained model's 41.0 at any checkpoint, so the
loss is caused by the training format from the first evaluation, not by late
overfitting. Two defects in the answer rendering: (i) the target was the
gold string itself (median 2 words), while the untrained model answers with
about 70 tokens of reasoning, which the multi-session and temporal questions
need (those types fell from 37.5 → 4.2 and 36.0 → 28.0); (ii) the target
carried a leading space after the assistant prefix (stage-1 code), which the
model never produces. *Fix:* `make_targets.py` → `train_targets_v1.json`.
The target of a train question is the untrained 1.7B's own stage-0
full-context answer when the judge marked it correct (160 questions),
otherwise the 4B's stage-0 answer when correct (74), otherwise the question
is dropped from the answer loss (66; the drops are mostly multi-session (27)
and temporal (23), i.e. questions neither model answered). Targets that hit
the 256-token limit (18, mostly preference) are kept without the EOS label.
No leading space. Stage-0 outputs exist only for the train partition here,
so validation and test stay untouched. The same targets are used by step B
(`--targets`), so the memory model is trained toward answers in the model's
own format with judge-verified content. Everything else (LoRA, schedule,
checkpointing) is unchanged; the control is retrained and re-tested, and
both controls are reported. Step A (the copy objective) does not use answer
targets and was already running; it is unaffected.

**Step A: record pre-training with a copy objective.** Mechanism as stage 1:
`SessionWriter`, 8 cells × 1,024 (32,768 bytes per session, 2.3× a median
session's text), ordinal embedding, source = frozen last-layer states;
reader = `MemoryReader` in the top 4 layers with LoRA rank 8 on q/o.
Objective: the frozen model must **reproduce a session from its record
alone**. Prompt = the chat template with the fixed user turn "Reproduce
session k of our chat history from memory." and the assistant target = the
session as rendered for the writer (header, date, turns). Teacher-forced
cross-entropy on the target tokens, with user-turn tokens weighted 4 and all
others 1 (user turns are 11% of the tokens and hold the facts). Memory during
the loss = that session's own record only. Training on the 571 train sessions,
10 epochs, AdamW lr 1e-4, one session per step with 4-step gradient
accumulation, bf16, seed 0. After every epoch, on the 183 validation sessions:
teacher-forced user-turn token accuracy and loss under (a) the session's own
record, (b) the null record (zeros), (c) a shuffled record (another validation
session's record with the same ordinal, fixed permutation). Checkpoint = best
own-record user-turn loss on validation.

*Gate G (pre-declared):* on validation sessions, user-turn token accuracy
(own − null) ≥ **+10 points**, and (shuffled − null) ≤ 0.2 × (own − null).
The first says the record carries the text; the second says the gain is
content, not format. Ten points is well above epoch-to-epoch noise on 183
sessions and well below what a copying record would give. If the primary
record fails G, two secondary variants are tried in this order, same
procedure: (i) **32 cells** (131,072 bytes per session, about 9× the text),
to separate capacity from mechanism; (ii) 8 cells written from **layer-20
states** instead of the last layer (implemented in the experiment code, `src`
unchanged). If none passes G: **stop**; the finding is that a pooled record
over frozen states does not carry session content even on in-distribution
text, and no question-answering run or judging follows.

*Step A, outcome of the primary record (2026-12-07, `runs/issue-16/stage2-copy`).*
Gate G failed: user-turn token accuracy own 64.6 / null 58.7 / shuffled 64.5
(gain +5.9, below +10; the shuffled record gives the same gain), flat from
epoch 0 to 9, and the same on the train probe (own 64.3 / shuffled 64.3). A
diagnosis (`diagnose_records.py`; numbers in
`runs/issue-16/stage2-copy/record-diagnosis.txt`) shows why: the written
records are the same for every session (pairwise cosine 0.9998 across
validation sessions, per-cell spread 0.06% of the mean record), because the
writer's attention over the session's tokens is exactly uniform (entropy
1.000 of uniform, untrained and trained; each pooled cell has cosine 1.000
with the plain mean of the source states). `SessionWriter` is mean pooling
over ~3,000 token states, which is nearly the same vector for any session
(cosine 0.87 already at random init), and training amplifies that into a
constant record the reader uses as a bias. The stage-1 sidecar checkpoint
has the same property (cosine 0.9985), so the stage-1 records never carried
the session either. Prediction for the secondaries: 32 cells of the same
mean cannot pass G; a layer-20 source adds a massive-activation token
(position 0, norm 17,277 vs median 658) to the mean and cannot pass either.
The 32-cell run was already queued and is left to finish as the test of
that prediction; the layer-20 run is skipped (recorded as a deviation).
Per the pre-registration, no step B, no test conditions and no judging for
the record. The fixed LoRA control (data check D) still runs, so stage 2
closes with the data check and the gate result. The next writer is a design
decision outside this pre-registration.

**Step B: question answering (only after G).** Initialise from the
gate-passing checkpoint. Train on the 300 train questions: answer-token loss
with the history written sequentially (as stage 1), plus the step-A
reconstruction loss on one random train session per step as an auxiliary
term (weight 1), so the record cannot collapse to the answer prior. 1,500
steps at batch 4, AdamW lr 5e-5, checkpoint on the validation automatic
metric every 150 steps. Prompt: the official template without the History
block. Greedy decoding, 64 new tokens at validation, 256 at test.

**Conditions on test (100 questions):** sequential memory (primary),
one-shot, last-session-only, null, shuffled, counterfactual update (editable
knowledge-update questions in test), the LoRA control, and the stage-0
full-context 1.7B and 4B outputs restricted to test (already judged). All
conditions are judged on all 100 questions (Claude, the official rubric and
the stage-0 rules; about 650 new judgments), with the automatic metric
alongside. Paired bootstrap CIs (10,000 resamples, seed 20261111). Bytes per
session and per history reported.

**Pre-declared criteria** (as stage 1, on the test partition, judged):
1. *Memory works:* sequential − null ≥ +10 with CI > 0, sequential − shuffled
   CI > 0, counterfactual follow rate > 50%.
2. *Sequential writing retains:* (sequential − null) ≥ 0.8 × (one-shot − null).
3. *Retention of in-context ability:* ρ = (sequential − null) /
   (full-context 1.7B − null) ≥ 0.5, with full-context 1.7B = 57.0 on test.

The issue's further question, sequential versus the equally trained LoRA
control, is reported as a paired difference with its CI and no threshold; if
the module does not beat the control, cost and the incremental-ingestion
benefit are discussed as #16 asks. Precision stated in advance: 100 test
questions give about ±10 points on a paired difference, so only a large
effect can meet criterion 1; per-type numbers (6–26 questions) are reported,
not judged against thresholds.

**Limits stated in advance.** Custom split: not comparable with the paper's
tables or with the 500-question numbers of stages 0–1. One seed, one model,
one record width. A passed gate shows that the record carries the session
text; it does not show that the reader can use it to answer, and 300
questions may be too few for step B even with a copy-capable record; that
outcome ("record carries content, QA not learned from 300 questions") is
distinguishable from stage 1's by the gate and is reported as such. The
judge is the same as in stages 0–1 and the human audit of stage 0 is still
pending.

*Step B without a passed gate (amendment 2026-12-08, before the run).* At
the user's decision, step B and the test conditions run on the step-A
primary record although it failed gate G, so that the issue's
question-answering experiment is measured directly instead of inferred from
the reconstruction test. This deviates from the stop rule of step A;
everything else follows the step-B and test protocol above, with these
specifics. Initialisation: `runs/issue-16/stage2-copy/best.pt` (8 cells,
epoch 9). Answer targets: `train_targets_v1.json` (`--targets`, 234 train
questions), so 58 steps per epoch × 20 epochs = **1,160 steps** instead of
the 1,500 stated for 300 questions (the same rule as the fixed control). lr
5e-5; reconstruction loss on one random train session per step, weight 1;
validation automatic metric every 150 steps and at the last step;
checkpoint = best. Test: sequential, one-shot, last-session, null, shuffled,
counterfactual; greedy, 256 new tokens; all judged by Claude with the
stage-0 rules; criteria 1–3 and the paired difference against the fixed LoRA
control (61.0) as above. Added measurement: `diagnose_records.py` on the
step-B checkpoint (record cosine across sessions, writer attention entropy),
to show whether answer training made the records session-specific.
*Prediction stated in advance.* Step A's records are the same for every
session (cosine 0.9998). Unless answer training changes the writer, the
memory conditions agree with each other: the CIs of sequential − shuffled
and sequential − last-session include 0, the counterfactual follow rate is
near 0, criterion 1 fails, and accuracy is close to what the model can do
from the question alone. Any gain over the null record is then a learned
answer prior, which the shuffled condition exposes. If instead sequential −
shuffled has CI > 0, the diagnosis does not hold for the step-B writer, and
the record diagnostic should show the cross-session cosine falling; that
outcome is reported as the writer becoming content-specific under answer
training. Either outcome is reported in full.

*Step B, outcome (2026-12-08, `runs/issue-16/stage2-qa`).* As predicted:
sequential 7.0 judged on test, null 8.0, shuffled 11.0, one-shot and
last-session 7.0; sequential − null −1.0 [−7.0, +5.0], sequential −
shuffled −4.0 [−8.0, −1.0], counterfactual follow rate 0 of 11; criteria
1–3 not met; sequential − LoRA control −54.0 [−65.0, −43.0]. Records after
step B: cross-session cosine 0.9995, writer attention entropy 0.9999 of
uniform. Details in `RESULTS.md` "stage 2, step B".

*Step B, long run (amendment 2026-12-08, before the run).* The user's
hypothesis: 20 epochs is too short and the step-B training loss, which was
still falling (mean over all train questions 1.44 → 0.99 → 0.92 at steps 0,
300, 1,160), may keep falling with more epochs and a longer decay, and the
test result may change. Run: step B exactly as above (init `stage2-copy`,
model-format targets, answer loss + copy loss, lr 5e-5, batch 4) for **100
epochs = 5,800 steps**, linear decay to **1%** of the peak (`--lr-floor
0.01`; the 20-epoch run stopped at 5%), validation automatic metric every
150 steps, checkpoint = best validation. New logging, every epoch: mean
answer loss over all 234 train questions and over the 100 validation
questions (gold strings), and the mean pairwise cosine of the written
records across 40 validation sessions; `last.pt` plus optimizer state every
epoch so the run can be continued (`--resume`). Output
`runs/issue-16/stage2-qa-100ep`. At the end: the six test conditions on
the best checkpoint, judged as before, criteria 1–3 and the paired
differences; `diagnose_records.py` on best and last.
*Prediction stated in advance.* The train loss keeps falling (fitting the
234 answers from the question text), the validation loss and accuracy do
not improve, the record cosine stays above 0.99 at every epoch, and the
test accuracy of the memory conditions stays within noise of the null
record (about 8). If the record cosine falls clearly below 0.99 and the
validation accuracy rises above the 9–14 band, the longer run changed the
writer and the prediction is wrong. Either outcome is reported.

*Step B, long run, outcome (2026-12-09, `runs/issue-16/stage2-qa-100ep`,
`runs/issue-16/stage2-eval-100ep`; details in `RESULTS.md` "step B, long
run").* The prediction held in every part. Sequential memory 7.0 judged
(20 epochs: 7.0), null 8.0, shuffled 7.0, one-shot 7.0, last-session 8.0;
criteria 1–3 not met. Mean train loss 1.14 → 0.75, flat from epoch 60
(control 0.23); validation loss 6.3 → 7.5; validation accuracy 7–14 at
every checkpoint (best epoch 10); record cosine 0.9986–0.9998 at every
epoch. Deviation: the `last.pt` diagnostic was replaced by the logged
per-epoch record cosine (0.9995 at epoch 99), because the GPU was already
occupied by the from-scratch run.

*Step B, long run from scratch (amendment 2026-12-08, before the run; the
user's decision).* The same 100-epoch run without the reconstruction
checkpoint: random writer and readers, LoRA at zero, answer loss plus the
copy loss from step 0, so that nothing is inherited from the failed step-A
state. All other settings as the long run above; output
`runs/issue-16/stage2-qa-100ep-scratch`; it starts when the long run
finishes. Same logging, checkpoints, test conditions, judging and
diagnostics. *Prediction stated in advance:* the same as for the long run
(train loss falls, validation flat, record cosine stays above 0.99, memory
conditions on test near the null record); the first epochs are expected to
be worse than the initialised run's, since the reader gate and the
answer format have to be learned first.

## Stage 3: pointing inside the context (pre-registered 2026-12-09, before any run)

**Why.** Stages 1–2 are closed: the pooled per-session record replicates the
repository's October negative (`docs/decisions.md` 2026-10-12/15/31) in a
harsher regime, and the memory line is stalled by the user's decision until a
unit of storage is chosen. Stage 0 measured the 1.7B with the full history in
context at 57.0 judged on the test partition and the 4B at 78.0, with the 1.7B
weakest on multi-session (37.5), temporal reasoning (36.0) and knowledge
updates. Stage 3 asks a narrower question on the in-context model: **how much
of that gap is finding the evidence, as opposed to reasoning over it?** The
prompt is the official LongMemEval template, byte for byte (stage 0's
`plain`); nothing is added to the text. Pointing happens inside the forward
pass.

**Supervision available.** Every turn of the oracle histories carries a
`has_answer` flag: per question a median of 2 evidence turns (max 6, 21
questions with none, mostly abstention), 8% of all turns, 842 of 896 in user
turns. The stage-2 split (300/100/100 questions) is reused; turn labels of the
train partition are the only training signal a later pointer may use.

**Mechanism: the spotlight.** For a question, let E be the token positions of
the evidence turns in the prompt (each turn's `\n\nuser: …` text; the session
header is not included) and Q the positions from `Current Date:` to the end of
the prompt plus every generated token. In a chosen set of decoder layers, the
attention logits from every query position in Q to every key position in E
get a constant b added before the softmax (a 4D additive mask; Qwen's weights,
the keys and the values are untouched; context positions attend as before).
With b = 0 the model is exactly stage 0's; this is checked by requiring the
b = 0 outputs to equal stage 0's outputs on the same questions. Implementation:
`spotlight.py` (own greedy loop with a KV cache, bf16, max 256 new tokens).

**Step 0, the oracle spotlight (no training).** E comes from the labels, so
this pointer is never wrong: it measures the ceiling any pointer can reach.
Sweep b ∈ {1, 2, 4, 8} × layers ∈ {all 28, 0–6, 7–13, 14–20, 21–27} on the
**validation** partition (100 questions), scored with the automatic metric
only. Selection rule: the setting with the highest validation automatic
accuracy (ties: smaller b, then fewer layers). That one setting is then run on
the **test** partition and judged (stage-0 rules, same judge), together with
two controls on the same test questions and setting: (i) **random spotlight**:
the same number of non-evidence turns per question, chosen at random (seed =
question id), get the bias instead; (ii) **no spotlight** = stage 0's 57.0
(re-generated at b = 0 as the equality check). Abstention questions have no
evidence turns; the oracle spotlight is a no-op on them and they are reported
separately as well as in the total.

**Reported.** Judged accuracy overall and per type for oracle, random and
none; paired differences with 95% bootstrap CIs (10,000 resamples, seed
20261111): oracle − none, oracle − random, random − none; the full validation
sweep table (automatic); prompt length, output length, share hitting the
token limit.

**Decision rule (pre-declared).** *Proceed* to a trained pointer (a scorer on
frozen hidden states predicting E from the question, trained on the train
partition's turn labels, injected through the same mask) if oracle − none ≥
+8 points with CI > 0 and oracle − random ≥ +5 with CI > 0 on test. *Stop* if
oracle − none < +4 or its CI includes 0: the 1.7B does not benefit from being
shown where the evidence is, so the gap to the 4B is reasoning, not finding,
and a pointer cannot close it. Between: report, no trained pointer without a
new pre-registration.

**Prediction stated in advance.** A moderate gain, concentrated in
multi-session and temporal reasoning, of the order of +5 to +12 overall at a
mid-range bias and middle or late layers; a bias of 8 in all layers degrades
fluency; the random spotlight is at or below none. If the oracle spotlight
does not move the score at any setting, the stop branch applies and that is
reported as the result.

**Limits.** 100 validation and 100 test questions, one seed, one model size,
one bias form (additive constant per token); an oracle at the turn grain only
(the labels have no finer grain). The ceiling is of this mechanism, not of
every possible way to use the evidence.

*Amendment 2026-12-09, after the validation sweep, before any test run:
selection by judged accuracy.* The automatic metric (substring / first-number
match) undercounts the judge by 12 points on the unbiased validation outputs
(42 vs 53 of 100; 16 answers right by the judge and wrong by the string
match, 4 the reverse), so its ranking is not the judged ranking. At the
user's request the whole sweep was judged with the stage-0 rules (1,541
distinct answers by me, 72 answers whose text is identical to stage 0
reuse the stage-0 judgment; per-setting files
`runs/issue-16/spotlight/validation/judgments-*.jsonl`) and the setting is
selected by **validation judged accuracy**, ties by the original rule
(smaller b, then fewer layers). The automatic pick (b 4, layers 14–20,
automatic 48) judges at 51, below no spotlight (53). The judged pick is
**b = 2, layers 7–13** (judged 58, tied with b 4 layers 21–27 at 58; smaller
b wins). The test run uses this setting; the decision rule is unchanged.
The b = 0 equality check is replaced by a reported agreement figure: the
b = 0 run reproduces the stage-0 text exactly on 53 of 100 validation
questions, the rest diverge late from bf16 kernel differences between the
explicit-mask path and the default causal path; the judged score of the
b = 0 outputs equals stage 0's (53 vs 53).

*Outcome (2026-12-09).* Test, b = 2, layers 7–13: oracle 60, no spotlight 56,
random 55 (stage 0: 57). Oracle − none +4.0 [−2.0, +11.0]; oracle − random
+5.0 [−1.0, +11.0]; random − none −1.0 [−5.0, +3.0]. The CI of oracle − none
includes zero: **stop** branch. No trained pointer under this protocol; a
trainable reader over the context would need its own pre-registration with the
LoRA-in-context control (61.0) as the bar. The prediction (+5 to +12) was met
only at its lower edge on validation (+5) and missed on test (+4). Details:
`RESULTS.md` "stage 3, step 0".

## Stage 4, step 0: is the input text still readable in Qwen's middle layers? (pre-registered 2026-12-09, before any run)

**Why.** The next candidate (user's proposal after stage 3) is a trainable
reader that reads the history through Qwen's own per-token hidden states at a
middle layer and injects into the layers above, in the same forward pass. The
user asked whether those states are a lossy encoding of the input. This step
measures it before any reader is designed.

**Protocol.** The 100 validation histories, stage-0 prompt byte for byte, one
frozen Qwen3-1.7B forward pass (bf16). Hidden states after layers 0 (token
embeddings), 7, 10, 14, 21 (HF `hidden_states[k]`) at up to 600 sampled
positions per history inside the dialogue turns (session headers excluded,
seed 20261209). Histories split 80 / 20 by a seeded shuffle of question ids:
probes are trained on the 80, scored on the 20. One linear probe per layer and
target (features standardised with train mean / std; AdamW, 30 epochs, batch
1,024, lr 1e-3, weight decay 1e-4; no tuning on the scored histories).
Targets: (a) the input token at the same position, (b) the input token at the
previous position. Classes: tokens occurring as targets in the 80 training
histories; a scored token outside them counts as wrong (its share is reported).

**Reported.** Top-1 accuracy per layer on the 20 held-out histories for (a)
all tokens, (a) tokens containing a digit, (b) all tokens; the majority-class
floor; the out-of-vocabulary share.

**Use.** The highest of the tested layers whose current-token accuracy, all
and digits, is within 2 points of layer 0's is the default read layer for the
reader's pre-registration. No other decision depends on this step.

**Prediction stated in advance.** Current token: layer 0 near the OOV ceiling,
layers 7 and 10 within 2 points of it, layer 14 slightly lower, layer 21
clearly lower. Previous token: well above the floor from layer 7 on, below the
current-token accuracy.

*Outcome (2026-12-09).* Current token, all / digits: layer 0 88.2 / 100
(OOV ceiling 88.2), layer 7 80.1 / 99.1, layer 10 76.2 / 97.9, layer 14
71.8 / 96.7, layer 21 77.3 / 99.4. By the use rule no middle layer qualifies on
all tokens; on digits layers 7 and 21 do. A post-hoc split shows tokens seen
20+ times in training are 97–99% recoverable at every middle layer and the
shortfall is in rare tokens. Prediction missed for all tokens at layers 7 and
10, wrong for layer 21. Layer 7 is the best middle layer on every measure.
Details: `RESULTS.md` "stage 4, step 0".

## Stage 5: the cell memory with the history also in context (pre-registered 2026-12-09, before any run)

**Why.** The maintainer's proposal: keep the stage-2 architecture that failed
as a memory (SessionWriter → 8 cells per session → readers in the last 4
layers, application LoRA) but leave the full history in the prompt, and see
whether the memory path helps the model retrieve information from the history
as is. Stage 4 (a reader over layer-7 states) is stalled by the user.

**Run.** Mode `qa-context` of `train_stage2.py`: the step-B recipe unchanged
(init from `stage2-copy`, answer loss on `train_targets_v1.json` plus the copy
loss with weight 1, 20 epochs, lr 5e-5, batch 4, seed 0, every trainable
part of the memory model trained) except that the prompt is the official
template with the history in context, as for the LoRA control; train histories
whose prompt exceeds 8,192 tokens are skipped, as for the control (215
questions). Memory written per session as in step B and read in every forward
pass. Mean train / validation answer loss and the record cosine across sessions
logged every epoch. Run with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (memory fragmentation; no effect on the computation). Checkpoint selection exactly as for the LoRA control (best
validation automatic metric every 150 steps), because the control's 61.0 was
selected that way; changing the rule for one arm would bias the comparison.

**Test conditions** (100 test questions, history in the prompt in all of them,
same checkpoint, judged with the stage-0 rules): (i) **own** — the history's own
records; (ii) **null** — zero records; (iii) **shuffled** — the records of
another test history with the same number of sessions. References: untrained
1.7B 57.0 (stage 0), LoRA control 61.0 (history in context, 262,144 trainable
parameters; this run trains about 46.5 M).

**Reported.** Judged accuracy per condition and type; paired differences with
95% bootstrap CIs (10,000 resamples, seed 20261111): own − null, own −
shuffled, own − LoRA control, own − untrained; the training curve; the record
cosine.

**Criteria (pre-declared).** The memory path **helps retrieval** if own − null
≥ +5 with CI > 0 **and** own − shuffled ≥ +5 with CI > 0 (the record's content
matters, not just its presence). If own ≈ null ≈ shuffled (all pairwise
differences within ±3 or CIs including 0), any change against 57.0 is
attributed to the extra trainable parameters, not to memory. Own − LoRA control
is reported as the question whether this architecture beats plain fine-tuning
with the same data; it is not a criterion.

**Prediction stated in advance.** The writer still pools: record cosine across
sessions > 0.99 throughout. Own, null and shuffled within ±3 of each other;
own between 52 and 63. The memory path does not help retrieval.

**Amendment (2026-12-09, during the run, before any test output).** The run
stopped with a CUDA out-of-memory error at about step 785 (epoch 14 of 20),
during one combined backward pass of answer loss plus copy loss (22.1 GB
allocated). Validation by the automatic metric up to then: 0.42, 0.44, 0.43, 0.43,
0.43 (steps 150–750; best step 300). Changes, then resumed to finish the 20
epochs as registered:
- The backward pass is split in two: the answer loss first, then the copy loss.
  The gradient is the same sum and the answer graph is freed earlier. This
  affects only float rounding order.
- **Deviation.** The validation at step 750 overwrote `last.pt` while
  `last-state.pt` (optimizer, schedule, data order) was from step 742, the end
  of epoch 13. The resume therefore replays steps 742–749 on weights that
  already had them, at lr ≈ 1.4e-5: 8 extra updates out of 1,060. The bug is
  fixed; a mid-epoch validation no longer writes `last.pt`.

The first run's log and config are kept as `log-run1.jsonl` / `config-run1.json`.
`log.jsonl` continues in place.

**Outcome (2026-12-09; RESULTS.md "stage 5").** Judged test accuracy: own 60,
null 56, shuffled 59 (LoRA control 61, untrained 57).
- own − null: +4.0 [−1.0, +10.0]
- own − shuffled: +1.0 [0.0, +3.0]
- own − LoRA control: −1.0 [−5.0, +3.0]

The "helps retrieval" criterion is not met. Own ≈ null ≈ shuffled, so the
+3 over untrained is attributed to the extra parameters. The record cosine
stayed at 0.9995–0.9997 throughout. The prediction held except that own −
null came out at +4 against the predicted ±3 (CI includes 0). The tested
checkpoint is from step 300, before the crash, so the resume deviation does
not affect it.

## Stage 6: four runs from the same initialization (pre-registered 2026-12-10, before any run)

**Why.** Stage 5 started from the step-A copy checkpoint, which failed gate G,
and kept its trained LoRA, so it could not separate what the memory does from
what the LoRA does. The user asked for four runs trained from scratch with the
same seed, so that every part shared between runs starts from identical
weights:

| run | output dir | history in prompt | memory (writer + readers) | LoRA (r8, q/o, layers 24–27) | trainable |
|---|---|---|---|---|---|
| 1 | `stage6-lora-ctx` | yes | not used | trained | 262,144 |
| 2 | `stage6-mem-ctx` | yes | trained | frozen at init (adds exactly 0) | 46,244,868 |
| 3 | `stage6-mem-lora-ctx` | yes | trained | trained | 46,507,012 |
| 4 | `stage6-mem-noctx` | no (question only) | trained | frozen at init (adds exactly 0) | 46,244,868 |

**Same start.** Every run builds the same full model (`build_model`, LoRA rank
8) after `torch.manual_seed(0)`, so the writer, readers and LoRA have
identical initial weights in all four. A run that does not train a part
freezes it: the LoRA's up-projection is initialized to zero, so a frozen LoRA
adds nothing, and in run 1 the memory is never read. Data order is also
identical across runs (python RNG seed 0; no copy loss draws).

**Recipe (identical for all four).** Answer loss only on
`train_targets_v1.json` (no copy loss: step A's copy objective failed and is
dropped). lr 1e-4 (the control's), 20 epochs, batch 4, lr floor 0.05, seed 0.
The same 215 training questions (histories over 8,192 tokens dropped in all
four, via `--filter-context` in run 4). Mean train / validation answer loss
and, for the memory runs, the record cosine across sessions are logged every
epoch. The validation automatic metric is logged every 150 steps for
monitoring only. **No checkpoint selection:** the final checkpoint (`last.pt`,
end of epoch 20) of each run is tested, so the string metric does not pick
anything. Run with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

**Test** (100 test questions, judged with the stage-0 rules). Run 1: one
condition. Runs 2, 3, 4: **own** / **null** / **shuffled** records, as in
stage 5. References: untrained 1.7B 57.0; stage-2 LoRA control 61.0;
stage-5 60 / 56 / 59.

**Criteria (pre-declared; 95% paired bootstrap CIs, 10,000 resamples, seed
20261111).**
- **A. The memory carries the session (each of runs 2, 3, 4).** Own − null ≥
  +5 with CI > 0 and own − shuffled ≥ +5 with CI > 0.
- **B. The memory adds to LoRA.** Run 3 own − run 1 ≥ +5 with CI > 0.
- **C. Memory alone, with the history in context, beats the frozen model.**
  Run 2 own − untrained ≥ +5 with CI > 0.
- Also reported, with no threshold:
  - run 1 − untrained;
  - run 1 − stage-2 control (same recipe except checkpoint selection);
  - run 3 own − run 2 own (what the LoRA adds when the memory is there).

**Prediction stated in advance.**
- The writer pools without the copy loss too: record cosine > 0.99 in runs 2,
  3, 4 throughout.
- A fails in all three runs (own, null and shuffled within ±3 or CIs
  including 0).
- Run 1 lands between 55 and 65.
- Run 3 own is within ±4 of run 1, so B fails.
- Run 2 lands between 50 and 62, so C fails.
- Run 4 lands between 3 and 20 (question only, as in step B).

**Outcome (2026-12-10; RESULTS.md "stage 6").** Judged test accuracy:
- run 1 (LoRA, history) 61;
- run 2 (memory, history) own 60 / null 56 / shuffled 60;
- run 3 (memory + LoRA, history) own 62 / null 58 / shuffled 62;
- run 4 (memory, no history) own 5 / null 7 / shuffled 4.

A is not met in any run: own − shuffled is 0.0, 0.0 and +1.0, and own − null
is at most +4 with a CI that includes 0. B is not met: +1.0 [−5.0, +7.0]. C
is not met: +3.0 [−2.0, +8.0]. The record cosine stayed between 0.992 and
0.999 in all three memory runs. Every prediction held. Trained from scratch
without the copy objective, the writer still makes the same record for every
session.

## Stage 7: writers whose cells differ by construction (pre-registered 2026-12-14, before any run)

**Why.** In stages 1–6 the pooled `SessionWriter` wrote the same record for
every session: its attention over a session is uniform, so each cell is the
session mean, and the 8 cells receive identical gradients, so training never
separates them. Stage 7 asks whether a record built from Qwen's own states can
carry a session *at all* when the cells cannot collapse by construction. This
is a diagnostic rung, not a proposed memory design: the turn writer below
grows with the dialogue. It bounds what records made from these states can
carry. If it fails, no smaller record made from the same states would pass;
if it passes, compressing its cells into a fixed budget is the next stage. On
this benchmark a memory can at best replace the context (the 1.7B scores
54–57 with the full history in the prompt), so stage 7 tests memory against
context, not memory against the 4B model.

**Writers.** Reader, LoRA, copy objective, data and everything else as in
stage 2, step A. Pooled path unchanged; the writer is selected with
`train_stage2.py --writer {pool,turn,chunk}` and stored in `config.json`.
- **T, turn cells.** One cell per turn of the session, user and assistant
  alike, no role rule. Cell j = LayerNorm(W·LN(h_j) + e_turn(j) + e_session(k)),
  then + MLP, then the key and value projections; h_j is Qwen's hidden state
  at the last token of turn j, located from the character offsets of the
  rendered `\n\n{role}:` markers (the turn before a marker ends at the
  character before it; the last turn ends before `<|im_end|>`; in a session
  cut at 6,144 tokens the last kept token ends the last kept turn). Cells per
  session = number of turns (2–32 on the split, median 12 on test; padded
  cells masked). 4,096 bytes per cell in bf16, so a median session is about
  48 KB, 3.5× its text.
- **C, chunk cells.** The stage-2 `SessionWriter`, 8 cells, except that cell
  i attends only to the i-th of 8 contiguous, equal-length chunks of the
  session's tokens. Fixed size, 32 KB per session. It cannot collapse by
  symmetry, but each cell still pools about 400 tokens.
- **Source layer.** The last layer, as in stages 1–6. One secondary run of T
  from layer 7, where stage 4 found exact tokens most readable.

**Step A, the gate.** Three copy runs, each exactly the stage-2 step A recipe
(571 train sessions, 10 epochs, AdamW lr 1e-4, one session per step with 4-step
accumulation, user-turn weight 4, bf16, seed 0, checkpoint = best own-record
user-turn loss on validation): `stage7-turn` (T, last layer), `stage7-chunk`
(C, last layer), `stage7-turn-l7` (T, layer 7). All three run regardless of
each other's outcome. Gate G unchanged: on the 183 validation sessions,
user-turn token accuracy own − null ≥ +10 points and shuffled − null ≤
0.2 × (own − null). Reference, the pooled writer: own 64.6 / null 58.7 /
shuffled 64.5 (failed). Added per-epoch diagnostics: mean cosine between the
cells of one session and between cells of different sessions.

*Predictions (stated before the runs).* T at the last layer passes G with own
− null between +10 and +25 points and shuffled − null at most +2. C fails G
(own − null below +10). T at layer 7 is level with or above T at the last
layer.

**Step B, only for a writer that passes G** (the one with the largest own −
shuffled gain if several pass): answer training with the history only in
memory, the stage-2 step B recipe (`--mode qa --init <gate run> --targets
train_targets_v1.json`, 20 epochs, lr 5e-5, batch 4, copy loss kept at weight
1, seed 0), tested at the **final** checkpoint (`--weights last.pt`, no
selection) under own, null and shuffled records on the 100 test questions,
judged with the stage-0 rules. Criterion A as in stage 6: own − null ≥ +5
with CI > 0 and own − shuffled ≥ +5 with CI > 0. References: stage 2 step B
7 / 8 / 11 and stage 6 run 4 5 / 7 / 4 (own / null / shuffled); untrained
1.7B with the history in the prompt 57. *Prediction:* if G passes, own
lands between 10 and 30, and shuffled is within 3 of null.

**Stop rule.** If no writer passes G, no answer training and no judging
follow; the finding is that neither one frozen state per turn nor
chunk-restricted pooling carries a session's text to its own reader.

**Outcome (2026-12-14; RESULTS.md "stage 7").** No writer passed G; the stop
rule applied, so step B was not run and nothing was judged. Best checkpoints,
user-turn token accuracy on validation, own / null / shuffled:
- T, last layer: 64.9 / 58.6 / 64.9 (own − null +6.3, shuffled − null +6.3);
- C: 64.6 / 58.7 / 64.6 (+5.9, +5.9);
- T, layer 7: 64.8 / 58.4 / 64.7 (+6.4, +6.4);
- pooled writer, stage 2, for reference: 64.6 / 58.7 / 64.5 (+5.9, +5.8).

The turn cells no longer collapse: cosine between the cells of one session
fell from 0.68 to 0.46 over training (C: 0.87). But cells of different
sessions are just as similar (0.49; C 0.88), and another session's record
gives the reader exactly what its own record gives. Predictions: T at the
last layer passing G was wrong; C failing G held; T at layer 7 level with T at
the last layer held (both fail by the same margin). Deviation: the copy mode
of `train_stage2.py` logs the per-step batch loss and a 40-session train
probe, not the mean loss over all 558 training sessions per epoch, which the
standing rule for training runs asks for (RESULTS.md "stage 7", Deviations).

### Stage 7, diagnostic D: is the turn's content in the cells? (added 2026-12-14, after the gate runs, before this measurement)

Not part of the pre-registration above; asked by the user after the gate
failed. The gate shows that the reader gets nothing session-specific from the
turn cells. D separates two explanations: the content is **absent** from the
cells, or it is **present and the reader does not use it**. No training of
Qwen or the writer; only a ridge probe is fitted. For each of `stage7-turn`
and `stage7-turn-l7` (`best.pt`), one frozen Qwen pass over the 558 train and
178 validation sessions (distinct texts, the sets training used; the 571 /
183 above count shared sessions twice), at the run's source layer. Per turn, four vectors:
1. **turn mean** (positive control): Qwen's state averaged over the turn's
   tokens;
2. **turn end**: Qwen's state at the turn's last token, the writer's input;
3. **untrained cell**: [key; value] of a randomly initialised turn writer
   (`torch.manual_seed(0)`);
4. **trained cell**: [key; value] of the trained writer, what the reader
   attends to.

Target per turn: the IDF-weighted mean of Qwen's input embeddings of the
turn's content tokens (role marker excluded; IDF from the train turns). Two
measures on the validation turns:
- **Content retrieval.** A ridge map from vector to target is fitted on the
  train turns (λ from {1, 10, 10², 10³, 10⁴}, chosen by top-1 on 20% of the
  train sessions held out, then refitted on all train turns). For every
  validation turn, its predicted target is compared by cosine with the true
  targets of all validation turns. Reported: top-1 and top-10 accuracy, median
  rank (chance top-1 = 1/N, N about 2,100), top-1 among the turns of the same
  session only (chance = mean 1/turns), and top-1 by role.
- **Same-session neighbour.** For every validation vector (centred on the
  train mean), is its nearest other vector by cosine from the same session?
  Chance = mean (turns − 1)/(N − 1). Also the plain cosine within / across
  sessions, as logged in training.

*Reading, fixed now.* Trained cells **carry the content** if their top-1
retrieval is ≥ 10× chance and ≥ half that of the turn-end states; **do not
carry it** if top-1 ≤ 3× chance; in between, partly. If the turn-end states
themselves are ≤ 3× chance while the turn mean is far above, the content is
not at the turn end, and the choice of state, not the writer or reader, is the
bottleneck.

*Predictions.* Turn mean: top-1 ≥ 30%. Turn end: top-1 between 2% and 20%.
Trained cells: within a factor of 2 of the turn end (the writer is a
near-invertible map of one state, so it keeps what the state has), so the
reading would be "present, not used by the reader". Same-session neighbour
well above chance for turn end and cells.

Code: `diagnose_records.py <turn checkpoint>` (the turn-writer branch),
writing `<checkpoint>/record-diagnosis.json`.

**Outcome D (2026-12-14; RESULTS.md "stage 7", diagnostic D).** The content
is in the cells. Top-1 retrieval of a turn's own content among 2,041
validation turns (chance 0.05%), last layer / layer 7: turn mean 94.0 / 97.7,
turn end 32.8 / 41.0, untrained cell 25.6 / 31.4, trained cell 24.7 / 29.1.
Trained cells are about 500× chance and 75% / 71% of the turn end, so by the
rule above they carry the content, and the reader does not use it.
Predictions: turn mean ≥ 30% held; turn end 2–20% was wrong (higher);
trained cells within a factor of 2 of the turn end held; same-session
neighbour above chance held (trained cells 12.8% / 8.3% against 0.53%). The
first run stopped at a session-count check before any measurement (558 / 178
distinct sessions, not 571 / 183); rerun unchanged otherwise.

## Stage 8: readers early in the network (pre-registered 2026-12-14, before any run)

**Why.** Diagnostic D of stage 7 found that the turn cells hold each turn's
content (a linear probe picks a turn's own content out of 2,041 from its cell
in 25–29% of cases, about 500× chance), yet the gate runs gained nothing from
a session's own cells over another session's. So the reading side fails. In
stages 1–7 the readers (and the application LoRA) sat after Qwen's last four
layers, 24–27: memory added there has one to four layers left to become the
next token. The one memory in this project that read content, #24's sidecar,
injects after blocks 0–3. Stage 8 moves the readers and changes nothing else.

**Runs.** Writer T (one cell per turn) from layer 7, the stage-7 writer whose
cells kept user turns best (diagnostic D: user-turn top-1 47% against 31% from
the last layer). Readers and application LoRA (rank 8, q/o) after:
- `stage8-read0-3`: layers 0, 1, 2, 3 (as #24);
- `stage8-read12-15`: layers 12, 13, 14, 15 (to tell "early" from "not at the
  end").

Everything else is the stage-2 / stage-7 step-A recipe: 558 distinct train
sessions, 10 epochs, AdamW lr 1e-4, 4-session accumulation, user-turn weight
4, bf16, seed 0, checkpoint = best own-record user-turn loss on the 178
validation sessions. Gate G unchanged (own − null ≥ +10 points of user-turn
token accuracy and shuffled − null ≤ 0.2 × (own − null)). Reference, the
same writer with readers at 24–27 (`stage7-turn-l7`): 64.8 / 58.4 / 64.7.
New in the log, fixing the stage-7 deviation: after every epoch, without
updates, the mean copy loss and user-turn loss / accuracy over all 558 train
sessions with their own records. Smoke test (12 steps): peak 15.4 GB, 3 s
per step as in stage 7; about 2.4 h per run.

*Predictions (low confidence).* `stage8-read0-3` passes G: own − null
≥ +10 with shuffled − null ≤ +2. `stage8-read12-15` lands between stage 7
and `stage8-read0-3` in own − null. In both runs, own − shuffled is larger than
in any stage-7 run (> +0.1 point).

**Step B, only for a run that passes G** (the larger own − shuffled if both
pass): the stage-7 step-B recipe (answer training with the history only in
memory, `--init`, 20 epochs, lr 5e-5, batch 4, copy loss weight 1, seed 0;
final checkpoint; own / null / shuffled on the 100 test questions, judged;
criterion A: own − null ≥ +5 with CI > 0 and own − shuffled ≥ +5 with CI >
0). Not started automatically: the gate results are reported to the user
first (`run.sh 8b`).

**Stop rule.** If neither run passes G, the frozen-Qwen cell memory on this
bench ends with stage 8: cells that hold the content are not read by
cross-attention readers early, in the middle or late, under the copy
objective. The findings go to #31.

**Outcome (2026-12-15; RESULTS.md "stage 8").** Neither run passed G.
Readers after layers 0–3: own 66.4 / null 58.3 / shuffled 66.3 (own − null
+8.1, shuffled − null +7.9); after 12–15: 66.6 / 59.4 / 66.5 (+7.2 / +7.1);
reference 24–27: 64.8 / 58.4 / 64.7 (+6.4 / +6.4). Own − shuffled ≤ +0.17 at
every epoch of both runs. The full-train mean copy loss fell from 1.149 to
1.095 (0–3) and from 1.124 to 1.059 (12–15), flat from epoch 6; cell cosine
within ≈ across at every epoch (0.97 → 0.81 and 0.95 → 0.69). Predictions:
`stage8-read0-3` passing G was wrong; `stage8-read12-15` between the two held,
trivially; own − shuffled > +0.1 held by a hair (+0.13, +0.11; 60–80 tokens of
58,425), within noise. Step B not run. **Stop rule applied:** the frozen-Qwen
cell memory on this bench ends with stage 8; the findings go to #31. GPU: 2.9 h
and 2.8 h (the ten full-train passes included; the 2.4 h estimate left them out).

## Post-stop diagnostics E and F (requested in #16 on 2026-12-15; pre-registered 2026-12-16, before any run)

**Why.** The stop rule of stage 8 ended training on this bench. On
2026-12-15 the author of #16 raised two measurement questions about the
stage 7–8 results that need no training: diagnostic D recovers a turn's bag
of words from its cell, not whether the cell keeps an exact value such as
"25 minutes" against "27 minutes" (her point 2); and the null condition
zeroes keys and values but leaves the readers' biases, so "null" is not "no
reader" (her point 3). Both are answered from the existing checkpoints with
frozen Qwen: no parameter is trained, nothing is generated or judged, the
test partition is not touched. This is not a new stage; the stop rule stands.

**Diagnostic E: does a turn cell keep the exact value of a number?**
Checkpoints: `stage7-turn` (writer from the last layer), `stage7-turn-l7`
and `stage8-read0-3` (writer from layer 7), `best.pt`. Turns considered:
those whose content holds exactly one number of 1–4 digits (regex
`(?<!\d)\d{1,4}(?!\d)`; turns with no number or with several, such as dates
or decimals, are excluded); the last turn of a session cut at the token cap
is excluded. Per turn, the four vectors of D (turn mean, turn end, untrained
cell, trained cell). Three measures:
- **E1, sensitivity.** For up to three such turns per validation session
  (user turns first), the session is re-encoded with the number's last digit
  replaced by another digit (seed 20261216) and that turn's vectors are
  compared with the original's: the cosine between the original and the
  modified vector, against the mean cosine between the original vector and
  the session's other turns; and the displacement ratio
  ‖v_A − v_B‖ / mean ‖v_A − v_other‖. A vector that does not move (cosine
  ≈ 1, ratio ≈ 0) has lost the value.
- **E2, last-digit readout.** A ridge map (the D recipe: standardised
  features, λ from {1, 10, 10², 10³, 10⁴} chosen on the held-out 20% of
  train sessions, refit on all train turns) from the vector to the one-hot of
  the number's last digit, fitted on the train turns with one number and
  scored by top-1 on the validation turns with one number (original
  sessions). Chance: the share of the most frequent digit, and 10% uniform.
  Also by role.
- **E3, paired discrimination.** On the E1 pairs, the E2 map must rank the
  true last digit above the pair's other digit, for the original vector and
  for the modified one (chance 50%); also the share of pairs where both are
  right (chance 25%).
- **E3b, direction of the change** (amendment 2026-12-16, after the smoke
  test on 15 validation sessions, before the full run). In the smoke test the
  original and the modified vector scored almost alike (cosine > 0.999), so
  E3 came out at exactly 50% for every vector: whichever digit the context
  favours wins for both vectors of a pair. E3b removes the context's share:
  for each pair, the change of the map's score from the original to the
  modified vector must be larger for the new digit than for the old one
  (chance 50%). Prediction: above 60% for the turn end and the trained cell
  on user turns. E3 is kept as pre-registered.
- **Robustness of E3b** (post hoc, 2026-12-16, added after the first full
  run and before a rerun of E that changed nothing else). In the full run the
  E2 readout scored below the majority digit for every vector, including the
  positive control, so the λ it chose for E3b is not trustworthy. Two numbers
  that do not depend on that choice: E3b for every λ of the grid, each map
  fitted on all train turns, reported with its maximum (an optimistic bound);
  and, for Qwen's own states only, a readout-free check: the sign of the
  cosine between the displacement (original → modified) and the difference of
  the two digits' input embeddings (chance 50%).

*Reading, fixed now.* The trained cell **keeps the value** if E2 is ≥ 3× the
majority-digit chance and E3 ≥ 70%; **loses it** if E2 ≤ 1.5× chance or E3
≤ 55%; partly in between. The comparison with the turn-end state says
whether a loss is the writer's (cell far below the end state) or the state's
(the end state itself near chance). E does not test bindings, negations or
temporal relations.

*Predictions.* Turn end at layer 7: E2 30–60% on user turns, lower on
assistant turns (the number sits further from the turn's end); E3 ≥ 70%.
Trained cells: within a factor of 2 of the turn end on E2, E3 ≥ 60%;
untrained ≈ trained. E1: the cosine between the original and the modified
vector above 0.9 for all four vectors (one digit moves a 2,048-dimensional
state little), displacement ratio below 0.3, and the value nevertheless read
by the linear map. Expected reading: the value is present in the cell, in a
small component, which keeps the stage-7 conclusion (present, not used) in a
narrower form than D stated it.

**Diagnostic F: the gate without the readers.** For each of the five stage
7–8 checkpoints (`best.pt`), on the 178 validation sessions, user-turn token
accuracy and loss under: own / null / shuffled records (recomputed from the
checkpoint; must match `best.json` within bf16 noise, ±0.2 points); readers
off with the application LoRA on (the readers' residual add removed, so no
bias path); readers off and LoRA off (plain frozen Qwen; the same number for
every checkpoint).

*Reading, fixed now.* null − (readers off, LoRA on) is the readers' bias
path; (readers off, LoRA on) − (both off) is the LoRA's own gain; own − null
stays the record-dependent part. Own ≈ shuffled is unchanged by F, so the
stage 7–8 conclusion stands whatever the bias path is worth; F only says how
the "+6–8 points of any record" splits.

*Predictions.* Bias path between −1 and +2 points; LoRA gain between 0 and
+3 points; frozen Qwen 55–59%. Any record's gain over "readers off, LoRA on"
is then 5–10 points, the same for own and shuffled.

Code: `diagnose_records.py <checkpoint> --values` (E, turn writers) and
`--conditions` (F), writing `<checkpoint>/record-diagnosis-values.json` and
`record-diagnosis-conditions.json`; both in `run.sh diag`. GPU: about 10 min
per checkpoint for E, 5–8 min for F.

**Outcome F (2026-12-16; RESULTS.md "Post-stop diagnostics E and F").** The
recomputed own / null / shuffled equal `best.json` to four decimals for all
five checkpoints. The bias path is zero: null − (readers off, LoRA on) is
−0.04, −0.04, +0.01, −0.04, +0.02 points, and the user-turn losses of the two
conditions agree to three decimals. The LoRA alone adds +0.6 to +1.6 points
over frozen Qwen (57.78%). So the +6–8 points that any record gives come
from reading a real record's cells, whichever session's: the readers use the
component shared by every cell (diagnostic D found it), not their biases.
Own − shuffled unchanged (≤ +0.13). All five predictions held. GPU: 5 min per
checkpoint.

**Outcome E (2026-12-16; RESULTS.md same section).** The exact value is not
in the writer's input. Validation turns with one number: 167 (148 user);
pairs 157; majority-digit chance 40.7%. E2 failed as a test: every vector,
the turn mean included, scored below that baseline (17–30%), so there the
readout, not the cells, is the limit. E3 was blind (about 50% everywhere), as
the amendment said. E3b: when one digit changes, the turn-mean state moves
toward the new digit in 98.7% of pairs at layer 7 (81.5% at the last layer);
the turn-end state in 40.1% / 47.8%, the untrained cells in 45.9% / 51.6%,
the trained cells in 49.7% / 45.2% (`stage8-read0-3`: 47.8%): chance. E1:
cosine original–modified 0.9995–1.0000 for every vector; displacement ratio
0.03–0.05 for the states and the untrained cell, 0.008–0.014 for the trained
cell. Robustness: no λ of the grid raises the end state or a cell above 57%
(optimistic bound) while the turn mean stays at 82–99%; the readout-free
alignment of the end state's displacement with the digit embeddings is
53.5% at layer 7 (chance) and 68.2% at the last layer. By the rule above the
loss is the state's, not the writer's. Predictions: E1 and untrained ≈
trained held; E2 (turn end 30–60%), E3 (≥ 70%) and E3b (≥ 60% for the end
and the trained cell) were wrong, and the expected reading "present in a
small component" is not supported. Deviations: the first run failed on
`stage8-read0-3` (default reader layers; fixed and rerun); the rerun with the
robustness numbers reproduced every first-run number exactly; it was stopped
once by the tool environment for low system memory before the stage-8
checkpoint and completed after memory was freed. GPU: 3.5 min per checkpoint.

## Files

- `run.sh <stage>` — every command of stages 0–6 in the order they were run
  (`0 1 2 2b 3 4 5 6`), and `analyze` for all analysis tables; arguments as
  recorded in each run's `config.json` and queue log. Judging stays manual
  (Claude with the stage-0 rules, `judge.py`).
- `pack_records.py pack|unpack` and `records/runs.jsonl` — the packed small
  records of every run (one JSON line per file, the issue-6 format).
- `make_data.py split|targets` — freezes the stage-2 split (`split_v1.json`,
  question ids, counts, source hash) and writes the model-format answer
  targets for the train partition (`train_targets_v1.json`, data check D fix).
- `common.py` — code shared by all scripts: prompt templates, history
  rendering, memory writing, model building, partition loading, the copy
  objective (chunked loss, user-turn weights), gate metrics and the two
  automatic metrics (`auto_correct_stage1` for stage 1, `auto_correct` from
  stage 2 on).
- `train_stage2.py` — modes `lora-context` (control), `copy` (step A and the
  gate), `qa` (step B), `qa-context` (stages 5–6: memory with the history in
  the prompt); `--freeze-lora` (LoRA frozen at its zero-output init),
  `--filter-context` (the 8,192-token history filter in `qa` mode),
  `--aux-weight` (copy-loss weight; 0 in stage 6); since 2026-12-08 it logs
  the mean answer loss over all train questions and the record cosine across
  sessions at the end of every epoch (`--train-loss-every`, on by default;
  standing rule for every training run in this repository).
  `eval_stage2.py` — the test conditions on the split (`--weights last.pt`
  tests the final checkpoint instead of the selected one).
  `diagnose_records.py` — are the written records session-specific, and what
  does the writer's attention pool; for turn writers, diagnostic D (is the
  turn's content in the cell); `--values` and `--conditions`, the post-stop
  diagnostics E (does the cell keep a number's exact value) and F (the gate
  with the readers switched off).
- `analyze.py stage0|stage1|stage2|stage5|stage6` — every analysis table:
  judged accuracies, paired bootstrap CIs, gates and the pre-declared
  criteria of each stage, per-epoch curves (stage 6:
  `runs/issue-16/stage6-analysis.md`).
- `gen_dialogues.py` — the authored material for the stage-1 generator
  (domains, fact schemas, phrasings, assistant replies) and the generator
  that composes training and validation histories with labels.
- `session_memory.py` — `SessionWriter` (R pooled cells per session with an
  ordinal embedding), memory assembly helpers (stage 1).
- `train_stage1.py` — trains the sidecar (or the full-context LoRA control)
  on the generated histories; `eval_stage1.py` — runs the LongMemEval
  conditions and writes `gen-<condition>.jsonl` in the stage-0 record format.
- `run_generation.py` — builds the prompts, runs one model on all questions,
  writes `runs/issue-16/gen-<model>-<prompt>.jsonl` and a `.meta.json` with
  revisions, versions, data hash and settings; resumable.
- `judge.py` — the official rubric per type (text copied from `evaluate_qa.py`);
  `batch` prints judging batches, `check` validates a judgment file against
  its generation file, `audit` prints the stratified human-audit sample.
- `spotlight.py` — stage 3: an oracle additive bias on the attention logits
  from question/answer positions to the labelled evidence turns, frozen
  model, no training. `probe_layers.py` — stage 4, step 0: linear probes from
  a history position's hidden state (layers 0/7/10/14/21) to the input token.

**Scripts merged on 2026-12-14, after all runs** (the code as run is the
first commit of this folder). No change in behaviour: each former script's
code is unchanged inside one function or section of the new file, and only
names that clashed were renamed. Checked on the committed records: every
`analyze.py` subcommand writes byte-identical tables to its former script,
`make_data.py` rewrites both data files byte for byte, `gen_dialogues.py`
rewrites the 107 MB stage-1 dialogues byte for byte, and every name the
training and evaluation scripts import has unchanged source. The stage
texts above and in `RESULTS.md` keep the old names; the mapping is:

| former file | now |
|---|---|
| `stage1_common.py`, `stage2_common.py` | `common.py` (stage-1 `auto_correct` / `REFUSAL_PATTERNS` renamed `auto_correct_stage1` / `REFUSAL_PATTERNS_STAGE1`) |
| `analyze.py` (stage 0), `analyze_stage1.py`, `analyze_stage2.py`, `analyze_stage5.py`, `analyze_stage6.py` | `analyze.py stage0`, `stage1`, `stage2`, `stage5`, `stage6` |
| `make_split.py`, `make_targets.py` | `make_data.py split`, `make_data.py targets` |
| `dialogue_content.py`, `gen_dialogues.py` | `gen_dialogues.py` |
| `runs/issue-16/run_stage5.sh`, `run_stage6.sh` and the commands in the docs | `run.sh` |

The training and evaluation scripts changed only in their import lines and
one help string.

## Reproduction

```bash
P=experiments/issue-16-sequential-memory
$P/run.sh 0 1 2 2b 3 4 5 6     # all runs (GPU), then judge every gen-*.jsonl with the stage-0 rules
$P/run.sh analyze              # every analysis table
# without a GPU, from the committed records:
.venv/bin/python $P/pack_records.py unpack && $P/run.sh analyze
```

Each stage's own commands are also in its Reproduction block in `RESULTS.md`.
