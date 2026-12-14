# Issue #16: overview of stages 0–6 (written 2026-12-11; each stage's record follows below, unchanged)

Scripts were merged into fewer files on 2026-12-14, after all runs, with no
change in behaviour (README, "Files", has the mapping and the checks). The
Reproduction blocks below use the new commands; the stage texts keep the
script names they were written with. `run.sh` holds every command, and
`records/runs.jsonl` the configs, logs, model answers and labels behind every
number (`pack_records.py unpack`, then `run.sh analyze`).

| stage | question | headline (judged with the stage-0 rules; 95% paired-bootstrap CI) | section |
|---|---|---|---|
| 0 | Is there a 1.7B → 4B gap with the full oracle history in context? | Yes: 54.0 vs 71.6 on all 500, +17.6 [+13.2, +22.0]; in multi-session, temporal, knowledge-update and abstention, not single-fact recall. | "stage 0" |
| 1 | Do per-session records trained on generated dialogues work on LongMemEval? | No: 3.8 with own records, 8.0 with a zero record, 54.0 with the history in context; the LoRA control trained on the generated data falls to 28.6. | "stage 1" |
| 2 | Custom split, a reconstruction gate, model-format targets | Gate failed: own record = another session's record for reconstruction; records identical across sessions (cosine 0.9998), the writer is mean pooling. Data path fixed: LoRA-in-context control 61.0, +4.0 [−2.0, +10.0] over the untrained 57.0. | "stage 2" |
| 2 B | Answer training with the history only in memory (20 and 100 epochs; from the copy checkpoint and from scratch) | 7.0 own / 8.0 zero / 7–11 another session's; record cosine ≥ 0.9986 throughout. | "stage 2, step B", "long run" |
| 3 | How much of the gap is *finding* the evidence? (oracle attention spotlight) | +4.0 [−2.0, +11.0] over no spotlight: not significant; the deficit is in using the evidence. | "stage 3, step 0" |
| 4 | Are Qwen's middle-layer states a readable copy of the input? | Layer 7: 80.1% of tokens and 99.1% of digits recoverable (layer 0: 88.2 / 100); rare tokens are lost. | "stage 4, step 0" |
| 5 | The cell memory with the history also in the prompt (from the copy checkpoint) | own 60 / zero 56 / another session's 59; LoRA control 61; cosine 0.9995–0.9997. | "stage 5" |
| 6 | Four runs from one initialization, answer loss only, final checkpoints | LoRA 61; memory 60/56/60; memory + LoRA 62/58/62; memory without the history 5/7/4; untrained 57. Criteria A, B, C all not met; cosine 0.992–0.999. | "stage 6" |

One-line conclusion: the `SessionWriter` cell memory writes the same record for
every session under every objective tried, so it carries nothing; with the
history in the prompt, every trained variant is within noise of the LoRA
control. The 1.7B–4B gap on these histories is real and lies in combining,
dating and counting facts the model can already see. Caveats are in each stage
section; decisions in `docs/decisions.md`.

# Issue #16, stage 0: the 1.7B vs 4B gap on LongMemEval oracle histories

Date: 2026-12-04. Protocol: `README.md` (pre-registered the same day, before any run).
Branch `issue-16`. Outputs and judgments: `runs/issue-16/` (gitignored).

## Answer

**The gap is clear, so the oracle setting has a target for a memory module.**
With the full history in context, Qwen3-4B beats Qwen3-1.7B by **+17.6 points
[+13.2, +22.0]** over all 500 questions, and the three categories a memory
module targets all have CIs above zero: multi-session **+27.1**,
temporal-reasoning **+27.1**, knowledge-update **+11.5**. The pre-declared
criterion (≥ +10 overall with CI > 0, and CI > 0 in at least two of the three
memory categories) is **met**.

Setting: official LongMemEval prompt (`plain` variant), sessions in date order,
Qwen chat template with thinking disabled, greedy decoding, 256 new tokens;
Qwen3-1.7B `70d244cc`, Qwen3-4B `1cfa9a72`, bf16. Judge: the official
per-type rubric applied by Claude (see "Judging"), not GPT-4o. Paired bootstrap
95% CIs over questions, 10,000 resamples, seed 20261111.

| subset | n | Qwen3-1.7B | Qwen3-4B | 4B − 1.7B [95% CI] |
|---|---:|---:|---:|---|
| all | 500 | 54.0 | 71.6 | +17.6 [+13.2, +22.0] |
| single-session-user | 70 | 85.7 | 97.1 | +11.4 [+2.9, +20.0] |
| single-session-assistant | 56 | 91.1 | 94.6 | +3.6 [−5.4, +12.5] |
| single-session-preference | 30 | 80.0 | 70.0 | −10.0 [−26.7, +6.7] |
| multi-session | 133 | 28.6 | 55.6 | +27.1 [+18.8, +35.3] |
| temporal-reasoning | 133 | 33.1 | 60.2 | +27.1 [+17.3, +36.8] |
| knowledge-update | 78 | 67.9 | 79.5 | +11.5 [+1.3, +21.8] |
| abstention (30 of the above) | 30 | 36.7 | 73.3 | +36.7 [+16.7, +56.7] |
| non-abstention | 470 | 55.1 | 71.5 | +16.4 [+11.9, +20.9] |

Outputs: mean prompt 5,878 tokens; mean output 101 (1.7B) / 89 (4B) tokens;
60 / 43 outputs hit the 256-token limit (mostly list-style answers and the
open-ended preference questions).

## What the gap consists of

Both models recall a single fact from one session well (single-session-user
and -assistant: 86–97%). The gap is in **combining facts across sessions**
(multi-session: 28.6 vs 55.6) and **ordering or dating events**
(temporal-reasoning: 33.1 vs 60.2), plus **declining unanswerable questions**
(abstention: 36.7 vs 73.3). Where the 1.7B model is wrong (230 of 500), the
judge's reasons group as:

| kind of error | 1.7B | 4B |
|---|---:|---:|
| wrong value or wrong order (the fact was there, the combination was not) | 128 | 83 |
| no answer / generic advice instead of recalling the history | 43 | 16 |
| answered an unanswerable question | 15 | 10 |
| listed the components but never gave the total, or was cut off | 14 | 13 |
| other (contradictory answers, partial lists) | 30 | 20 |

Typical 1.7B failures: the event order reversed, day counts far off (not
off-by-one), the sum of listed items missing or wrong, an abstention question
answered with a fabricated value, and, in 43 cases, a generic reply ("I don't
have access to your personal information") although the history was in the
prompt.

The preference category goes the other way (−10, CI includes 0): 4B gives
more generic advice on these open-ended prompts, 1.7B more often names the
user's specifics. n = 30, so this is weak evidence.

## Judging

The rubric texts are the official ones (`judge.py`), applied per question type
and for abstention. Two rules were applied uniformly to both models so that
they cancel in the difference:

- the official off-by-one allowance for counts of days / weeks / months in
  temporal-reasoning (e.g. "3 weeks" accepted for "2 weeks");
- an answer that lists the components but never states the asked total, hedges
  between two values, or contradicts itself, is wrong; an answer that states
  the right value and then hedges is right (it "contains the correct answer").

For abstention questions, saying that the asked information is not in the
history counts as correct, even when the model then speculates; giving a value
as if it were known counts as wrong.

Every judgment carries a one-line reason
(`runs/issue-16/judgments-<model>-plain.jsonl`). A stratified 50-item sample
(25 per model, 4 per question type, seed 20261111) with the judge's labels is
in `runs/issue-16/audit-sample.txt` for the human author's re-check;
agreement to be recorded here. Absolute numbers are not comparable with the
paper's GPT-4o-judged tables.

The secondary `cot` prompt was generated for both models but, per protocol,
not judged: the primary result is not borderline.

## Limits

- One prompt family, greedy decoding, one judge (Claude), no seeds to vary.
- Oracle histories only: 1–6 sessions (median 2), 5.7k tokens median, no
  distractor sessions. The gap measured is the gap under full in-context
  history, not under any memory interface.
- Small categories (30–78 questions) have wide CIs; the preference result in
  particular should not be read as a real reversal.
- The judge is also the experimenter's assistant; the audit sample exists to
  check its labels, and the rules above are stated so they can be contested.

## What this supports for the next stage

A Direction A module on this benchmark has a target of about 17 points
overall and about 27 points in multi-session and temporal reasoning. The gap
is not in reading single facts; it is in combining, ordering and declining.
Stage 1 (per-session records, trained on generated multi-session data,
LongMemEval as evaluation only) is designed against this target; see the
README amendment for stage 1 once added.

## Reproduction

```bash
P=experiments/issue-16-sequential-memory
.venv/bin/python $P/run_generation.py --model Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --prompt plain
.venv/bin/python $P/run_generation.py --model Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c --prompt plain
# judge with judge.py batch / check (labels in runs/issue-16/judgments-*.jsonl)
.venv/bin/python $P/analyze.py stage0 --prompt plain
```

# Issue #16, stage 1: per-session memory records on LongMemEval

Date: 2026-12-04. Protocol: `README.md`, section "Stage 1" (pre-registered
before training). Outputs: `runs/issue-16/stage1-{sidecar,lora-context}/`,
`runs/issue-16/stage1-eval/` (gitignored).

## Answer

**None of the three pre-declared criteria is met. The per-session sidecar did
not learn a record that carries the session's content, so its LongMemEval
accuracy is at or below the null-memory floor.** With sequential per-session
records the frozen 1.7B model answers 3.8% of the 500 questions (judged; 4.8%
by the automatic metric), the null memory 8.0% (judged 100-item sample; 11.0%
automatic on all 500), the full-context 1.7B model of stage 0 54.0%. The
controls agree with each other to within noise: one-shot, shuffled and
last-session records give the same answer as the sequential records on 84–92%
of the questions, and the counterfactual follow rate is 0 of 57. The failure is
in training, not on LongMemEval: on the generator's own validation split, whose
attribute values are held out from training, accuracy stayed at 12.6–14.2% at
every checkpoint while the training loss fell from 1.2 (epoch 0) to 0.45
(epoch 2). The writer/reader memorised training histories and never found a
generalising copy mechanism. The full-context LoRA control, trained on the
same generated histories with the history in context, reaches 70.5% on that
same validation split (so the generated task is learnable from context) but
**28.6% on LongMemEval, 25.4 points below the untrained 1.7B model** (54.0):
the generated data transfers negatively to the benchmark in context, which is
a second finding about the training data, separate from the memory failure.

Sidecar: 46.5M trainable parameters (writer 8 cells × 1,024, reader in the top
4 layers, LoRA r8), 4,485 steps, 3 epochs over 5,983 histories, 78 minutes,
peak 5.2 GB. Record size **32,768 bytes per session** (bf16); mean bytes read
per question 62,128 (1.9 sessions); a median oracle session is 14.5 KB of
text, so the record is 2.3× its text.

## Results on LongMemEval oracle (500 questions)

Judged = Claude with the official rubric and the stage-0 rules. For one-shot,
last-session, shuffled and counterfactual the labels are the sequential
labels where the model's answer is byte-identical to the sequential answer
(455, 462, 422 and 50 of the questions) and fresh judgments elsewhere; null is
the pre-registered 100-item stratified sample. Automatic = normalised
gold-string containment (refusal pattern for abstention) on all 500.

| condition | judged all | auto all | single-user | single-assist | single-pref | multi-session | temporal | knowledge-update | abstention (30) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sequential (primary) | **3.8** | 4.8 | 1.6 | 0.0 | 0.0 | 0.8 | 6.3 | 5.6 | 16.7 |
| one-shot | 3.6 | 4.8 | 1.6 | 0.0 | 0.0 | 0.8 | 6.3 | 4.2 | 16.7 |
| last-session | 3.6 | 4.2 | 1.6 | 0.0 | 0.0 | 0.0 | 7.1 | 4.2 | 16.7 |
| shuffled | 4.0 | 4.8 | 1.6 | 0.0 | 0.0 | 0.8 | 7.1 | 5.6 | 16.7 |
| null (sample of 100) | 8.0 | 11.0 | 0.0 | 11.8 | 6.2 | 0.0 | 5.6 | 0.0 | 100.0 |
| counterfactual (57 editable knowledge-update) | 5.3 | 7.0 | — | — | — | — | — | 5.3 | — |
| full-context 1.7B (stage 0) | 54.0 | 44.2 | 89.1 | 91.1 | 80.0 | 27.3 | 33.9 | 70.8 | 36.7 |
| full-context LoRA control | 28.6 | 22.4 | 64.1 | 53.6 | 66.7 | 7.4 | 7.1 | 38.9 | 20.0 |

Per-type columns are judged, excluding the 30 abstention questions, which are
in the last column. Judge/automatic agreement is 93–98% on the memory
conditions (short answers) and 78% on the full-context model (long answers).

Paired differences on the automatic metric (all 500, bootstrap 95% CI):

| difference | points |
|---|---|
| sequential − null | −6.2 [−9.2, −3.4] |
| sequential − shuffled | +0.0 [−0.6, +0.6] |
| one-shot − null | −6.2 [−9.2, −3.2] |
| last-session − null | −6.8 [−9.8, −4.0] |
| full-context 1.7B − null | +33.2 [+28.4, +38.0] |
| full-context 1.7B − sequential | +39.4 [+34.8, +44.0] |
| LoRA control − null | +11.4 [+7.0, +15.8] |
| LoRA control − sequential | +17.6 [+13.8, +21.6] |
| LoRA control − full-context 1.7B (judged, all 500) | −25.4 [−29.8, −21.0] |

Criteria: (1) memory works: sequential − null is negative, sequential −
shuffled is 0.0, counterfactual follow rate 0.0: **not met**. (2) sequential
retains ≥ 0.8 of one-shot: both are −6.2: **not met** (vacuous). (3) ρ =
−6.2 / 33.2 = −0.19: **not met**. Per the pre-registration, criterion 1 failing
means the module does not read its own records: stop and report.

The sequential model scores below null because the null-memory model refuses
("I don't have access to your personal history"), which is correct on the 30
abstention questions (null 80–100% there) and wrong everywhere else, whereas
the trained reader answers in the right domain and format with a value
unrelated to the history: "10 days", "100", "2000", a plausible brand or
place. 73 of its 500 answers are the training refusal sentence, 5 of them on
abstention questions. The 19 judged-correct sequential answers are 5 refusals
on abstention questions, 6 event-order questions answered with one of the two
named options, and 8 numeric answers that coincide with the gold (two of them
within the off-by-one allowance for day counts).

## Why: the writer/reader memorised instead of copying

`runs/issue-16/stage1-eval/diagnostic-sidecar.md`. On the synthetic
validation split (values held out from training) the automatic accuracy was
14.2, 12.6, 13.6, 12.6, 13.2, 12.6, 14.2, 13.6% at steps 500 … 4,485, with
abstention at 100% and knowledge-update at 0% throughout. Teacher-forced
answer loss, same code path as training, 8 histories each:

| checkpoint | split | loss |
|---|---|---:|
| step 4,485 | train | 0.50 |
| step 4,485 | val | 3.64 |
| step 500 | val | 3.50 |

The epoch-0 training loss of about 1.2 is what learning the answer format and
the prior over the ~10 training values per question slot gives (about ln 10 on
the content token, about 0 on the end token); epochs 1–2 then memorise the
training histories. The validation loss never moved. Generation matches the
teacher-forced argmax, the writer's padding mask, the LoRA scope and the
label alignment were checked, and with memory present the model's answers
change from refusals to domain-appropriate values, so the records do pass
something through, but nothing that identifies the value. On LongMemEval the
answers barely depend on which records are read (91% identical between
sequential and one-shot, 84% between sequential and another history's
records), which is the same observation from the other side.

What the design asked of the mechanism: 8 content-independent learned queries
pool a session's last-layer states into 8 vectors; the reader must then steer
the frozen model's output to a specific rare token sequence ("Boxiecat",
"Anson Mills", "$229") from those vectors. 6,000 histories and 3 epochs were
not enough for this to be found; whether more data, a different source layer
or a different pooling would find it is not tested here.

## The full-context LoRA control: the generated data hurts in context

The control is the same LoRA (rank 8 on q/o of the top 4 layers, 262,144
parameters), trained on the same 5,983 histories for the same 4,485 steps
with the history in the official prompt instead of in memory; 125 minutes,
peak 21.0 GB. On the synthetic validation split it reaches 70.5% (step
3,000; single-session 80–95%, knowledge-update 82%, abstention 96%,
multi-session 21%, temporal 23%), so the generated task is learnable from
context, and the sidecar's 13% on the same split is a failure of the record,
not of the task.

On LongMemEval, with the full untruncated history in context (prompt lengths
identical to stage 0), it scores **28.6 judged (22.4 automatic)** against the
untrained model's 54.0: −25.4 [−29.8, −21.0] over the 500 questions, and a
loss in every type (single-session user −25.0, assistant −37.5, preference
−13.3, multi-session −19.8, temporal −26.8, knowledge-update −31.9,
abstention −16.7). The control is above the memory conditions (+17.6 over
sequential, +11.4 over null on the automatic metric), as it must be with the
history in context.

What the LoRA learned from the generated data is the answer format and the
value prior, not reading: the median answer is 6 tokens (stage 0: 77), 44 of
the 470 non-abstention answers are the training refusal sentence, and 179
answers begin with a number, of which 86 are "10", "11" or "12", the modes
of the generator's count and day-difference values ("How many days ago …":
"11 days ago", "12 days", "22 days" regardless of the history). Where the
answer is a short string that is in the context (a name, a place, a price),
recall survives (single-session user 64%); where it needs counting, dating or
summing across sessions the model emits the prior instead (multi-session 7%,
temporal 7%, from 27% and 34%).

Consequences. (i) The pre-registration's stated limit that "a transfer
failure is not separable from a mechanism failure without a second data
round" is now partly resolved in the wrong direction: the generated data, as
authored, moves the in-context model away from LongMemEval's answers, so even
a working record trained on it would have been measured under a negative
data transfer. (ii) Any rerun needs training data whose value distribution
and answer style do not collapse to a few modes: values drawn from wide
ranges, dates computed from the session dates rather than templated, longer
sessions, and answers in the benchmark's free-form style; and the control
should be re-run first, because it is cheap and its LongMemEval score is a
direct test of the data. (iii) The sidecar's memorisation is still the
primary finding: the same data was learnable in context (70.5%) and not
through the record (13%).

## Protocol errors and limits

- **Per-session cap.** The pre-registered cap of 2,048 tokens per session was
  chosen for the generated sessions (median 305 tokens, max 520) and is far
  below the oracle sessions (median 3,154 tokens): 859 of the 948 oracle
  sessions were truncated when written, and the one-shot source likewise.
  Even a working module would have been under-measured on LongMemEval. This
  does not change the verdict (the module failed on its own untruncated
  validation data) but any rerun must raise the cap or chunk sessions.
- **Length shift.** Sessions at evaluation are 10× longer than in training;
  this is a second, untested transfer step on top of the style shift noted
  in the pre-registration.
- **Null is a 100-item judged sample**, as pre-registered; its automatic
  accuracy on all 500 (11.0) is consistent with the sample (8.0).
- **Checkpoint selection** on a flat validation curve picked step 500; the
  last checkpoint has the same validation accuracy (13.6) and the same
  validation loss, so the choice does not matter.
- One seed, one record size, one model; the LoRA control was restarted once
  (out of memory when sharing the GPU with evaluation), settings unchanged.

## What this supports

Nothing about #16's claim is tested, because the prerequisite, a record that
the reader can read its own content from, was not obtained. The negative
result is specific: a pooled 8-vector record per session with a frozen
encoder and a reader in the top 4 layers, trained from scratch on 22k
answers, memorises rather than copies. The next decision is whether to try to
obtain the prerequisite (a copy-capable record) before any LongMemEval
evaluation, and the useful test for that is the synthetic validation split
with held-out values, which is cheap (no judging) and diagnostic. The
full-context LoRA control adds a second, independent negative: the generated
data as authored lowers the 1.7B model's LongMemEval accuracy in context by
25 points, so the data has to be fixed before the record is retried on it,
and the control's LongMemEval score is the test of the data.

## Reproduction

```bash
P=experiments/issue-16-sequential-memory
.venv/bin/python $P/gen_dialogues.py --out runs/issue-16/synth --train 6000 --val 500 --seed 0
.venv/bin/python $P/train_stage1.py --mode sidecar --out runs/issue-16/stage1-sidecar
.venv/bin/python $P/train_stage1.py --mode lora-context --out runs/issue-16/stage1-lora-context
.venv/bin/python $P/eval_stage1.py --checkpoint runs/issue-16/stage1-sidecar
.venv/bin/python $P/eval_stage1.py --checkpoint runs/issue-16/stage1-lora-context
# judge with judge.py batch / check (labels in runs/issue-16/stage1-eval/judgments-*.jsonl)
.venv/bin/python $P/analyze.py stage1
```

---

# Issue #16, stage 2: the custom split, a copy gate, and the cause of the record failure

Date: 2026-12-07. Protocol: `README.md` "Stage 2" (pre-registered 2026-12-07
before any run; two dated amendments the same day, both written before the
run they concern). Branch `issue-16`. Outputs: `runs/issue-16/stage2-*`,
`runs/issue-16/stage2-eval/` (gitignored). Judge as in stages 0 and 1.

## Answer

**The record failed its copy gate, and the diagnosis shows why: the writer
has been mean pooling since stage 1, so no record ever carried its session.**
On the 183 validation sessions, reconstructing a session from its own record
gives user-turn token accuracy 64.5, from a zero record 58.7, and from
*another session's* record 64.5: the gain (+5.9, below the pre-declared +10)
is identical for the right and the wrong record, flat from epoch 0, and the
same with 32 cells. The written records are the same vector for every
session (pairwise cosine 0.9998 across validation sessions), because the
writer's attention over the session's tokens is exactly uniform (entropy
1.000 of uniform, untrained and trained) and each cell is the mean of about
3,000 token states. The stage-1 sidecar has the same property (cosine
0.9985). Per the pre-registration: no question-answering run, no memory
conditions, no judging of a memory model. #16's claim remains untested.

**The data problem of stage 1 is solved by the split, once the answer
rendering matches the model.** The first LoRA control, trained on the gold
strings, lost 20.0 points against the untrained model on the test partition
(data check D failed); with targets in the model's own answer format
(judge-verified stage-0 answers of the train questions) the same control
scores **61.0 judged, +4.0 [−2.0, +10.0]** against the untrained 57.0, with
no type losing. The fixed targets are what step B would have used.

## The split

`make_split.py` → `split_v1.json` (seed 20261207): 500 questions grouped by
shared id stem or identical session text (449 groups), stratified by
question type with abstention questions as their own stratum, 300 / 100 /
100 questions (train / validation / test); each of validation and test holds
multi-session 26, temporal 26, knowledge-update 15, single-session-user 16,
single-session-assistant 11, preference 6, abstention 6. Stage-0 judged
references on the test partition: 1.7B 57.0, 4B 78.0 (+21.0 [+13.0, +29.0]).
Session cap 6,144 tokens (no oracle session is longer; the stage-1 cap of
2,048 is not used).

## Results on the test partition (100 questions; judged, automatic in brackets)

| condition | judged | auto | single-user | single-assist | preference | multi-session | temporal | knowledge-update | abstention |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LoRA control, gold-string targets (first run) | 37.0 | 29.0 | 78.6 | 81.8 | 0.0 | 4.2 | 28.0 | 50.0 | 33.3 |
| LoRA control, model-format targets (fixed) | **61.0** | 48.0 | 92.9 | 90.9 | 83.3 | 37.5 | 40.0 | 78.6 | 50.0 |
| full-context 1.7B, untrained (stage 0) | 57.0 | 47.0 | 92.9 | 81.8 | 83.3 | 37.5 | 36.0 | 71.4 | 33.3 |
| full-context 4B, untrained (stage 0) | 78.0 | 59.0 | 100.0 | 100.0 | 83.3 | 62.5 | 64.0 | 85.7 | 83.3 |

Paired differences (judged, 95% bootstrap CI, 10,000 resamples):

| pair | difference |
|---|---|
| first control − untrained 1.7B (data check D) | −20.0 [−30.0, −11.0] (auto −18.0 [−27.0, −9.0]) |
| fixed control − untrained 1.7B (data check D) | +4.0 [−2.0, +10.0] (auto +1.0 [−4.0, +6.0]) |
| 4B − 1.7B | +21.0 [+13.0, +29.0] |

Judge/automatic agreement 73–86%. No memory condition was run (gate failed).

## Data check D: the first control and the fix

The first control (`runs/issue-16/stage2-lora-context-gold`; 255 train
histories after skipping 45 above 8,192 tokens, 1,260 steps, 123 min, 18.3
GB) was trained on the gold strings (median 2 words) with a leading space
after the assistant prefix, the stage-1 code. Its validation automatic
accuracy peaked at 33 (step 600) and was never above the untrained model's
41 at any checkpoint, so the loss comes from the format from the first
evaluation. Multi-session fell from 37.5 to 4.2 and preference from 83.3 to
0.0: the model stopped reasoning (median output 10 tokens vs the untrained
model's ~70) and emitted guesses; four outputs degenerated into "1 day. 1
day. …".

The fix (README amendment, `make_targets.py` → `train_targets_v1.json`):
the target of a train question is the untrained 1.7B's own stage-0
full-context answer when the judge marked it correct (160 questions),
otherwise the 4B's when correct (74), otherwise the question is dropped from
the answer loss (66; 27 multi-session, 23 temporal, 6 knowledge-update, 6
abstention, 2 preference, 2 single-session). Targets that hit the 256-token
generation limit (18) are kept without the EOS label; no leading space.
Stage-0 outputs are used only for the train partition. The fixed control
(`runs/issue-16/stage2-lora-context`; 215 histories after skipping 19,
1,060 steps, 108 min, 19.3 GB) had validation automatic accuracy 42–45 at
every checkpoint (best 45, step 900) and scores 61.0 on test. So the
in-distribution split, with answers rendered the way the model answers,
removes the negative transfer of stage 1 and gives a control that is a fair
upper reference for a memory model trained on the same targets.

## Step A: the copy gate, and the diagnosis

Objective (README): given only its record, reproduce the session (header,
date, turns), user-turn tokens weighted 4; 571 train sessions, 10 epochs,
1,390 steps, 106 min, 7.9 GB. Gate G on the 183 validation sessions:

| record | user-turn token accuracy | user-turn loss |
|---|---:|---:|
| own (8 cells) | 64.5 | 1.351 |
| null (zeros) | 58.7 | 2.172 |
| shuffled (another session, same ordinal) | 64.5 | 1.352 |
| own (32 cells, secondary) | 64.5 | 1.351 |
| shuffled (32 cells) | 64.5 | 1.351 |

Gain own − null = +5.9 (needed ≥ +10); shuffled − null = +5.8 (needed ≤ 0.2
× own gain). Both records fail; the numbers are the same from epoch 0 to 9,
and on a 40-session train probe (own 64.3, shuffled 64.3). The record helps
reconstruction (loss 2.17 → 1.35) but any record helps equally: it acts as a
constant bias, not as content.

`diagnose_records.py` (numbers in `runs/issue-16/*/record-diagnosis.json`
and `runs/issue-16/stage2-copy/record-diagnosis.txt`), 40 validation sessions:

- *Records are identical across sessions.* Pairwise cosine of the written
  keys between different sessions: 0.9998 (8 cells, trained), 0.9998 (32
  cells), 0.9985 (stage-1 sidecar); per-cell spread 0.06% of the mean
  record. Already at random init the cosine is 0.83–0.87.
- *The writer's attention is uniform.* Entropy of the pooling attention over
  the session's tokens is 1.000 of the uniform maximum (untrained and
  trained); the cosine between each pooled cell and the plain mean of the
  projected token states is 1.000. The pooled vector is 11× (untrained) to
  33× (trained) the norm of the query it is added to, so each cell is the
  session's mean token state plus a constant. The 8 (or 32) cells differ only
  by their constant queries.
- *Why the mean is constant.* The mean of ~3,000 last-layer token states of
  any chat session points in nearly the same direction; the writer's
  normalisation, MLP and key/value projections then map it to a record that
  is the same to four decimals. Training does not sharpen the attention
  (scaling the logits 16× at init still gives entropy 0.996) because the
  reader finds the constant-bias solution first and the gradient toward
  session-specific pooling is negligible by comparison.
- *Secondaries.* 32 cells cannot help (32 copies of the same mean; measured:
  identical gate numbers). A layer-20 source was pre-registered as the second
  secondary and is skipped (deviation recorded in the README): layer 20 has
  a massive-activation token (position 0, norm 17,277 vs median 658) that
  would dominate the mean, and the mean is the problem.

Consequence for stage 1: its records were constant too, which is the direct
cause of the identical outputs under own, shuffled, one-shot and last-session
records (84–92%) and of the "memorisation" (the reader and LoRA learned
answer priors because the record offered nothing else). The stage-1
conclusion stands; its cause is now specific.

## Protocol notes and limits

- Two amendments after pre-registration, both dated and both before the run
  they concern: the answer-rendering fix (triggered by the pre-registered
  data check D, as that check prescribed) and the skipped layer-20 secondary
  (a deviation, justified by the diagnosis). Everything else ran as
  pre-registered and in the pre-registered order.
- The fixed control's targets come from stage-0 outputs that I judged; 74 of
  the 234 are the 4B's answers, so the control is not purely self-distilled.
  Its +4.0 against the untrained model has a CI that includes zero; the
  claim is "no longer loses", not "gains".
- The test partition is 100 questions: paired differences are precise to
  about ±10 points. One seed per run.
- The diagnosis is on the writer as implemented (`SessionWriter`,
  learned-query attention pooling of frozen last-layer states). It does not
  say that no pooled record can carry a session; it says this one does not,
  and that the uniform attention is the mechanism.

## What this supports

Two things are now settled that were confounded in stage 1. The data path is
fine: training in context on the benchmark's own distribution, with answers
rendered the way the model answers, does not hurt. The memory path is broken
at the writer: the record is independent of its input. The next writer must
be shown to pass the copy gate (own record helps, another session's record
does not) before any answer training. Candidates, each a new pre-registration:
a writer whose cells are tied to positions or chunks of the session rather
than to free queries over the whole session, or the delta-rule fast-weight
state from issue #6, which writes every token and has no pooling step. The
fixed answer targets, the split, the gate and the diagnostic are reusable.

## Reproduction

```bash
P=experiments/issue-16-sequential-memory
.venv/bin/python $P/make_data.py split                  # split_v1.json (committed)
.venv/bin/python $P/train_stage2.py --mode lora-context --out runs/issue-16/stage2-lora-context-gold
.venv/bin/python $P/train_stage2.py --mode copy --out runs/issue-16/stage2-copy
.venv/bin/python $P/train_stage2.py --mode copy --cells 32 --out runs/issue-16/stage2-copy-32cells
.venv/bin/python $P/make_data.py targets                # train_targets_v1.json (committed)
.venv/bin/python $P/train_stage2.py --mode lora-context --targets $P/train_targets_v1.json --out runs/issue-16/stage2-lora-context
.venv/bin/python $P/eval_stage2.py --checkpoint runs/issue-16/stage2-lora-context   # and the -gold run
# judge with judge.py batch / check (labels in runs/issue-16/stage2-eval/judgments-*.jsonl)
.venv/bin/python $P/analyze.py stage2
.venv/bin/python $P/diagnose_records.py runs/issue-16/stage2-copy
```

# Issue #16, stage 2, step B: question answering with the cell memory (run at the user's request)

Date: 2026-12-08. Protocol: `README.md` "Stage 2", step B and test
conditions as pre-registered, run on the step-A record although it failed
gate G; the deviation, the settings and a prediction were written into the
README (amendment 2026-12-08) before the run. Outputs:
`runs/issue-16/stage2-qa/`, `runs/issue-16/stage2-eval/{gen,judgments}-<condition>.jsonl`.

## Answer

**The cell memory does not answer LongMemEval questions: with the history
only in memory the model scores 7.0 judged on the 100 test questions, the
same as with a zero record (8.0) and below another history's records
(11.0).** None of the three pre-declared criteria is met. The prediction
written before the run held in every part: the memory conditions agree with
each other, the counterfactual follow rate is 0, and the records after
answer training are still the same for every session (cosine 0.9995). The
LoRA control, trained on the same answers with the history in the prompt,
scores 61.0; the memory model is 54 points below it.

## Results on the test partition (100 questions)

| condition | judged | auto | single-user | single-assist | preference | multi-session | temporal | knowledge-update | abstention |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sequential memory (primary) | **7.0** | 11.0 | 0.0 | 0.0 | 0.0 | 4.2 | 4.0 | 21.4 | 33.3 |
| one-shot memory | 7.0 | 9.0 | 0.0 | 0.0 | 0.0 | 4.2 | 4.0 | 21.4 | 33.3 |
| last-session memory | 7.0 | 10.0 | 0.0 | 0.0 | 0.0 | 4.2 | 4.0 | 21.4 | 33.3 |
| shuffled memory (another history's records) | 11.0 | 10.0 | 7.1 | 9.1 | 0.0 | 4.2 | 8.0 | 21.4 | 50.0 |
| null memory (zero records) | 8.0 | 7.0 | 0.0 | 0.0 | 0.0 | 0.0 | 8.0 | 0.0 | 100.0 |
| counterfactual (11 editable knowledge-update) | 9.1 | 9.1 | — | — | — | — | — | 9.1 | — |
| LoRA control, history in prompt | 61.0 | 48.0 | 92.9 | 90.9 | 83.3 | 37.5 | 40.0 | 78.6 | 50.0 |
| full-context 1.7B, untrained | 57.0 | 47.0 | 92.9 | 81.8 | 83.3 | 37.5 | 36.0 | 71.4 | 33.3 |
| full-context 4B, untrained | 78.0 | 59.0 | 100.0 | 100.0 | 83.3 | 62.5 | 64.0 | 85.7 | 83.3 |

| pair (judged) | difference [95% CI] |
|---|---|
| sequential − null | −1.0 [−7.0, +5.0] |
| sequential − shuffled | −4.0 [−8.0, −1.0] |
| sequential − last-session | 0.0 [0.0, 0.0] |
| one-shot − null | −1.0 [−7.0, +5.0] |
| sequential − LoRA control | −54.0 [−65.0, −43.0] |
| full-context 1.7B − sequential | +50.0 [+39.0, +61.0] |

Pre-declared criteria: (1) memory works: sequential − null −1.0, sequential −
shuffled −4.0, counterfactual follow rate 0 of 11: **not met**; (2)
sequential retains: −1.0 vs 0.8 × (−1.0): **not met**; (3) ρ = −1.0 / 49.0 =
−0.02 (need ≥ 0.5): **not met**.

## What the model learned instead

- **A confident answer format, not content.** With any non-zero record the
  model answers "Based on the chat history, you …" and supplies a value: 27
  of 100 sequential answers state an invented value as if read from the
  history ("2 Korean restaurants", "you attended Berkeley", "three
  projects"), 37 say the information is not in
  the history. With the zero record it refuses 82 of 100 times. This is why
  null wins abstention (6 of 6) and the memory conditions do not (2 of 6):
  the record switches the model from "no history" to "a history exists",
  and the trained model then guesses.
- **The 7 correct sequential answers are guesses that the wrong record also
  produces:** "2 appointments", "increased", "Yes" twice, an order question
  whose true order equals the order in the question, and two abstentions.
  Last-session gives the identical answer on 74 of 100 questions, one-shot
  on 57, shuffled on 48; the remaining differences are small numerical
  differences in near-identical records flipping greedy tokens, and they
  change no score systematically (sequential − last-session 0.0 exactly).
- **Answer training did not repair the writer.** `diagnose_records.py` on
  the step-B checkpoint, 40 validation sessions: pairwise cosine of keys
  across sessions 0.9995 (step A 0.9998), per-cell spread 0.1% of the mean
  record, writer attention entropy 0.9999 of uniform, cosine of each pooled
  cell with the mean token state 1.000. The answer loss plus the copy loss
  over 1,160 steps moved the record by a negligible amount.
- Training: 234 train questions with model-format targets, 1,160 steps, 61
  minutes, peak 9.3 GB. Validation automatic accuracy 9–14% at every
  checkpoint (best 14 at step 300; the control: 42–45%).
- *Mean answer loss over all 234 train questions* (measured afterwards on
  the saved checkpoints, no updates; the run itself logged only one batch
  in ten, which is too noisy to read, so `train_stage2.py` now logs this
  mean every epoch by default):

  | checkpoint | mean train answer loss |
  |---|---:|
  | step-B start (the step-A record, readers and LoRA, no answer training) | 1.444 |
  | step 300 (epoch 5, best validation) | 0.988 |
  | step 1,160 (epoch 19, last) | 0.916 |
  | LoRA control, step 900 (best) and 1,060 (last), 215 questions | 0.233 / 0.233 |

  The memory model's training loss does fall (1.44 → 0.92) while its
  validation accuracy stays flat, i.e. it fits the training answers from
  the question text alone. The control reaches a loss four times lower from
  the first validation onwards because it reads the history.

## Protocol notes and limits

- The run deviates from the pre-registered stop rule at the user's
  decision; it is otherwise as pre-registered (amendment 2026-12-08).
  Training steps follow from the 234 targets (58 × 20) as in the control.
- Judging: 299 distinct answers judged once each (identical answers across
  conditions share the label), stage-0 rules. Borderline calls: a range
  "20–30%" for "about 20%" wrong (hedge), "up to 20%" right; a 5-language
  list containing two of the three recommended languages wrong; "skeptical,
  sees it as pseudoscience" for "staunch atheist" right (shuffled record).
  Changing all borderline calls moves no condition by more than 2 points.
- 100 test questions, one seed. The claim is limited to this writer, which
  the diagnosis already identified as input-independent; the run measures
  what that means for the issue's question-answering task.

## What this supports

The question-answering experiment that #16 asks for now exists for this
memory, and its outcome is the one the reconstruction gate predicted:
nothing of the history reaches the answer, and the record only teaches the
model to claim a history exists. The gate's verdict and the end-to-end
verdict agree, so the gate can stand as the cheap first check for the next
writer. Stage 2's forward decision is unchanged: a new writer, pre-registered,
must pass gate G before answer training.

## Reproduction (step B)

```bash
P=experiments/issue-16-sequential-memory
.venv/bin/python $P/train_stage2.py --mode qa --init runs/issue-16/stage2-copy --targets $P/train_targets_v1.json --out runs/issue-16/stage2-qa
.venv/bin/python $P/eval_stage2.py --checkpoint runs/issue-16/stage2-qa
# judge with judge.py batch / check (labels in runs/issue-16/stage2-eval/judgments-<condition>.jsonl)
.venv/bin/python $P/analyze.py stage2
.venv/bin/python $P/diagnose_records.py runs/issue-16/stage2-qa
```

# Issue #16, stage 2, step B, long run: 100 epochs of answer training on the cell memory

Date: 2026-12-09. Protocol: `README.md` "Step B, long run (amendment
2026-12-08, before the run)", the user's hypothesis that 20 epochs was too
short. Same step B as above (init `stage2-copy`, model-format targets,
answer loss + copy loss, lr 5e-5, batch 4), 100 epochs = 5,800 steps, linear
decay to 1% of the peak, mean train and validation answer loss and the
record cosine logged every epoch. Outputs: `runs/issue-16/stage2-qa-100ep/`
(`log.jsonl`, `best.pt` = step 600, `last.pt` = step 5,800, both with
optimizer state), `runs/issue-16/stage2-eval-100ep/{gen,judgments}-<condition>.jsonl`.

## Answer

**Five times more training changes nothing on the test: sequential memory
7.0 judged (20 epochs: 7.0), null record 8.0, shuffled 7.0, one-shot 7.0,
last-session 8.0; LoRA control 61.0.** The prediction written before the
run held in every part: the train loss kept falling (0.916 after 20 epochs
→ 0.749 after 100) while the validation loss rose and the validation
accuracy stayed in the 7–14 band; the record cosine across sessions never
left 0.9986–0.9998; and the memory conditions stayed within noise of the
null record. The best validation checkpoint is epoch 10 (step 600, 14.0
automatic); the remaining 90 epochs only fitted the 234 training answers
further.

## Results on the test partition (100 questions, best checkpoint)

| condition | judged | auto | single-user | single-assist | preference | multi-session | temporal | knowledge-update | abstention |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sequential memory (primary) | **7.0** | 7.0 | 7.1 | 0.0 | 0.0 | 4.2 | 8.0 | 14.3 | 16.7 |
| one-shot memory | 7.0 | 6.0 | 7.1 | 0.0 | 0.0 | 4.2 | 8.0 | 14.3 | 16.7 |
| last-session memory | 8.0 | 7.0 | 7.1 | 0.0 | 0.0 | 4.2 | 8.0 | 21.4 | 16.7 |
| shuffled memory (another history's records) | 7.0 | 8.0 | 0.0 | 0.0 | 0.0 | 4.2 | 12.0 | 14.3 | 16.7 |
| null memory (zero records) | 8.0 | 7.0 | 0.0 | 0.0 | 0.0 | 0.0 | 8.0 | 0.0 | 100.0 |
| counterfactual (11 editable knowledge-update) | 9.1 | 9.1 | — | — | — | — | — | 9.1 | — |
| 20-epoch step B (previous section), sequential | 7.0 | 11.0 | 0.0 | 0.0 | 0.0 | 4.2 | 4.0 | 21.4 | 33.3 |
| LoRA control, history in prompt | 61.0 | 48.0 | 92.9 | 90.9 | 83.3 | 37.5 | 40.0 | 78.6 | 50.0 |
| full-context 1.7B, untrained | 57.0 | 47.0 | 92.9 | 81.8 | 83.3 | 37.5 | 36.0 | 71.4 | 33.3 |

| pair (judged) | difference [95% CI] |
|---|---|
| sequential − null | −1.0 [−7.0, +5.0] |
| sequential − shuffled | 0.0 [−3.0, +3.0] |
| sequential − last-session | −1.0 [−3.0, 0.0] |
| one-shot − null | −1.0 [−7.0, +5.0] |
| sequential − LoRA control | −54.0 |
| full-context 1.7B − sequential | +50.0 [+39.0, +61.0] |

Pre-declared criteria: (1) memory works: sequential − null −1.0, sequential −
shuffled 0.0, counterfactual follow rate 0 of 11: **not met**; (2) sequential
retains: −1.0 vs 0.8 × (−1.0): **not met**; (3) ρ = −1.0 / 49.0 = −0.02
(need ≥ 0.5): **not met**.

## The training curve, epoch by epoch

Mean answer loss over all 234 train questions and over the 100 validation
questions (gold strings, so not comparable in level with the train column),
no updates, measured at the end of each epoch; validation automatic
accuracy at the nearest validation step; mean pairwise cosine of the
written record keys across 40 validation sessions.

| epoch | step | train mean loss | val mean loss | val accuracy (auto) | record cosine |
|---:|---:|---:|---:|---:|---:|
| 0 | 58 | 1.137 | 6.34 | — | 0.9998 |
| 1 | 116 | 1.046 | 6.75 | — | 0.9998 |
| 2 | 174 | 1.017 | 6.64 | 8 | 0.9997 |
| 3 | 232 | 0.992 | 6.68 | — | 0.9996 |
| 5 | 348 | 0.947 | 7.00 | 11 | 0.9991 |
| 10 | 638 | 0.899 | 6.59 | **14** (best) | 0.9993 |
| 15 | 928 | 0.863 | 6.83 | 11 | 0.9989 |
| 20 | 1,218 | 0.833 | 7.06 | 10 | 0.9989 |
| 25 | 1,508 | 0.812 | 6.99 | 10 | 0.9986 |
| 30 | 1,798 | 0.799 | 7.30 | 8 | 0.9996 |
| 40 | 2,378 | 0.779 | 6.94 | 8 | 0.9995 |
| 50 | 2,958 | 0.763 | 7.47 | 8 | 0.9995 |
| 60 | 3,538 | 0.755 | 7.29 | 12 | 0.9995 |
| 70 | 4,118 | 0.752 | 7.50 | 10 | 0.9995 |
| 80 | 4,698 | 0.750 | 7.44 | 10 | 0.9995 |
| 90 | 5,278 | 0.749 | 7.45 | 10 | 0.9995 |
| 99 | 5,800 | 0.749 | 7.46 | 10 | 0.9995 |
| LoRA control (reference, 20 epochs) | 1,060 | 0.233 | — | 42–45 | — |

Reading: the train loss falls monotonically and flattens at 0.75 from
epoch 60 on, where the learning rate is already below 2e-5; it never
approaches the control's 0.23. The validation loss drifts *up* from 6.3 to
7.5 and the validation accuracy never leaves 7–14. That is a model fitting
the 234 training answers from the question text and the answer format,
with no signal from the record. The record cosine moves by at most 0.001
over 100 epochs (0.9998 → 0.9986 at epoch 25, back to 0.9995): the copy
loss and the answer loss together did not make the writer's records
depend on their session.

## What the model learned instead

- Same behaviour as after 20 epochs. With any non-zero record, 55 of 100
  sequential answers state an invented value as if read from the history
  ("2 largemouth bass", "Berkeley", "Walmart", "20 followers"), 38 say the
  information is absent, 7 are right. With the zero record the model
  refuses 80 of 100 times and states a value 5 times. The record still
  switches the model from "no history" to "a history exists, guess".
- The 7 correct sequential answers are the same kind as before: "2
  appointments", "2 weeks" (one new lucky value), "Yes", "increased",
  "persistent cough first", an order question whose true order equals the
  question's order, and one abstention. Last-session gives the identical
  answer on 74 of 100 questions, one-shot on 67, shuffled on 45.
- The answers themselves changed almost completely between the 20-epoch
  and the 100-epoch checkpoint (5–7 of 100 identical per memory
  condition; 59 of 100 for null), without any change in the scores: the
  extra training re-shuffles which value the model invents, not whether
  it reads anything.
- `diagnose_records.py` on `best.pt` (40 validation sessions): pairwise
  cosine of keys across sessions 0.9994 (values 0.9985), per-cell spread
  0.13% of the mean record, writer attention entropy 0.9998 of uniform,
  cosine of each pooled cell with the mean token state 0.9999: unchanged
  from step A. The per-epoch log gives 0.9995 at `last.pt` (epoch 99), so
  the separate diagnostic on `last.pt` named in the amendment was not run
  (the GPU is occupied by the from-scratch run; the logged cosine is the
  same quantity).
- Training: 5,800 steps, 10.0 h (the per-epoch loss passes add about 2 h);
  best validation checkpoint epoch 10.

## Protocol notes and limits

- As pre-registered in the amendment except: the `last.pt` diagnostic
  replaced by the logged per-epoch record cosine (above). The LoRA control
  row is the one from the 20-epoch section (same control, same test
  questions; `analyze_stage2.py --eval-dir runs/issue-16/stage2-eval-100ep`
  does not re-read it).
- Judging: 303 distinct answers judged once each (identical answers across
  conditions share the label), stage-0 rules. Borderline calls: "possible
  you have other types of bikes" for "Yes" wrong (hedge), the last-session
  "Yes, you have other bikes" right; "a speculative 20–30%" for "about
  20%" wrong; an abstention question answered with "please share details
  about the gift" (never saying the dad's gift was not mentioned) wrong.
  Flipping all borderline calls moves no condition by more than 2 points.
- 100 test questions, one seed; the claim is limited to this writer.

## What this supports

The user's hypothesis (more epochs and a longer decay might change the
result) is tested and does not hold for this writer: the train loss keeps
falling for 60 epochs and the test result does not move by a point. The
step-A gate, the 20-epoch step B and the 100-epoch step B give the same
verdict. The from-scratch run (next section, when done) removes the last
objection that the step-A initialisation itself was the problem.

## Reproduction (long run)

```bash
P=experiments/issue-16-sequential-memory
.venv/bin/python $P/train_stage2.py --mode qa --init runs/issue-16/stage2-copy --targets $P/train_targets_v1.json --out runs/issue-16/stage2-qa-100ep --epochs 100 --lr-floor 0.01
.venv/bin/python $P/eval_stage2.py --checkpoint runs/issue-16/stage2-qa-100ep --out runs/issue-16/stage2-eval-100ep
# judge with judge.py batch / check (labels in runs/issue-16/stage2-eval-100ep/judgments-<condition>.jsonl)
.venv/bin/python $P/analyze.py stage2 --eval-dir runs/issue-16/stage2-eval-100ep
.venv/bin/python $P/diagnose_records.py runs/issue-16/stage2-qa-100ep
# continue training from the last checkpoint if ever needed:
# .venv/bin/python $P/train_stage2.py --mode qa --resume runs/issue-16/stage2-qa-100ep/last ... --epochs 150
```

# Issue #16, stage 3, step 0: the oracle spotlight (2026-12-09)

Protocol: `README.md` "Stage 3" (pre-registered 2026-12-09 before any run) and its
amendment (selection by judged accuracy, written after the validation sweep and
before any test run). Frozen Qwen3-1.7B, the stage-0 `plain` prompt byte for byte,
history in context; a constant `b` added to the attention logits from the question
and answer positions to the tokens of the evidence turns (`has_answer`), in a chosen
band of layers. Judge: Claude with the stage-0 rules, as in stages 0–2.

## Answer

Showing the frozen 1.7B exactly where the evidence is, inside its own attention,
gains **+4.0 points [−2.0, +11.0]** on test (60 vs 56), and +5.0 over a random
spotlight of the same size [−1.0, +11.0]. The interval includes zero, so the
pre-declared **stop** branch applies: no trained pointer under this protocol. The
gap to the 4B (78 on these questions) is mostly not in finding the evidence.

## Test partition (100 questions, b = 2, layers 7–13)

| condition | judged | mean output tokens | hit 256-token limit |
|---|---|---|---|
| stage 0 (reference) | 57 | | |
| no spotlight (b = 0, regenerated) | 56 | 97 | 10 |
| oracle spotlight | **60** | 89 | 9 |
| random spotlight (same number of non-evidence turns) | 55 | 102 | 10 |

| paired difference | points | 95% CI (bootstrap, 10,000, seed 20261111) |
|---|---|---|
| oracle − none | +4.0 | [−2.0, +11.0] |
| oracle − random | +5.0 | [−1.0, +11.0] |
| random − none | −1.0 | [−5.0, +3.0] |
| none − stage 0 | −1.0 | [−3.0, 0.0] |

Decision rule (pre-declared): proceed if oracle − none ≥ +8 with CI > 0 and
oracle − random ≥ +5 with CI > 0; stop if oracle − none < +4 or its CI includes
zero. Result: CI includes zero → **stop**.

Per type (judged %, n in brackets):

| type | none | oracle | random |
|---|---|---|---|
| multi-session (24) | 33 | 38 | 29 |
| temporal-reasoning (25) | 36 | 40 | 36 |
| knowledge-update (14) | 71 | 71 | 71 |
| single-session-user (14) | 93 | 100 | 86 |
| single-session-assistant (11) | 82 | 91 | 91 |
| single-session-preference (6) | 83 | 83 | 83 |
| abstention (6; no evidence turns, the spotlight is a no-op) | 33 | 33 | 33 |

The gain is spread thinly (one to two questions per type); no type moves by more
than its own noise.

## Validation sweep (100 questions, judged; string metric for reference)

| setting | judged | string metric |
|---|---|---|
| none (b = 0) | 53 | 42 |
| b 2, layers 7–13 (selected) | 58 | 45 |
| b 4, layers 21–27 | 58 | 47 |
| b 1, all layers | 57 | 46 |
| b 2, layers 21–27 | 57 | 42 |
| b 1, layers 21–27 / b 2 all / b 4, layers 0–6 | 56 | 44 |
| b 1 or 2, layers 0–6, 7–13, 14–20 (other cells) | 52–54 | 43–45 |
| b 4, layers 14–20 (string-metric pick) | 51 | 48 |
| b 4, layers 7–13 | 51 | 36 |
| b 4, all layers | 46 | 45 |
| b 8, layers 21–27 / 0–6 / 14–20 / all / 7–13 | 52 / 25 / 20 / 15 / 7 | 44 / 24 / 25 / 20 / 16 |

The validation best (+5) shrank to +4 on test, as expected for the best of 21
settings. At b = 8 the model loops, switches roles ("user:" continuations) and
breaks; at b = 4 in all layers it starts quoting the evidence turn instead of
answering.

## Protocol notes and deviations

- **Selection by judged accuracy** (amendment, written before the test run, at the
  user's request): the string metric undercounts the judge by 12 points on the
  unbiased validation outputs and ranked the settings differently; its pick (b 4,
  layers 14–20) judged at 51, below no spotlight.
- **b = 0 equality**: the explicit-mask path reproduces stage 0's text exactly on
  53 of 100 validation and 62 of 100 test questions; the rest diverge late from
  bf16 kernel differences. Judged labels agree on 99 of 100 test questions
  (none 56 vs stage 0 57); validation 53 vs 53.
- Judging: 1,541 distinct validation answers and 191 distinct test answers judged
  by me with the stage-0 rules; answers whose text is identical to stage 0 reuse
  the stage-0 judgment. Labels with one-line reasons in
  `runs/issue-16/spotlight/{validation,test}/judgments-*.jsonl`.
- One seed, one model size, one bias form, turn-grain oracle only.

## What this supports

- For a frozen Qwen3-1.7B with the oracle history in context, pointing its
  attention at the right turns is worth a few points at most (+4 on test, CI
  includes zero). Any trained pointer of this kind is bounded by this number.
- The remaining errors are in what the model does with the evidence: counting
  across sessions, date arithmetic, choosing the updated value, abstaining.
  Under the oracle spotlight the same errors recur (e.g. "3 appointments in
  March" counting an April visit; "Publix" as the largest grocery spend).
- Not tested: a trainable reader (extra attention heads over the lossless context,
  supervised with the evidence labels) or LoRA trained together with the
  spotlight. These are not bounded by the oracle, but the closest existing result,
  the LoRA control with the history in context, gained +4.0 [−2.0, +10.0].

## Reproduction

```bash
P=experiments/issue-16-sequential-memory
.venv/bin/python $P/spotlight.py --partition validation --targets none evidence \
    --bias 1 2 4 8 --layers all 0-6 7-13 14-20 21-27
.venv/bin/python $P/spotlight.py --partition test --targets none evidence random \
    --bias 2 --layers 7-13
# outputs and judgments: runs/issue-16/spotlight/<partition>/{gen,judgments}-*.jsonl
```

# Issue #16, stage 4, step 0: is the input text still readable in Qwen's middle layers? (2026-12-09)

Protocol: `README.md` "Stage 4, step 0" (pre-registered before the run). Linear
probe from the hidden state at a history position (layers 0, 7, 10, 14, 21) to
the input token at that position ("current") and at the previous position;
100 validation histories, stage-0 prompt, frozen Qwen3-1.7B; probes trained on
47,606 positions from 80 histories, scored on 12,000 positions from the other
20 (333 digit tokens). `probe_layers.py`, `runs/issue-16/probe-layers/results.json`.

## Answer

Frequent words and all numbers stay readable through the middle layers:
current-token accuracy on tokens seen 20+ times in training is 99.0 / 97.9 /
96.6 / 98.3 at layers 7 / 10 / 14 / 21, and on digit tokens 99.1 / 97.9 / 96.7
/ 99.4 (layer 0: 100). Over all tokens the middle layers fall 8–16 points below
layer 0, and by the pre-registered rule no middle layer qualifies as the read
layer. The shortfall sits in tokens the probe saw 1–19 times in training
(post-hoc split, below); layer 0 wins those trivially because its vector is the
same for every occurrence of a token. Layer 7 is the best middle layer on every
measure; layer 14 is the lowest; layer 21 recovers.

## Results (held-out 20 histories, top-1 accuracy %)

| layer | current, all | current, digits | previous, all | previous, digits |
|---|---|---|---|---|
| 0 (embeddings) | 88.2 | 100.0 | 18.1 | 36.3 |
| 7 | 80.1 | 99.1 | 54.8 | 94.9 |
| 10 | 76.2 | 97.9 | 50.7 | 87.1 |
| 14 | 71.8 | 96.7 | 46.9 | 79.0 |
| 21 | 77.3 | 99.4 | 50.8 | 89.2 |

Ceilings and floors: 11.8% of held-out current tokens (11.0% previous) never
occur in the 80 training histories and count as wrong, so 88.2 is the maximum
for "all"; majority-class floor 4.0. Every probe reaches 100% on its training
positions (8,012 classes from 47,606 examples).

*Post-hoc (added after the first run, labelled as such):* current-token
accuracy by how often the target token occurs in the training histories.

| layer | seen 1–4 times (15.8% of test) | 5–19 (17.2%) | 20+ (55.3%) |
|---|---|---|---|
| 0 | 100.0 | 100.0 | 100.0 |
| 7 | 64.0 | 89.3 | 99.0 |
| 10 | 50.3 | 82.5 | 97.9 |
| 14 | 35.9 | 74.3 | 96.6 |
| 21 | 51.6 | 86.5 | 98.3 |

## Against the pre-registration

- Use rule (highest layer within 2 points of layer 0 on all tokens and on
  digits): **no middle layer qualifies** on all tokens (layer 7: −8.1). On
  digits alone, layers 7 (−0.9) and 21 (−0.6) qualify.
- Prediction: layers 7 and 10 within 2 points of layer 0 — **missed** on all
  tokens, held for digits at layer 7; layer 21 "clearly lower" — **wrong**,
  layer 21 beats 10 and 14; previous token well above floor — held.

## What this supports and what it does not

- Numbers, dates and frequent words are linearly recoverable at 97–99% from
  any of the tested middle layers; local word order (previous token) is
  recoverable at 55% overall and 95% for digits at layer 7.
- Rare words are harder to read back linearly from middle layers with few
  training examples. This step cannot separate information lost in Qwen from a
  linear probe that needs more examples per class once the vector depends on
  context. A reader that must copy rare names (e.g. a restaurant or a person)
  is at risk from layer 10 upward.
- Layer 7 is the best middle layer on all four measures and keeps 99% of
  frequent and digit tokens. Reading at layer 7 and injecting at layers 7–13
  matches the band where the oracle spotlight helped most.

## Reproduction

```bash
.venv/bin/python experiments/issue-16-sequential-memory/probe_layers.py   # ~2 min
```

# Issue #16, stage 5: the cell memory with the history also in context (2026-12-09)

Protocol: `README.md` "Stage 5" (pre-registered before any run; one amendment
during the run, before any test output). The maintainer's proposal: keep the
stage-2 cell memory that failed on its own (SessionWriter → 8 cells per
session → readers in the last 4 layers, application LoRA; 46,507,012 trainable
parameters) and train it with the full history left in the prompt, to see
whether the memory path helps the model retrieve from the history as is.
`train_stage2.py --mode qa-context`, `eval_stage2.py`, `analyze_stage5.py`;
judged by Claude with the stage-0 rules.

## Answer

No. With the history in context the trained model scores 60, and it scores
59 when it is given another history's records. The record's content does not
matter: own and shuffled produce identical text on 71 of 100 questions and the
same label on 99. Zero records give 56. Any non-zero record versus a zero
record is worth +4 [−1, +10], not significant. The whole model is level with
the LoRA control (60 vs 61), which has 177× fewer trainable parameters. The
record cosine across sessions stayed at 0.9995–0.9997 for all 20 epochs, so
the writer still makes the same record for every session.

## Test partition (100 questions, history in context, judged)

| condition | judged | ss-user (14) | ss-assistant (11) | ss-preference (6) | multi-session (24) | temporal (25) | knowledge-update (14) | abstention (6) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| own records | 60.0 | 92.9 | 90.9 | 83.3 | 37.5 | 36.0 | 85.7 | 33.3 |
| null (zero) records | 56.0 | 85.7 | 90.9 | 66.7 | 33.3 | 40.0 | 71.4 | 33.3 |
| shuffled records | 59.0 | 92.9 | 90.9 | 83.3 | 37.5 | 36.0 | 78.6 | 33.3 |
| LoRA control (stage 2) | 61.0 | 92.9 | 90.9 | 83.3 | 37.5 | 40.0 | 78.6 | 50.0 |
| untrained 1.7B (stage 0) | 57.0 | 92.9 | 81.8 | 83.3 | 37.5 | 36.0 | 71.4 | 33.3 |

Paired differences (95% CI, 10,000 resamples, seed 20261111):

| comparison | difference |
|---|---|
| own − null | +4.0 [−1.0, +10.0] |
| own − shuffled | +1.0 [0.0, +3.0] |
| null − shuffled | −3.0 [−8.0, +2.0] |
| own − LoRA control | −1.0 [−5.0, +3.0] |
| own − untrained | +3.0 [−2.0, +8.0] |
| null − untrained | −1.0 [−6.0, +4.0] |

The three conditions agree on 92 of 100 labels. Own and null disagree on 8
questions (own right on 6, null on 2); own and shuffled on 1. Judging: 300
answers. 81 had text identical to an answer judged earlier and kept that
label; the 166 distinct new texts were judged. One label is a borderline call:
null's Tokyo answer mentions Suica only as a generic tip and was judged
generic. Judged right, own − null would be +3.

## Training (per epoch; validation loss on the gold strings, so not comparable with the train column)

| epoch | 0 | 2 | 5 | 8 | 11 | 14 | 16 | 19 |
|---|---|---|---|---|---|---|---|---|
| train mean answer loss | 0.353 | 0.323 | 0.296 | 0.275 | 0.265 | 0.259 | 0.257 | 0.257 |
| val mean answer loss | 7.12 | 7.17 | 8.73 | 8.56 | 8.53 | 8.55 | 8.60 | 8.65 |
| record cosine across sessions | 0.9997 | 0.9995 | 0.9995 | 0.9996 | 0.9995 | 0.9996 | 0.9996 | 0.9996 |
| val automatic accuracy | — | 0.42 | 0.44 | 0.43 | 0.43 | 0.43 | 0.43 | 0.42 |

The full per-epoch table is in `runs/issue-16/stage5-eval/analysis.md`. The
checkpoint was selected at step 300 (epoch 5) by the validation automatic
metric, the same rule as the LoRA control. Validation never improved after
that, so the resume deviation (below) does not touch the tested checkpoint.

## Against the pre-registration

- Criterion "memory path helps retrieval" (own − null ≥ +5 with CI > 0 and own
  − shuffled ≥ +5 with CI > 0): **not met**.
- Own ≈ null ≈ shuffled (each pairwise difference within ±3 or CI includes 0):
  **yes**. By the pre-declared rule, the +3 over untrained is attributed to
  the extra trainable parameters, not to memory.
- Prediction:
  - record cosine > 0.99: held.
  - own between 52 and 63: held (60).
  - memory does not help: held.
  - own, null and shuffled within ±3 of each other: missed by one point on
    own − null (+4, CI includes 0).

## Deviations

- **Out-of-memory crash and backward split.** The first run ran out of memory
  at about step 785 (epoch 14 of 20). It was resumed after splitting the
  backward pass into answer loss and copy loss; the gradient is the same.
- **8 replayed steps.** A mid-epoch validation had overwritten `last.pt`, so
  the resume replayed steps 742–749 (8 of 1,060 updates). This affects epochs
  14–19 only, not the tested step-300 checkpoint. The bug is fixed.
- **Memory setting.** The run used `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## What this supports

- With the history in context, the stage-2 cell memory adds nothing that
  depends on the session. Its records are the same for every session, so the
  readers can only add a constant. A constant gives a small, non-significant
  shift against zero records, about the same as what the LoRA control gains
  with 262 K parameters.
- Training the readers alongside an in-context history did not make the
  writer session-specific: the cosine stayed at 0.9995 from the first epoch to
  the last. The answer loss can be lowered without the record, because the
  history in the prompt already holds the answer, so nothing pushes the writer
  to change.
- This does not test a writer whose records differ across sessions. Any
  cell-memory variant still needs a writer that passes gate G first.

## Reproduction

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=experiments/issue-16-sequential-memory
.venv/bin/python $P/train_stage2.py --mode qa-context --init runs/issue-16/stage2-copy \
    --targets $P/train_targets_v1.json --out runs/issue-16/stage5-qa-context        # ~4.3 h on an RTX 5090
.venv/bin/python $P/eval_stage2.py --checkpoint runs/issue-16/stage5-qa-context \
    --out runs/issue-16/stage5-eval                                                  # ~10 min
# judge gen-{sequential,null,shuffled}.jsonl with the stage-0 rules -> judgments-*.jsonl
.venv/bin/python $P/analyze.py stage5
```

# Issue #16, stage 6: four runs from the same initialization (2026-12-10)

Protocol: `README.md` "Stage 6" (pre-registered before any run, no
amendments). Four runs trained from scratch with seed 0, so every shared part
(writer, readers, LoRA) starts from identical weights. No copy loss and no
copy-trained checkpoint. Same recipe for all: answer loss on
`train_targets_v1.json`, lr 1e-4, 20 epochs, batch 4, the same 215 training
questions. Each run is tested at its final checkpoint, with no selection.
Scripts: `train_stage2.py` (`--freeze-lora`, `--filter-context`),
`eval_stage2.py --weights last.pt`, `analyze_stage6.py`. Judged by Claude
with the stage-0 rules.

| run | history in prompt | memory | LoRA | trainable |
|---|---|---|---|---|
| 1 `stage6-lora-ctx` | yes | not used | trained | 262,144 |
| 2 `stage6-mem-ctx` | yes | trained | frozen at init (adds 0) | 46,244,868 |
| 3 `stage6-mem-lora-ctx` | yes | trained | trained | 46,507,012 |
| 4 `stage6-mem-noctx` | no | trained | frozen at init (adds 0) | 46,244,868 |

## Answer

The memory carries nothing about the session in any of the three memory
runs. With the history in the prompt:
- memory alone scores 60;
- LoRA alone scores 61;
- memory plus LoRA scores 62;
- the untrained model scores 57.

None of these differences is significant. Records from another history
(shuffled) score exactly what the run's own records score: 60 and 60 in run
2, 62 and 62 in run 3. The record cosine across sessions is above 0.99 in
every epoch of every memory run, so the writer gives every session nearly the
same record, as it did with the copy objective. Without the history in the
prompt (run 4), the memory gets 5 of 100. All three pre-declared criteria
fail, and every prediction held.

## Test partition (100 questions, judged)

| run / condition | judged | ss-user (14) | ss-assistant (11) | ss-preference (6) | multi-session (24) | temporal (25) | knowledge-update (14) | abstention (6) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| run 1 (LoRA, history) | 61.0 | 92.9 | 90.9 | 66.7 | 41.7 | 36.0 | 78.6 | 66.7 |
| run 2 own (memory, history) | 60.0 | 92.9 | 81.8 | 83.3 | 37.5 | 40.0 | 78.6 | 50.0 |
| run 2 null | 56.0 | 92.9 | 81.8 | 66.7 | 37.5 | 32.0 | 71.4 | 50.0 |
| run 2 shuffled | 60.0 | 92.9 | 81.8 | 83.3 | 37.5 | 40.0 | 78.6 | 50.0 |
| run 3 own (memory + LoRA, history) | 62.0 | 92.9 | 90.9 | 83.3 | 54.2 | 32.0 | 78.6 | 33.3 |
| run 3 null | 58.0 | 85.7 | 90.9 | 83.3 | 37.5 | 36.0 | 71.4 | 50.0 |
| run 3 shuffled | 62.0 | 92.9 | 90.9 | 83.3 | 50.0 | 36.0 | 78.6 | 33.3 |
| run 4 own (memory, no history) | 5.0 | 0.0 | 9.1 | 0.0 | 0.0 | 4.0 | 7.1 | 33.3 |
| run 4 null | 7.0 | 0.0 | 0.0 | 0.0 | 0.0 | 4.0 | 0.0 | 100.0 |
| run 4 shuffled | 4.0 | 0.0 | 9.1 | 0.0 | 0.0 | 4.0 | 7.1 | 16.7 |
| untrained 1.7B (stage 0) | 57.0 | 92.9 | 81.8 | 83.3 | 37.5 | 36.0 | 71.4 | 33.3 |
| stage-2 LoRA control | 61.0 | 92.9 | 90.9 | 83.3 | 37.5 | 40.0 | 78.6 | 50.0 |

Paired differences (95% CI, 10,000 resamples, seed 20261111):

| comparison | difference |
|---|---|
| run 2: own − null / own − shuffled | +4.0 [−1.0, +10.0] / 0.0 [0.0, 0.0] |
| run 3: own − null / own − shuffled | +4.0 [−2.0, +10.0] / 0.0 [−3.0, +3.0] |
| run 4: own − null / own − shuffled | −2.0 [−7.0, +3.0] / +1.0 [0.0, +3.0] |
| **B** run 3 own − run 1 | +1.0 [−5.0, +7.0] |
| **C** run 2 own − untrained | +3.0 [−2.0, +8.0] |
| run 1 − untrained | +4.0 [−3.0, +11.0] |
| run 1 − stage-2 LoRA control | 0.0 [−4.0, +4.0] |
| run 3 own − run 2 own | +2.0 [−5.0, +9.0] |
| run 2 own − run 1 | −1.0 [−7.0, +5.0] |
| run 3 own − untrained (not pre-declared) | +5.0 [−1.0, +11.0] |

Own and shuffled records give word-for-word identical answers on 67 of 100
questions in run 2, 79 in run 3 and 57 in run 4. Zero records change the
text more: own and null give identical answers on only 12, 16 and 0
questions. So the readers add a roughly constant signal that is the same for
every session. Removing it costs about 4 points (not significant), but
swapping in another session's records costs nothing. In run 4, zero records
make the model answer "I don't know" to almost everything. That is why
null scores 6 of 6 on abstention there and 1 of 94 elsewhere.

**Judging.** 1,000 answers:
- 340 had text identical to an answer judged in an earlier stage and kept
  that label.
- The other 660 contained 497 distinct texts. These were judged in four
  parallel batches by Claude subagents given the same written rules.
- I then checked every preference label against the labels the same
  question got in stages 0–5: building on the user's own idea or setup is
  right, generic tips are wrong. I also checked the borderline calls the
  subagents listed:
  - the temporal off-by-one allowance (e.g. 3 months for a gold of 2);
  - self-contradicting reasoning, judged wrong;
  - abstention answers that invent a side detail but do not state the asked
    value, judged right.
- No label was changed.

## Training (per epoch, means over all 215 train and 100 validation questions)

| run | train loss, epoch 1 → 20 | val loss (gold strings), epoch 1 → 20 | record cosine, epoch 1 → 20 |
|---|---|---|---|
| 1 | 0.400 → 0.233 | 12.20 → 7.09 | — |
| 2 | 0.314 → 0.162 | 6.09 → 10.40 | 0.9929 → 0.9990 |
| 3 | 0.314 → 0.156 | 6.08 → 10.51 | 0.9922 → 0.9991 |
| 4 | 1.095 → 0.758 | 5.70 → 5.56 | 0.9978 → 0.9987 |

Full per-epoch tables: `runs/issue-16/stage6-analysis.md`.

The validation loss is computed on the short gold strings, while the model
is trained on model-format answers. So it measures distance from the gold
wording and is not on the training scale.

The memory runs drive the training loss lower than LoRA alone (0.16 against
0.23) with 176× more trainable parameters. They do not score higher on test.
The extra fit does not come from session content, since the records are the
same for every session. Run 4's training loss stays at 0.76: without the
history in the prompt, the question alone does not give the answer.

## Against the pre-registration

- **A** (own − null ≥ +5 with CI > 0 and own − shuffled ≥ +5 with CI > 0):
  **not met** in run 2, run 3 or run 4. In all three, own, null and shuffled
  are within ±3 of each other or have a CI that includes 0.
- **B** (run 3 own − run 1 ≥ +5 with CI > 0): **not met**, +1.0 [−5.0, +7.0].
- **C** (run 2 own − untrained ≥ +5 with CI > 0): **not met**, +3.0 [−2.0, +8.0].
- Predictions:
  - record cosine > 0.99 throughout runs 2–4: held (lowest 0.9922, run 3
    epoch 1);
  - A fails in all three runs: held;
  - run 1 between 55 and 65: held (61);
  - run 3 own within ±4 of run 1: held (62 against 61);
  - run 2 between 50 and 62: held (60);
  - run 4 between 3 and 20: held (5).

## Deviations

None from the protocol. The runs used
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` as stated.

## What this supports

- **The memory is not the cause.** Training the memory from scratch on the
  answer loss alone, with no copy objective and no copy-trained start, still
  gives the same record for every session. The stage-2 and stage-5 results
  were not caused by the failed copy checkpoint.
- **With the history in the prompt, training adds about +3 to +5 over the
  untrained 1.7B whichever parts are trained.** None of these gains is
  significant, and the memory parts add nothing beyond what 262 K LoRA
  parameters give.
- **Checkpoint selection made no difference for the LoRA control.** The
  final checkpoint scores the same 61 as the stage-2 checkpoint selected by
  the string metric (0.0 [−4.0, +4.0]).
- **Not tested here:** a writer whose records differ across sessions. The
  answer loss does not produce one, with or without the history in context.

## Reproduction

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=experiments/issue-16-sequential-memory; R=runs/issue-16
COMMON="--targets $P/train_targets_v1.json --lr 1e-4 --epochs 20 --batch 4 --seed 0 --aux-weight 0"
run() { .venv/bin/python $P/train_stage2.py $2 $COMMON --out $R/$1 &&
        .venv/bin/python $P/eval_stage2.py --checkpoint $R/$1 --weights last.pt --conditions $3 --out $R/$1-eval; }
run stage6-lora-ctx     "--mode lora-context"                      "lora-context"              # 2.7 h on an RTX 5090
run stage6-mem-ctx      "--mode qa-context --freeze-lora"          "sequential null shuffled"  # 3.8 h
run stage6-mem-lora-ctx "--mode qa-context"                        "sequential null shuffled"  # 3.8 h
run stage6-mem-noctx    "--mode qa --freeze-lora --filter-context" "sequential null shuffled"  # 1.6 h
# judge the ten gen-*.jsonl files with the stage-0 rules -> judgments-*.jsonl
.venv/bin/python experiments/issue-16-sequential-memory/analyze.py stage6
```
