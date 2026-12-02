# Delta-rule memory on TriviaQA: existing heads vs trained interface

Dates: 2026-11-10 to 2026-11-18 (corrections and checks 2026-11-17/18);
follow-up checks and small-bank training 2026-11-19 to 2026-11-25, diagnostics 2026-11-26/30, separate
readers, slotted memory and read diagnostics 2026-11-30 to 2026-12-01 (section "Follow-up: small banks
with training")

Issue: https://github.com/Necr0x0Der/memWMLM/issues/6

## Answer

**Revised 2026-11-26: the claim (C1) is refuted at corpus scale but
partly supported on small banks once the reading side is trained.** The
original conclusion ("refuted for both variants") was written on
2026-11-18. The follow-up (section "Follow-up: small banks with training",
pre-registered step by step) changes it for small memories.

| setting | Variant 1 (Qwen's own heads) | Variant 2 (writer/reader trained on general text) |
|---|---|---|
| Corpus memory, 4,342 passages (original design) | refuted: no gain that depends on the content | refuted |
| Small banks, frozen Qwen | content signal at N = 1–4 only, never useful | not applicable (V2 always trains) |
| Small banks, trained reader | **works up to N = 16**: LoRA + per-token β, memory 54.1 / 41.4 / 26.5 at N = 1 / 4 / 16 vs 20.2 closed-book; retrieves (not useful) at 64 with wider keys | **retrieves at N = 1–64, useful at N = 1–4**: step B 48.5 / 25.0 at N = 1 / 4 vs plain Qwen 17.1; its reader lowers closed-book to 7.8 |
| vs passages in context (same N) | ~80% of the context score at N = 1, ~40% at 16; at 64 no gain over closed-book | ~70% at N = 1; below plain Qwen's closed-book from 16 |

What C1 asked, item by item (small banks, trained reader):
- above closed-book and null memory: **yes**, up to N = 16 (V1) and N = 4 (V2);
- collapses under shuffled memory: **yes**, at every N listed;
- follows answer swaps: **V2 yes** (27.6% at N = 1); **V1 only partly** (the
  swapped memory removes the right answer, 54 → 16 EM, but the swapped
  answer is said in ≤ 4%);
- approaching RAG / full context: **only at N = 1**; the gap grows with N.

So: a delta-rule memory can carry facts that Qwen uses, but only for a few
passages per memory, and only after training the read (and, for V2, the
write). It is not a factual store at corpus scale. Limits of the follow-up:
one seed, Qwen3-1.7B only, training banks ≤ 16 passages.

### Update 2026-12-02: a separate reader trained without TriviaQA, slots, and what limits the read

Everything below was pre-registered as dated README amendments
(2026-11-30 → 2026-12-01). All training here is on SQuAD only; TriviaQA is
used only for the eval. Qwen3-1.7B, one seed.

| N | 1 | 4 | 16 | 64 |
|---|---|---|---|---|
| plain Qwen, closed-book | 17.1 | 17.1 | 17.1 | 17.1 |
| SQuAD-trained LoRA + β (control) | **59.0** | 39.8 | 25.0 | 11.2 |
| reader v2 (separate network from Qwen's own query), D 128 | 56.9 | 39.5 | 23.8 | 7.4 |
| reader v2, D 4,096 | 57.8 | 40.3 | 26.4 | 16.7 |
| **16 slots + learned routing + empty-slot mask** (same size as D 4,096) | 57.5 | **45.6** | **32.3** | **21.6** |
| passage(s) in context, frozen Qwen | 70.9 | 68.4 | 62.3 | 53.8 |

- **A separate reader works only if it starts from Qwen's own query.**
  Variant R, with queries learned from scratch, learned a content-free
  prior and no retrieval. Reader v2, which starts from Qwen's query, equals
  the LoRA control at N 1–16 and leaves closed-book recall intact.
- **The drop with N is mixing in one linear state.** Splitting the same
  memory into 16 slots, with a router (trained on SQuAD) that writes each
  passage into one slot and lets the question pick slots, gives the best
  Variant-2-compliant memory. It beats one D 4,096 state at N 4 / 16 / 64
  (+5.3 / +6.0 / +4.9, CIs > 0), equals it at N 1, and is above plain Qwen
  at every N, including N 64 (+4.5 [+1.9, +7.1]). Routing is right 72–81%
  of the time at N ≥ 4 and is now the main loss there.
- **The gap to context at N 1 is the read, not the keys.** Making keys
  ordered (previous token added) or learned (a width-4 key network)
  gives no gain; the learned keys overfit SQuAD (−7.4 at N 1). A
  no-training diagnostic over an uncompressed store of the passage shows
  what a read needs. Qwen's own read gives 68.3. Removing positions costs
  8.3 and removing key lengths another 10.5. A blurry (linear-like)
  kernel loses ~47 points; a sharp one recovers 23 of them. A degree-2
  polynomial kernel, the largest a feature-map state can hold, is no
  better than linear. Qwen also keeps an attention sink inside the memory
  (the passage's first token, ~0 value, 80–97% of the memory weight in
  most layers), and any read must preserve it.
- **Implication:** a fixed-size linear state cannot give the sharp,
  positional read that context gets. The proposed next design is
  two-level: routing chooses the passage (works now), then a small softmax
  store of that passage's own Qwen keys (with positions and the sink) is
  read by normal attention. How few tokens per passage it needs is untested.

### Why memory trails context (added 2026-11-27)

Diagnostics on 2026-11-26/27 (section "Interference diagnostic and failure
examples" below) locate the gap to context mainly in the **read**, with a
smaller **write** cost:
- The delta write is lossy: only 44–57% of a passage's tokens read back as
  themselves.
- A lossless (least-squares) write gives no gain at the pre-registered
  primary point (D 4,096, N = 1: −1.7 [−4.7, +1.4]). It gives +4.2 at
  D 128, and +2–6.5 when weighted by the learned β, closing at most half
  the gap.
- Lossless writes do not slow the drop with N, so that drop is a matching
  problem.
- With the same stored keys and values, a softmax read by frozen Qwen
  matches the passage in context at N = 1 (67.7). The trained linear read
  stops at about 54.
- On the 573 questions whose passage really answers them (judged
  2026-11-30), context reaches 78.2 EM and V1 memory 56.5: memory is ~72%
  of context at N = 1, a little below the ~80% stated above.

This does not say the delta rule is a poor memory in general. DeltaNet-type
models train their keys, queries and β for the delta rule from the start.
Here, frozen Qwen keys shaped for softmax attention are reused: their
effective rank is only about 18 of 128 even with 2,600 tokens stored. The
literature also finds fixed-state models weakest at exact recall from
context:
- Zoology, arXiv:2312.04927;
- Based, arXiv:2402.18668;
- "Repeat After Me", arXiv:2402.01032;
- DeltaNet, arXiv:2406.06484.

Production delta-rule models keep some softmax attention:
- Qwen3-Next, 3 Gated DeltaNet layers (arXiv:2412.06464) per attention
  layer;
- Kimi Linear (arXiv:2510.26692), 3:1 with MLA.

Converting a pretrained transformer to linear attention takes more than a
small adapter: LoLCATs (arXiv:2410.10254), "The Mamba in the Llama"
(arXiv:2408.15237). So the result is consistent with the literature: a
delta memory grafted onto a frozen model carries content, but exact recall
through its linear read is the weak point. Training more of the model
around it, or a hybrid with an exact lookup path, are the natural next
steps. Neither has been tested here.

### Original conclusion (2026-11-18, corpus scale; still valid there)

**The claim is refuted for both variants on this setup.** A write-once
delta-rule memory over a 4,342-passage TriviaQA corpus does not let frozen
Qwen3-1.7B answer held-out questions better than closed-book, let alone
approach RAG (BM25@1: +34.2 points over closed-book on the same questions).

- **Variant 1 (existing Qwen heads)** carries a small, answer-dependent
  signal for 1–4 written passages (shrinking); it is gone at 16 passages and
  absent at corpus scale, with or without adaptation (trained gates, LoRA).
  Adaptation is required and does not suffice: LoRA's gain is plain
  fine-tuning (identical with an empty memory).
- **Variant 2 (new writer/reader trained on general text)** never learned to
  retrieve: at all four memory sizes the trained interface performs the same
  with the right memory as with a memory of unrelated text. After a series of
  pre-declared development fixes it stores a little content for 1–4
  sentences, nothing at 64.
- **Expanded keys (Variant 1 with key size D ∈ {512…4096}):** a bigger
  memory does not help at corpus scale. Hebbian stays at closed-book level
  (dev_in 18.6–19.3 vs 18.2, identical with an answer-swapped memory); the
  delta rule stays harmful (4.1–8.2). *Corrected 2026-11-18:* this does not
  show that capacity is not the bottleneck — 184k written tokens far exceed
  any tested key size. A direct small-bank test (section "Corrections and
  capacity test") found that 32× more key space does not extend the content
  signal to more passages (both models), though it makes the read much less
  harmful. So the frozen read itself is limiting; capacity is not ruled out
  at corpus scale. A rerun of D 4,096 on the full memory with both fixes
  is still below closed-book and equal to the answer-swapped memory (except
  1.7B delta, +1.2 over swapped but −9.8 vs closed-book).
- **Qwen3-4B (optional check)** gives the same answer at corpus scale:
  closed-book 35.2, BM25@1 60.5, and no frozen, adapted, expanded-key or
  V2 (d 512 … 4096) memory beats its own answer-swapped memory (LoRA's +1.8 is again matched with `S = 0`). Two
  things differ from 1.7B: (1) on small banks the frozen answer-dependent
  signal is stronger at N = 1 (+10 vs shuffled); the first run also met the
  pre-registered criterion at 16 passages, but that did **not** replicate
  with the first-token fix (2026-11-18: signal at N = 1 only), and the read
  lowers EM from 33.8 to ~5 at N = 16; (2) the final V2b configuration
  passes its WikiText decision rule, but on TriviaQA it falls to 8.4 vs 35.2
  closed-book, no better than its answer-swapped memory.

In no condition does the model reproduce a swapped (counterfactual) answer
from memory (follow ≤ 0.1% everywhere, both models; 25–32% when the same
swapped passage is in context).

## Setup

- Model: `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`,
  frozen, BF16, chat template with `enable_thinking=False`, greedy, ≤ 32 new
  tokens. Prompt `triviaqa_short_answer_v1` (as issue #5).
- Data: TriviaQA RC v1.0 (`artifacts/triviaqa/`, gitignored), one
  answer-bearing evidence sentence window per question as its passage
  (`prepare_banks.py`), alias-disjoint train/dev construction
  (`prepare_global.py`, manifest `runs/delta-rule/global-v1/manifest.json`).
- **Global memory (primary):** one memory written once from 4,342 passages
  (183,667 tokens; shuffled order, seed 20261113), then all questions asked
  against that fixed memory without passages in context. Question groups
  (512 each): `train_seen` (passage written, question used for V1
  adaptation), `train_heldout` (passage written, never trained on), `dev_in`
  (dev question, passage written), `dev_out` (dev question, no passage
  written). dev_in vs closed-book and vs BM25@1 is the primary comparison;
  dev_out measures harm.
- Controls: null memory (`S = 0`, equals closed-book for frozen readers),
  shuffled memory (small banks), counterfactual memory (each dev_in passage
  with its answer swapped for another question's answer; "follow" = model
  outputs the swapped-in answer), novel questions (`train_heldout`,
  `dev_out`), memory trained with `S = 0` (fine-tuning control), and the
  known/unknown split below (contamination).
- Protocol: fixed in `README.md` before each run; every later change is a
  dated amendment there. Raw logs in `NOTES.md`.

## Baselines (dev_in, 512 questions)

| Condition | EM % | Δ vs closed-book [95% CI] |
|---|---:|---|
| closed-book | 18.2 | — |
| BM25@1 over the written corpus, passage in context | 52.3 | +34.2 [+29.3, +39.3] |

Small banks (1,024 dev questions, `banks-v2`): oracle passage in context
70.9; full context 68.4 / 62.3 / 53.8 at N = 4 / 16 / 64; BM25@1 67.5 /
66.9 / 65.1. With question-blind passage selection (`banks-first-v1`)
BM25@1 drops to 54.9 / 51.3 / 47.7 (oracle 67.9), so the overlap selection
favours BM25.

## Variant 1 — delta rule on existing Qwen heads

Pre-RoPE `k_norm`ed keys and values of every KV head (28 layers × 8 heads)
written into a 128 × 128 state per head; every query head reads its group's
state with its pre-RoPE query; `gate · read` is added to the attention
output before `o_proj`. Keys are centred with a calibration mean.

### Small banks (frozen, no training)

1,024 dev questions; closed-book 17.1. EM %:

| Config | N = 1 | 2 | 4 | 16 |
|---|---:|---:|---:|---:|
| delta β=α=1, g 0.2 (pre-registered) | **21.6** | 18.8 | 13.3 | 0.4 |
| shuffled memory | 15.7 | 13.4 | 10.5 | 0.9 |
| counterfactual memory | 17.4 | 14.6 | 11.0 | 0.4 |
| delta β 0.5, α 0.99, g 0.5 (tuned on calibration) | **25.1** | 15.5 | 10.3 | 6.0 |
| Hebbian β = 1/T, g 4 (tuned on calibration) | 23.4 | 19.1 | 17.3 | 17.0 |

At N = 1 the pre-registered memory beats closed-book by +4.5 [+2.4, +6.5],
shuffled by +5.9 [+3.8, +7.9] and counterfactual by +4.2 [+2.4, +6.0];
counterfactual follow 0% (in context 32.2%). The signal is answer-dependent
but tiny (~6% of the oracle-in-context gain) and shrinks with N: vs
shuffled / counterfactual memory +5.5 / +4.3 at N = 2, +2.7 [+1.0, +4.5] /
+2.2 [+0.5, +4.0] at N = 4, −0.5 [−1.2, +0.1] / 0.0 [−0.4, +0.4] at N = 16
(paired bootstrap, seed 20261111). An earlier draft said "gone by N = 4";
that was wrong, the N = 4 difference is small but excludes 0.

### Global memory, frozen and adapted (seeds 0/1/2)

Adaptation trained on TriviaQA-train questions (`train_seen` +
`train_other`, 3,318 questions, 2 epochs, batch 16 = 416 steps) against the
global memory. dev_in EM %:

| Stage | rule | memory (s0/s1/s2) | S = 0 (s0/s1/s2) | counterfactual |
|---|---|---|---|---|
| frozen | delta β 0.5 | 0.0 | 18.2 | 0.0 |
| frozen | Hebbian β 1/T, g 2 / g 4 | 17.2 / 16.8 | 18.2 | 17.4 / 16.6 |
| gates (448 params) | delta | 0 / 0 / 0 | 18.2 | 0 |
| gates | Hebbian | 19.9 / 20.1 / 20.1 | 18.2 | within 0.4 |
| LoRA r8 on q/o (1.84 M) | delta | 9.2 / 10.6 / 9.0 | 20.5 / 19.1 / 19.5 | within 0.8 |
| LoRA r8 | Hebbian | 24.6 / 25.6 / 25.8 | 24.8 / 24.6 / 25.8 | within 0.4 |
| LoRA r8 trained with S = 0 | — | — | 24.4 / 24.6 / 26.0 | — |

Paired dev_in CIs (seed 0): LoRA Hebbian vs closed-book +6.4 [+3.3, +9.8],
its own S = 0 +6.6 [+3.5, +9.8]; vs counterfactual memory −0.2 [−0.6, 0.0].
Gate Hebbian +1.8 [0.0, +3.5], vs counterfactual 0.0. The delta state at
corpus scale is ill-conditioned (mean Frobenius norm 1,351 per head vs 5.5
Hebbian) and its read destroys generation.

**Adaptation:** required (frozen global delta reads 0%), and gates or LoRA do
not make the memory carry facts: every gain is identical with an empty or
answer-swapped memory, and identical for dev_in and dev_out.

### Expanded keys (capacity test)

Same frozen Variant 1, but each head's 128-dim key (and query) is expanded
with DPFP (`[relu(x), relu(−x)]` then products with ν rolled copies) to
D = 256ν ∈ {512, 1024, 2048, 4096}, so each head's state is D × 128 instead
of 128 × 128 (4–32× the memory). No training. The gate is chosen per run by
`train_seen` EM only (README amendment); dev groups untouched by selection.
EM %, 512 questions per group:

| rule, D | gate | train_seen | train_heldout | dev_in | dev_out | cf dev_in (follow) |
|---|---|---:|---:|---:|---:|---|
| closed-book | — | 21.9 | 25.6 | 18.2 | 16.0 | — |
| delta β 0.5, 512 | 0.1 | 8.4 | 9.8 | 8.2 | 7.0 | 8.2 (0) |
| delta, 1024 | 0.1 | 4.5 | 5.7 | 4.1 | 5.1 | 4.5 (0) |
| delta, 2048 | 0.1 | 10.7 | 13.5 | 7.8 | 10.2 | 8.4 (0) |
| delta, 4096 | 0.1 | 10.2 | 10.9 | 6.6 | 9.0 | 6.0 (0) |
| Hebbian β 1/T, 512 | 2 | 21.1 | 23.8 | 19.3 | 16.8 | 19.5 (0) |
| Hebbian, 1024 | 2 | 21.7 | 24.8 | 18.8 | 17.2 | 18.6 (0) |
| Hebbian, 2048 | 2 | 21.5 | 24.2 | 18.6 | 17.2 | 18.6 (0) |
| Hebbian, 4096 | 2 | 20.9 | 24.4 | 18.8 | 17.2 | 18.9 (0) |

Paired dev_in CIs: Hebbian D 512 vs closed-book +1.2 [−0.6, +2.9], vs
counterfactual −0.2 [−0.6, 0.0]; Hebbian D 4096 +0.6 [−1.2, +2.3] / −0.2
[−1.0, +0.4]; delta D 2048 −10.4 [−13.5, −7.2] / −0.6 [−1.8, +0.6].

Larger D does not move any group, dev_in (passage written) is no better than
dev_out (not written), and the answer-swapped memory scores the same. For the
delta rule every gate above the smallest (0.1) gives 0% and EM falls
monotonically with the gate, so a smaller gate would only approach
closed-book. Expanded keys therefore do not change the Variant 1 answer at
corpus scale. (*2026-11-18:* this run centred keys but not queries before
DPFP, and the corpus exceeds every tested key size, so it is not a capacity
test; see "Corrections and capacity test". The D 4,096 row is superseded
by "Global expanded-key rerun with both fixes".)

## Variant 2 — trained writer/reader on general text

New `DeltaInterface` at decoder layer 14: writer `k = norm(W_K x)`,
`v = W_V x`, per-token `β = σ(w_β x)`, exact delta rule into one `d × d`
state; reader `q = norm(W_Q x)`, layer output `h + W_O (qᵀS)`, `W_O`
zero-initialised. Qwen frozen. Trained only on WikiText-103 sentence cloze
(120k train sentences; answer-leakage filter against all TriviaQA aliases of
the corpus): each step writes N random sentences into a fresh S and asks 32
fill-in-the-blank questions about them; 2,000 steps × 32 queries = 64,000
presented queries (~2.4 M sentence writes). Nothing tuned on TriviaQA.

### Pre-registered run (seed 0)

| d | params | dev_in | dev_out | cf dev_in (follow) | dev_in at corpus 512 / 1,024 / 2,048 | WikiText cloze N 1,024 / closed |
|---|---:|---:|---:|---|---|---|
| 512 | 4.2 M | 17.8 | 15.4 | 17.6 (0) | 17.0 / 17.2 / 17.4 | 2.7 / 1.4 |
| 1024 | 8.4 M | 18.4 | 17.0 | 18.8 (0) | 17.8 / 18.4 / 18.0 | 2.7 / 1.4 |
| 2048 | 16.8 M | 17.6 | 15.8 | 18.0 (0) | 17.4 / 17.2 / 17.4 | 2.9 / 1.4 |
| 4096 | 33.6 M | 15.6 | 16.0 | 15.6 (0) | 15.2 / 15.2 / 15.2 | 2.5 / 1.4 |

Closed-book: dev_in 18.2, dev_out 16.0. dev_in vs closed-book: −0.4
[−3.3, +2.5] / +0.2 [−2.7, +2.9] / −0.6 [−3.5, +2.3] / −2.5 [−5.3, +0.2];
d = 4096 vs its counterfactual memory 0.0 [−1.2, +1.0]. d = 4096 was trained
with write chunk 512 (chunk 1024 ran out of GPU memory at step ~575; the
chunked delta rule is exact for any chunk size).

**Why it fails — the positive control.** Teacher-forced WikiText loss of
the d = 2048 interface with the *right* memory vs a memory of *other*
sentences: 7.06 vs 7.04 (N = 1), 2.96 vs 2.97 (N = 512). The trained
interface reduces loss from ~7 to ~3 with *any* memory: it learned a
content-independent prior of the cloze answers, not retrieval.

### Development (V2b, WikiText only, pre-declared decision rule)

Diagnosed and addressed in turn (each a README amendment; details in NOTES):
key and value from the same token (→ key t, value t+1); large banks only (→
N ∈ {1, 4, 16}); generic-bias shortcut (→ learned constant state S0);
Qwen layer-14 massive activation (dim 1999, mean |x| 25 vs median 0.44;
keys' mean pairwise cosine 0.46 → 0.65 after training; → fixed per-dimension
standardisation, cosine 0.01); answer-format confound (→ 3 worked examples
as chat turns). Final pilot (d = 1024, 256 queries):

| N | loss real / wrong / none | EM real / wrong |
|---|---|---|
| 1 | 3.39 / 3.61 / 7.03 | 1.6 / 1.2 |
| 4 | 3.13 / 3.22 / 6.72 | 3.1 / 2.0 |
| 64 | 3.40 / 3.39 / 6.89 | 1.6 / 1.6 |
| 1,024 | 3.32 / 3.26 / 6.73 | 0.8 / 1.6 |

Decision rule (fixed before the pilot): proceed only if the loss gap at
N = 1 is ≥ 0.1 and real EM > wrong EM at N = 64. The first holds (0.23), the
second does not, so **Variant 2 is reported negative** and was not evaluated
again on TriviaQA.

## Qwen3-4B (optional check)

`Qwen/Qwen3-4B` at `1cfa9a7208912126459214e8b04321603b3df60c`, same data,
prompt and scoring; plan and success criterion fixed in the README amendment
before any 4B result (`run_original.sh 4b`, outputs `runs/delta-rule/qwen3-4b/`).
Adapted runs and V2b used token-weighted micro-batches to fit 24 GB (README
notes). The criterion: 4B changes this issue's answer only if a memory beats
on dev_in both closed-book (or its own `S = 0`) and its answer-swapped memory,
CIs excluding 0; or, on small banks, memory beats both shuffled and
counterfactual memory at N ≥ 4.

**Global memory, dev_in EM %** (512 questions; seeds 0/1/2 for adapted runs;
CIs seed 0, vs 4B closed-book):

| Condition | memory | S = 0 | counterfactual (follow) | vs closed-book | vs counterfactual |
|---|---|---|---|---|---|
| closed-book | 35.2 | — | — | — | — |
| BM25@1 | 60.5 | — | — | +25.4 [+20.5, +30.3] | — |
| frozen delta β 0.5, g 0.1 (by train_seen) | 0.4 | 35.2 | 0.2 (0) | | |
| frozen Hebbian, g 2 (by train_seen) | 34.6 | 35.2 | 34.6 (0) | | |
| gates (1,152) delta | 28.3 / 19.0 / 18.8 | 35.2 | 28.7 / 19.7 / 19.5 (0) | −6.8 [−10.7, −2.9] | −0.4 [−1.6, +0.6] |
| gates Hebbian | 35.2 / 35.4 / 35.4 | 35.2 | 35.0 / 35.4 / 35.2 (0) | 0.0 [−2.1, +2.1] | +0.2 [0.0, +0.6] |
| LoRA r8 (3.84 M) delta | 25.6 / 23.4 / 32.4 | 35.5 / 35.2 / 36.1 | 25.6 / 23.0 / 31.8 (0) | −9.6 [−13.7, −5.5] | 0.0 |
| LoRA r8 Hebbian | 36.9 / 39.1 / 36.5 | 37.5 / 40.4 / 37.5 | 36.7 / 39.3 / 36.7 (0) | +1.8 [−1.8, +5.3] | +0.2 [−0.4, +1.0] |
| LoRA r8 trained with S = 0 | 0 / 0 / 0 | 37.3 / 38.9 / 37.7 | 0 (0) | S = 0: +2.1 [−1.2, +5.7] | — |
| V2 pre-registered, d 512, layer 18 | 31.5 | 35.2 | 31.5 (0) | −3.7 [−7.4, −0.2] | 0.0 [−0.6, +0.6] |
| V2 pre-registered, d 1024, layer 18 | 31.5 | 35.2 | 30.9 (0) | −3.7 [−7.2, −0.2] | +0.6 [−0.6, +1.8] |
| V2 pre-registered, d 2048, layer 18 | 28.1 | 35.2 | 27.9 (0) | −7.0 [−10.5, −3.7] | +0.2 [−0.8, +1.2] |
| V2 pre-registered, d 4096, layer 18 | 20.1 | 35.2 | 19.7 (0) | −15.0 [−19.1, −10.9] | +0.4 [−0.4, +1.2] |
| V2b final config (passed WikiText rule) | 8.4 | 35.2 | 9.8 (0) | −26.8 [−31.1, −22.7] | −1.4 [−2.9, 0.0] |

dev_out closed-book 32.4; no condition gains more on dev_in (passage written) than on
dev_out (not written); e.g. LoRA Hebbian dev_out 37.3 / 39.1 / 37.5 (NOTES).
The frozen gate sweep repeats 1.7B: delta reads 0% above g 0.1, Hebbian
train_seen 38.5 / 39.5 / 38.9 / 24.2 at g 1 / 2 / 4 / 8 vs closed-book 39.7.

V2 widths d 512 / 2,048 / 4,096 were added on 2026-11-17 (README amendment
"4B coverage"; d 4,096 trained with micro-batches and write chunk 2,048 to
fit memory, an exact change). As at 1.7B, width does not help: the wider
the interface, the lower dev_in, and right = answer-swapped memory at every
width. Corpus-size curve (dev_in at 512 / 1,024 / 2,048 / 4,342 stored
passages): d 512 31.5 / 31.1 / 31.6 / 31.5; d 2,048 31.1 / 29.5 / 29.3 /
28.1; d 4,096 29.9 / 27.9 / 23.2 / 20.1. Probe (WikiText val, loss real /
unrelated memory): no width separates them (largest gap d 4,096 at N 64,
4.07 / 4.34, EM 3.9 / 3.1 of 256; at N 1 all within 0.03).

**V1 expanded keys, 4B** (frozen heads, DPFP keys of size D, gate chosen on
train_seen, ties → smaller; 2026-11-17 amendment). EM %:

| run | gate | train_seen | train_heldout | dev_in | dev_out | cf dev_in (follow) |
|---|---|---|---|---|---|---|
| closed-book | — | 39.7 | 40.6 | 35.2 | 32.4 | — |
| delta D 512 | 0.1 | 31.8 | 29.7 | 24.6 | 22.7 | 24.0 (0) |
| delta D 1,024 | 0.1 | 18.9 | 17.8 | 14.1 | 13.9 | 14.4 (0) |
| delta D 2,048 | 0.1 | 30.1 | 29.9 | 23.6 | 20.3 | 23.2 (0) |
| delta D 4,096 | 0.1 | 31.8 | 30.9 | 25.0 | 23.4 | 25.2 (0) |
| Hebbian D 512 | 2 | 38.9 | 38.1 | 31.1 | 32.4 | 30.5 (0) |
| Hebbian D 1,024 | 2 | 37.7 | 37.9 | 32.8 | 33.0 | 33.0 (0) |
| Hebbian D 2,048 | 2 | 38.1 | 39.3 | 33.6 | 33.8 | 34.0 (0) |
| Hebbian D 4,096 | 2 | 38.7 | 38.9 | 34.0 | 34.2 | 34.2 (0) |

dev_in CIs: delta D 4,096 vs closed-book −10.2 [−13.5, −6.8], vs
counterfactual −0.2 [−1.2, +0.6]; Hebbian D 4,096 −1.2 [−3.5, +1.0] and
−0.2 [−1.0, +0.6]. Both selected gates sit at the low edge of their grids
(as at 1.7B for delta); per the amendment this is reported, not re-tuned —
lower gates move toward `S = 0` = closed-book. Same picture as 1.7B: a
bigger key space does not make the frozen heads read written facts (these
runs used uncentred queries; see the 2026-11-18 capacity test, and the
fixed D 4,096 rerun under "Global expanded-key rerun with both fixes").

**Small banks** (banks-v2, 1,024 dev questions, frozen delta β = α = 1, g 0.2,
centred keys, as pre-registered for 1.7B). EM %; closed-book 33.8, oracle
passage in context 74.7, counterfactual passage in context 21.3 (follow 24.7):

| N | memory | shuffled | counterfactual (follow) | memory − shuffled | memory − counterfactual |
|---|---:|---:|---|---|---|
| 1 | 37.8 | 26.8 | 29.2 (0.1) | +11.0 [+8.6, +13.5] | +8.6 [+6.7, +10.5] |
| 4 | 18.4 | 16.3 | 15.7 (0) | +2.1 [−0.2, +4.3] | +2.6 [+1.1, +4.3] |
| 16 | 6.7 | 4.9 | 4.2 (0) | +1.9 [+0.1, +3.6] | +2.5 [+1.3, +3.9] |

1.7B for comparison (same test): memory − shuffled / − counterfactual +2.7 /
+2.2 at N = 4 (both CIs exclude 0), −0.5 / 0.0 at N = 16.

**Variant 2 positive control** (`probes.py v2`, WikiText val, loss right /
unrelated memory; EM right / unrelated):

| N | V2 pre-registered | V2b final config |
|---|---|---|
| 1 | 6.88 / 6.85; 1.6 / 1.6 | 3.06 / 3.26; 5.9 / 3.9 |
| 4 | 5.55 / 5.63; 4.3 / 4.3 | 2.86 / 2.92; 5.5 / 4.7 |
| 64 | 2.83 / 2.81; 4.7 / 4.3 | 2.99 / 3.02; 4.7 / 3.5 |
| 1,024 | 3.04 / 3.04; 7.0 / 8.6 | 3.95 / 3.67; 2.3 / 3.1 |

V2b passes the pre-declared rule (gap 0.20 ≥ 0.1 at N = 1; real EM > wrong EM
at N = 64, by 3 of 256 queries) and was therefore evaluated on TriviaQA
(table above): dev_in falls with corpus size (17.6 / 11.3 / 6.1 at 512 /
1,024 / 2,048 passages, 8.4 at 4,342), and its WikiText cloze EM with 1,024+
stored sentences (1.0) is below no memory (2.3). It was trained on N ≤ 16
only, so it does not hold up at the scale it is used at.

**Verdict against the pre-registered criterion.** Global memory: not met by
any condition (including the 2026-11-17 V2 widths and expanded keys). Small banks: met at N = 16 (not at N = 4, where the shuffled
CI includes 0) in this run; *not replicated* with the 2026-11-18 first-token
fix at the same gate (N = 16: +0.3 [−1.3, +2.0] vs shuffled), so treat it
as not robust. Read together: a larger model keeps a small answer-dependent
trace of a few written passages longer, but the same read costs far more EM
than it adds, and nothing of it survives at corpus scale. The answer to the
issue does not change; the small-bank part is a 4B difference worth noting.

## Corrections and capacity test (2026-11-18)

An independent code review (no access to these conclusions) found no bug
that makes memory content irrelevant: the answer-swapped passages differ
from the originals (512/512 global, 1,024/1,024 banks-v2), the state is read
on every decoding step, and GQA head mapping, k⊗v layout, padding masks,
cache keys, V2 label alignment and scoring are correct. It found three
problems, recorded in a README amendment before the test below:

1. **Dropped first token.** Qwen3 adds no BOS, so skipping the "sink"
   position dropped the first content token of every written passage (the
   answer starts there in 61 of 1,024 eval passages). Fixed with
   `--sink-prefix` (an `<|endoftext|>` in front, which is what gets
   skipped). Earlier runs are not rerun. Check that this does not hide an
   effect (`analyze.py first-token`, output in `records/runs.jsonl`, path `check_first_token.out`):
   on the 483 of 512 dev_in questions whose passage does not start with the
   answer (answer fully written), memory − answer-swapped memory is within
   [−1.2, +0.6] for every global run (both models, all V1 and V2
   conditions), the same as on all 512. In WikiText (V2 training) the answer
   starts the sentence in 15 of 4,596 val rows.
2. **Uncentred queries with expanded keys.** Keys were centred before DPFP,
   queries were not. Fixed with `--center-queries`. Earlier expanded-key
   runs used the mismatch.
3. **"Capacity is not the bottleneck" was overstated** (the corpus far
   exceeds every tested key size). Corrected above.

**Capacity test** (banks-v2, 1,024 eval questions, frozen V1, delta
β = α = 1, centred keys, sink fix; A = plain keys D 128, B = DPFP D 4,096
with centred queries; gate chosen on the calibration split by memory −
shuffled at N = 16). Gates: 1.7B A 0.05 (grid edge), B 0.1; 4B A 0.2,
B 0.1. EM %; differences with paired 95% CIs; follow ≤ 0.1 everywhere:

| model, config | N | memory | shuffled | cf | memory − shuffled | memory − cf |
|---|---:|---:|---:|---:|---|---|
| 1.7B A (closed 17.1) | 1 | 18.0 | 16.9 | 17.2 | +1.1 [0.0, +2.1] | +0.8 [0.0, +1.7] |
| | 4 | 17.9 | 17.0 | 17.9 | +0.9 [−0.4, +2.1] | 0.0 [−0.8, +0.8] |
| | 16 | 17.1 | 17.5 | 17.6 | −0.4 [−1.8, +1.0] | −0.5 [−1.5, +0.5] |
| | 64 | 16.0 | 16.2 | 15.8 | −0.2 [−1.7, +1.3] | +0.2 [−0.8, +1.2] |
| 1.7B B | 1 | 18.6 | 16.8 | 18.4 | +1.8 [+0.3, +3.2] | +0.2 [−0.9, +1.3] |
| | 4 | 17.2 | 15.4 | 16.8 | +1.8 [+0.3, +3.2] | +0.4 [−0.7, +1.6] |
| | 16 | 16.5 | 16.0 | 16.0 | +0.5 [−1.0, +2.0] | +0.5 [−0.8, +1.7] |
| | 64 | 15.1 | 14.7 | 15.3 | +0.4 [−1.2, +2.0] | −0.2 [−1.4, +1.1] |
| 4B A (closed 33.8) | 1 | 36.9 | 26.7 | 29.9 | +10.3 [+7.8, +12.7] | +7.0 [+5.1, +9.0] |
| | 4 | 17.1 | 14.8 | 16.4 | +2.2 [0.0, +4.5] | +0.7 [−1.1, +2.4] |
| | 16 | 5.1 | 4.8 | 3.3 | +0.3 [−1.3, +2.0] | +1.8 [+0.6, +2.9] |
| | 64 | 1.1 | 3.5 | 1.0 | −2.4 [−3.6, −1.4] | +0.1 [−0.3, +0.5] |
| 4B B | 1 | 36.7 | 32.5 | 34.2 | +4.2 [+2.7, +5.8] | +2.5 [+1.6, +3.6] |
| | 4 | 33.7 | 31.8 | 33.2 | +1.9 [+0.4, +3.4] | +0.5 [−0.5, +1.5] |
| | 16 | 31.9 | 32.0 | 32.4 | −0.1 [−1.7, +1.5] | −0.5 [−1.6, +0.6] |
| | 64 | 31.4 | 30.5 | 31.3 | +1.0 [−0.5, +2.4] | +0.1 [−1.2, +1.4] |

**Against the pre-registered criterion:** N\* (largest N where memory beats
both controls) is 0 for both 1.7B configs and 1 for both 4B configs, so
N\*(B) ≤ N\*(A) in both models: 32× more key space does **not** extend the
content signal to more passages. What it changes is the harm: at 4B,
N = 64, memory EM is 31.4 with D 4,096 vs 1.1 with D 128 (closed-book 33.8);
bigger keys cut interference noise, but what is left is not
answer-specific. Conclusion: the frozen Variant 1 read is limited by the
read itself (Qwen's query–key similarity does not pick out the right stored
tokens), not only by state size; at corpus scale capacity is an additional
limit that these runs do not measure.

Caveats: the gate was selected on a noisy criterion (calibration
differences ≤ 2.2 points). 1.7B A landed on the grid edge 0.05, a weak read
that also loses the earlier 1.7B N = 1 signal (+4.5 at gate 0.2), so the
1.7B rows are weak evidence (resolved by the equal-gate check below). 4B A used the same gate as the first 4B run
(0.2): its N = 1 signal reproduces (+10.3 vs +11.0), its N = 16 signal does
not. Outputs `runs/delta-rule/capacity/`, queue `run_original.sh capacity`, gate
selection `analyze.py select-gate`.

**1.7B sensitivity check at equal gates** (README amendment 2026-11-18;
labelled check, does not replace the pre-registered result). Because 1.7B A
was selected at the grid edge, A and B were compared at the same fixed
gates. Same split and CIs; closed-book 17.1:

| config, gate | N | memory | shuffled | cf | memory − shuffled | memory − cf |
|---|---:|---:|---:|---:|---|---|
| A, 0.1 | 1 | 19.8 | 16.6 | 17.5 | +3.2 [+1.7, +4.8] | +2.3 [+1.2, +3.5] |
| | 4 | 18.8 | 17.3 | 17.8 | +1.5 [−0.2, +3.1] | +1.0 [−0.4, +2.3] |
| | 16 | 15.5 | 15.8 | 14.6 | −0.3 [−2.1, +1.4] | +0.9 [−0.6, +2.2] |
| | 64 | 8.1 | 8.0 | 7.6 | +0.1 [−1.6, +1.8] | +0.5 [−0.6, +1.6] |
| B, 0.1 (= eval-B above) | 1–64 | 18.6 → 15.1 | | | see above | N\* = 0 |
| A, 0.2 | 1 | 21.0 | 15.6 | 17.2 | +5.4 [+3.3, +7.4] | +3.8 [+2.1, +5.6] |
| | 4 | 14.4 | 12.0 | 13.3 | +2.3 [+0.6, +4.2] | +1.1 [−0.7, +2.8] |
| | 16 | 2.1 | 1.8 | 2.1 | +0.4 [−0.7, +1.5] | +0.1 [−0.9, +1.1] |
| | 64 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| B, 0.2 | 1 | 14.5 | 11.8 | 11.6 | +2.6 [+0.8, +4.5] | +2.8 [+1.4, +4.3] |
| | 4 | 13.7 | 13.1 | 12.2 | +0.6 [−1.2, +2.3] | +1.5 [+0.3, +2.7] |
| | 16 | 11.2 | 11.6 | 11.3 | −0.4 [−2.0, +1.3] | −0.1 [−1.5, +1.3] |
| | 64 | 5.8 | 6.3 | 6.0 | −0.6 [−1.9, +0.7] | −0.2 [−1.3, +0.9] |

N\*: gate 0.1 A 1, B 0; gate 0.2 A 1, B 1. So N\*(B) ≤ N\*(A) at both
gates: the 1.7B conclusion does not depend on the edge gate, and 1.7B now
matches 4B (signal at one passage only; bigger keys do not extend it but
make the read less harmful, e.g. N = 64 at gate 0.2: 5.8 vs 0.0). The
earlier caveat that the 1.7B rows are weak evidence is resolved by this
check. Queue `run_original.sh capacity-sens`, outputs
`runs/delta-rule/capacity/1.7b/sens-*`.

### Global expanded-key rerun with both fixes (2026-11-18)

The largest expanded-key setting rerun on the full 4,342-passage memory with
both fixes (sink prefix, centred queries); same gate grids and `train_seen`
selection (README amendment 2026-11-18). These replace the D 4,096 rows of
the two expanded-key tables above as the reference; the other rows stay as
labelled (uncentred queries, first token dropped). EM %, 512 per group:

| model, rule | gate | train_seen | train_heldout | dev_in | dev_out | cf dev_in (follow) |
|---|---|---:|---:|---:|---:|---|
| 1.7B closed-book | — | 21.9 | 25.6 | 18.2 | 16.0 | — |
| 1.7B delta, D 4,096 | 0.1 | 9.0 | 10.7 | 8.4 | 9.0 | 7.2 (0) |
| 1.7B Hebbian, D 4,096 | 2 | 16.4 | 18.4 | 14.7 | 13.7 | 14.8 (0) |
| 4B closed-book | — | 39.7 | 40.6 | 35.2 | 32.4 | — |
| 4B delta, D 4,096 | 0.1 | 36.3 | 32.6 | 29.9 | 26.9 | 30.1 (0) |
| 4B Hebbian, D 4,096 | 2 | 37.1 | 37.1 | 31.8 | 28.7 | 31.6 (0) |

Paired dev_in CIs (memory − closed-book / memory − answer-swapped memory):

| model, rule | vs closed-book | vs answer-swapped |
|---|---|---|
| 1.7B delta | −9.8 [−12.9, −6.8] | +1.2 [+0.4, +2.1] |
| 1.7B Hebbian | −3.5 [−6.4, −0.8] | −0.2 [−0.6, 0.0] |
| 4B delta | −5.3 [−7.8, −2.7] | −0.2 [−1.0, +0.6] |
| 4B Hebbian | −3.3 [−6.1, −0.6] | +0.2 [−0.6, +1.0] |

**Against the criterion:** not met by any run; every run is below
closed-book. 1.7B delta is the only run where memory beats the swapped
memory (+1.2), a small content trace far smaller than the 9.8 points the
read costs. Compared with the flawed runs: 4B delta is less harmful (29.9
vs 25.0 dev_in), Hebbian is more harmful at both sizes (1.7B 14.7 vs 18.8,
4B 31.8 vs 34.0); centring the queries changes the read's scale, so the
same gate is a stronger read. All selected gates are again the smallest in
their grid, and larger gates give 0 EM; as before this is reported, not
re-tuned, because a smaller gate only moves toward `S = 0` = closed-book.
The answer does not change: with both fixes, expanded keys on the full
memory do not make the frozen heads read written facts. Outputs
`runs/delta-rule/expand-fixed/`, queue `run_original.sh expand-fixed`, selection
`analyze.py select-expand {1.7b,4b} runs/delta-rule/expand-fixed/{1.7b,4b}`.

## Failure examples (dev_in, 1.7B, seed 0)

Questions that closed-book gets wrong and BM25@1 gets right, so the written
passage does contain the answer. The adapted memory (V1 LoRA Hebbian) answers
exactly what it answers with the answer-swapped memory, i.e. the passage is
never used:

| Question (shortened) | gold | swapped-in | closed-book | BM25@1 | V1 LoRA memory / swapped memory | V2 d 4096 |
|---|---|---|---|---|---|---|
| expression derived from a "ragman roll"? | rigmarole | johansberg | ragman roll | rigmarole | ragman roll / ragman roll | Ragman |
| term for a granite paving block (Belgian block)? | sett | johnson jack | cobbles | sett | cobbles / cobbles | Cobbles |
| substance that continually deforms under stress? | fluid | fabrics | Deformable substance | Fluid. | fluids / fluids | Newtonian |

Typical pattern: adaptation fixes answer *format* ("fluids" instead of a
paraphrase), which is why the LoRA rows gain the same with `S = 0`; no
condition ever outputs the swapped-in answer. Per-question predictions:
`runs/delta-rule/global-v1/runs/*/{memory,counterfactual,null}-*.jsonl`.

## Follow-up: small banks with training (2026-11-19 → 2026-12-01)

Requested by the maintainer's scepticism after the PR. Every step was
pre-registered as a dated README amendment before its results; full tables,
CIs and examples are in `NOTES.md` (sections of the same dates), analysis
scripts in `ci/`. Setup throughout: Qwen3-1.7B, banks-v2 eval (1,024
questions in banks of N consecutive questions; each question reads the
memory written from its bank's N passages), greedy exact match, paired
bootstrap 95% CIs (10,000 resamples, seed 20261111). Controls: *shuffled*
= N calibration passages; *counterfactual* = the bank's passages with the
answer swapped. N\* = largest N at which memory beats both with CI > 0.
Frozen Qwen closed-book: 17.1.

### Sanity checks (frozen Qwen, no training)

| check | finding |
|---|---|
| Store alone (`sanity.py kv`) | Delta-rule store retrieves exact keys ~97–100% up to 2,048 facts (D 8,192); code is correct. |
| Answer injection (`sanity.py inject`) | Memory → soft tokens → frozen Qwen: 21 → 62 EM at 256 facts with question keys; passage keys lose most of it. |
| Uncompressed softmax memory (`run_followup.sh knn-upper`) | Upper bound for frozen heads: 67.7 / 49.7 / 32.4 / 11.3 at N 1 / 4 / 16 / 64; N\* 64. |
| Whitened keys (`run_followup.sh whiten`) | Keys spread out (rank 18 → 88) but no content signal beyond N 1. |
| Self-read, QA-pair memory (`run_followup.sh sanity3`) | Storage of whitened + DPFP keys is nearly lossless to 64 passages; storing the question + answer gives +35 at N 1. |
| Cloze (`sanity.py cloze`) | With identical query = key tokens the softmax memory copies the passage (98.6% at N 1) but the delta-rule memory never beats no-memory. |
| Variant 1T, trained feature maps (`run_followup.sh trained`) | Fails (N\* 0). |
| Read with the passage's mean query (`run_followup.sh passage-query`) | Knowing which passage to read does not help: ≤ +3 at N 1. |

Reading: storage works; the frozen linear read cannot pick the answer out of
a passage. Training the reading side is the remaining lever.

### Variant 1 + LoRA on small banks

Rank-8 LoRA on q_proj / o_proj (all layers) + per-head gates, trained on
banks of 1 / 4 / 16 TriviaQA *train* passages (no overlap with eval
questions or answers); memory written by plain Qwen (LoRA off). Control
LoRA: same recipe with unrelated memory (it learns to switch memory off).

| run | closed-book (same LoRA) | memory N = 1 / 4 / 16 / 64 | N\* |
|---|---|---|---|
| LoRA, β = 1 | 20.4 | 46.1 / 28.7 / 21.0 / 17.7 | 16 |
| + learned β per layer × head (option 1) | 17.5 | 51.4 / 34.3 / 22.7 / 15.9 | 16 |
| + learned per-token β (option 2) | 20.2 | **54.1 / 41.4 / 26.5** / 15.9 | 16 |
| option 2 + 4,096-wide keys (DPFP ν 16) | 19.8 | 53.2 / 41.2 / 27.0 / **18.9** | 64 |
| control LoRA (option 2 recipe) | 20.9 | 21.1 / 20.4 / 20.8 / 19.8 | 0 |

Option 2 at N 16: memory − shuffled +9.4 [+7.0, +11.8], − counterfactual
+9.5 [+7.2, +11.8], − own closed-book +6.2 [+3.8, +8.8]. The bigger memory
retrieves at N 64 (+3.2 [+1.1, +5.5] vs shuffled) but equals closed-book
there. Memory helps on questions frozen Qwen gets wrong (N 1, β = 1: 38.9%
vs 10.0% shuffled), so it is not just recall of known facts. Counterfactual
follow rate stays low (≤ 4%): the reader rejects the swapped answers, which
are usually of the wrong type for the question.

### Passages in context instead of memory (`run_followup.sh context-check`)

| N | in context, frozen | in context, option-2 LoRA | best memory |
|---|---|---|---|
| 1 | 70.9 | 67.3 | 54.1 |
| 4 | 68.4 | 67.9 | 41.4 |
| 16 | 62.3 | 67.9 | 27.0 |
| 64 | 53.8 | 64.7 | 18.9 |

The best memory reaches ~80% of the context score at N 1, ~40% at N 16
and nothing above closed-book at N 64.

### Variant 2 on small banks

**Step A** (`eval_v2.py banks`, `run_followup.sh v2-banks`): every earlier V2/V2b
checkpoint, with or without the V1 LoRA, has N\* = 0 on small banks.

**Step B** (`run_followup.sh v2q`; `train_lora_banks.py --task cloze --writer-rank 8
--learn-beta token`): writer = Qwen's own k/v projections plus a rank-8
LoRA, applied only to what is written (Qwen's own pass is unchanged); reader
= q/o LoRA + gates + per-token β. Trained on WikiText fill-in-the-blank only
(no TriviaQA), as issue #6 requires for Variant 2.

| run | closed-book (same model) | memory N = 1 / 4 / 16 / 64 | shuffled | N\* |
|---|---|---|---|---|
| step B | 7.8 | **48.5 / 25.0 / 10.5** / 4.0 | 2.7 / 0.9 / 1.3 / 2.6 | 64 |
| step B + V1 LoRA stacked | 10.3 | 47.5 / 31.2 / 15.7 / 7.6 | 7.4 / 4.4 / 5.4 / 4.5 | 64 |
| control (unrelated memory) | 22.7 | 23.4 / 22.7 / 22.1 / 21.9 | 22.3 / 21.9 / 21.7 / 21.6 | 0 |

Pre-registered criteria: retrieves at every N; beats the control model at
N 1 (+25.1 [+21.4, +28.9]); beats its own closed-book at N 1 / 4 / 16.
Counterfactual follow 27.6% at N 1: it reads what was written. Caveat: the
WikiText-trained reader lowers closed-book recall (7.8 vs 17.1, one-word
cloze-style answers); against plain Qwen the memory is +31.4 / +7.9 at
N 1 / 4 and below it from N 16.

### Interference diagnostic and failure examples (2026-11-26/27)

Pre-registered in README (amendments 2026-11-26); full tables in NOTES.

**Variant 2 step B, wider keys** (`run_followup.sh v2q-d`, `ci/followup_ci.py v2q-d`):
memory at N = 1 / 4 / 16 / 64:
- D 1,024: 32.6 / 18.8 / 10.3 / 5.0;
- D 4,096: 42.8 / 25.2 / 12.7 / 5.2;
- D 128: 48.5 / 25.0 / 10.5 / 4.0.

Neither width beats D 128, so the sweep stopped.

**Part 1, passage length** (`ci/followup_ci.py length`, N = 1): the gap between
memory and context, longest minus shortest length quartile:
- D 128: −6.0 [−16.4, +4.1];
- D 4,096: −8.7 [−18.8, +1.3];
- uncompressed memory: +2.9 [−3.7, +9.3].

The direction fits interference, but it is not significant. Even 8–26-token
passages lose about 8 points to context.

**Part 2, lossless write, same trained reader** (`run_followup.sh exact-write`,
`ci/followup_ci.py exact-write`, `diag_interference.py self-read`). Self-read is the share of
stored tokens that read back as themselves.

| D, N | context | delta (self-read) | exact (self-read) | exact − delta | exact_beta − delta |
|---|---:|---:|---:|---|---|
| 4,096, 1 (primary) | 67.3 | 53.2 (57%) | 51.6 (99%) | −1.7 [−4.7, +1.4] | +2.9 [+0.8, +5.1] |
| 4,096, 4 | 67.9 | 41.2 (54%) | 39.0 (94%) | −2.2 [−5.0, +0.5] | +3.4 [+1.1, +5.8] |
| 4,096, 16 | 67.9 | 27.0 (52%) | 26.0 (92%) | −1.0 [−3.5, +1.6] | +2.1 [+0.1, +4.2] |
| 128, 1 | 67.3 | 54.1 (44%) | 58.3 (92%) | +4.2 [+1.4, +7.1] | +6.5 [+4.2, +8.9] |

By the registered reading, self-read becomes near-exact without an EM
gain, so the stored content is not the main limit; the read is. The
caveat: the readers were trained on delta states.

**Failure examples** (`ci/followup_ci.py failures`, D 128, N = 1). There are
245 questions where context is right and memory wrong. Of these:
- 88 answer with another string from the passage;
- 72 partially overlap the gold answer;
- 18 repeat the closed-book guess;
- 156 also fail with the lossless write.

`diag_interference.py one-question` traces two of them:
- **Richard II, a read failure.** The answer is stored, but the read picks
  the other name in the passage (Edward), with or without lossless storage.
- **Hanway → umbrella, both problems.** The delta write keeps the token in
  about half of the layer × head memories. Lossless storage raises P(answer)
  from 0.003 to 0.111, against 0.996 in context. The read also fails between
  answer pieces: after "U", P("mb") is 0.05 from the lossless memory and
  0.996 in context.

**Reader training:** held-out loss was lowest at step 500 (0.90 at N = 1)
and the final step-2,000 checkpoint (1.15) was used. Rank, modules and
learning rate were never tuned. Some headroom is likely left, not tested.

### Answerable passages and lenient scoring (2026-11-30)

D1 passages contain an answer string but do not always answer the question
(our selection rule, not TriviaQA's). Claude judged all 1,024 eval
passages blind to predictions (`data/passage_support.jsonl`): 573
answer the question alone, 272 partly, 179 not. On the 573
(`ci/followup_ci.py answerable`, banks unchanged, EM; lenient = contains an
accepted answer):

| N = 1 | all 1,024 | answerable 573 | lenient, answerable |
|---|---:|---:|---:|
| passage in context, frozen | 70.9 | 78.2 | 88.8 |
| V1 memory D 128 | 54.1 | 56.5 | 60.2 |
| V2 step B memory | 48.5 | 53.8 | 59.5 |
| uncompressed softmax memory | 67.7 | 75.9 | 86.2 |

Context gains more from answerable passages than memory, so the gap at
N = 1 is a little larger than first reported: V1 memory reaches ~72–75%
of context (EM), ~68% (lenient), not ~80%. All other conclusions are
unchanged.

A post-hoc manual review of the 64 answerable questions that context gets
wrong even leniently (`data/context_failure_review.jsonl`) finds 39 real
reading failures (mostly another entity of the right type from the same
passage), 18 right answers missed by scoring, and 7 passages the judge
should not have accepted. Counting the scoring misses as correct, frozen
Qwen with the passage in context reaches **~93%** on truly answerable
passages; V1 memory stays at ~57–60%.

### Variant R: a separate reader network trained on SQuAD (2026-11-30)

Pre-registered (README amendment 2026-11-30). Qwen frozen with no LoRA; a
14.8 M-parameter reader after every layer (two read hops, a gate that
depends on the match, zero-initialised output) plus per-token β, over the V1
memory. Trained only on SQuAD with a right-vs-wrong-memory margin.
Result: **it does not retrieve at any N**. Memory 25.7 / 24.1 / 23.3 / 21.6
at N 1 / 4 / 16 / 64, against shuffled memory 25.0 / 23.5 / 23.4 / 22.1. All
CIs include 0, and the reader never follows a swapped answer. It learned a
content-free answer prior (+8.6 over plain Qwen with any memory), the same
shortcut as the original Variant 2. Likely cause: its queries start from
scratch, while the working V1 reader uses Qwen's own pre-trained query
projections (NOTES 2026-11-30).

### Control: the option-2 recipe trained on SQuAD (2026-11-30)

Same LoRA + per-token β recipe as option 2, trained on SQuAD instead of
TriviaQA, with no TriviaQA data anywhere in training, calibration or
selection. Memory **59.0** / 39.8 / 25.0 / 11.2 at N 1 / 4 / 16 / 64, against
shuffled memory 8.6 / 8.2 / 11.8 / 9.6. It follows swapped answers 24.4% of
the time at N = 1, and closed-book stays at 17.4 (plain Qwen 17.1).

- At N = 1 it beats option 2 (trained on TriviaQA) by +4.9 [+1.6, +8.2].
- It matches option 2 at N 4–16.
- It is worse at N 64 (−4.7).

So non-TriviaQA data is not the obstacle, and Variant R failed because of
its design: queries learned from scratch instead of Qwen's own. This is
also the best Variant-2-compliant result so far. It beats step B (WikiText
cloze, writer + reader) at every N, without step B's loss of closed-book
recall.

### Reader v2: a separate reader starting from Qwen's own query (2026-11-30)

A separate network (`QueryReader`, ~14 M parameters, Qwen frozen, no LoRA)
inside each layer's attention: hop 1 = Qwen's own pre-RoPE query + a
learned low-rank correction, a second hop, a match-dependent gate per head
and an output correction; at initialisation it is exactly the V1 read with
gate 0.1. Trained on SQuAD only, as the control, with a direct retrieval
loss (λ 0.1: the question's query must match its own passage's keys) and
without it (λ 0). Exact match, banks-v2 eval, 1,024 questions:

| N | v2 (λ 0.1) | shuffled | v2 (λ 0) | SQuAD LoRA control | v2 (λ 0.1) − control |
|---|---|---|---|---|---|
| 1 | 56.9 | 6.8 | 56.3 | 59.0 | −2.1 [−4.9, +0.7] |
| 4 | 39.5 | 8.2 | 40.8 | 39.8 | −0.4 [−3.5, +2.6] |
| 16 | 23.8 | 11.6 | 24.2 | 25.0 | −1.2 [−3.7, +1.4] |
| 64 | 7.4 | 6.1 | 4.4 | 11.2 | −3.8 [−5.9, −1.8] |

It retrieves up to N 16 and leaves closed-book recall intact (17.1), but
it is no better than the rank-8 LoRA control: equal within the CI at N
1–16 and worse at N 64 (registered verdict: worse, because of N 64). The
retrieval loss helps only at N 64 (+3.0 [+1.4, +4.7]). Main lesson: the
query must start from Qwen's own query projection (Variant R, which
learned it from scratch, did not retrieve at all); beyond that, a larger
separate reader adds nothing, and the drop with N remains.

### Reader v2 with the bigger memory (2026-11-30)

The same reader v2 (λ 0.1) with 4,096-wide keys (DPFP ν 16, centred
queries), SQuAD-trained:

| N | v2, D 4,096 | v2, D 128 | difference | plain Qwen | option 2 + DPFP (TriviaQA-trained) |
|---|---|---|---|---|---|
| 1 | 57.8 | 56.9 | +0.9 [−1.9, +3.7] | 17.1 | 53.2 |
| 4 | 40.3 | 39.5 | +0.9 [−2.1, +3.9] | 17.1 | 41.2 |
| 16 | 26.4 | 23.8 | +2.5 [+0.0, +5.1] | 17.1 | 27.0 |
| 64 | 16.7 | 7.4 | +9.3 [+7.0, +11.4] | 17.1 | 18.9 |

The bigger memory helps only at N 64, and there it reaches plain Qwen
(−0.4 [−2.8, +2.1]), not above it. From N 1 to 16 the drop is the same
at both widths and with the exact (interference-free) write, so the
limit is the linear read: every read returns a mix of all stored
passages, and the more passages, the more the right one is diluted.

### Slotted memory with learned routing (2026-12-01)

The memory is split into 16 delta-rule slots of 128 × 128 (same total size
as the D 4,096 memory). A learned router with shared addresses writes each
passage into one slot and lets the question read the slots through a
softmax; reader v2 reads the selected slots. Trained on SQuAD only, with
an agreement loss (question and its passage in the same slot) and a
balance loss (against collapse into one slot).

| N | slotted | one D 4,096 memory | difference | plain Qwen | right slot picked |
|---|---|---|---|---|---|
| 1 | 53.0 | 57.8 | −4.8 [−8.0, −1.6] | 17.1 | 72% |
| 4 | 42.9 | 40.3 | +2.5 [−0.9, +6.1] | 17.1 | 72% |
| 16 | 32.6 | 26.4 | +6.2 [+3.3, +9.3] | 17.1 | 72% |
| 64 | 21.7 | 16.7 | +5.0 [+2.5, +7.5] | 17.1 | 72% |

At the same memory size, slots beat one big state from N 16 on and make
the memory useful at N 64 (+4.6 [+2.0, +7.2] over plain Qwen), the first
V2-compliant result to do so. The price is N 1, where a wrong slot pick
reads an almost empty memory. Routing (72% right) is now the main loss:
when the right slot is picked, EM is 59 / 52 / 38 / 24; when not, 37 /
21 / 19 / 15.

With the **empty-slot mask** (the question reads only slots that hold a
passage; evaluation only, same checkpoint): 57.5 / 45.6 / 32.3 / 21.6.
This removes the N 1 cost (+4.5 [+2.4, +6.4] over unmasked; equal to
the D 4,096 memory, −0.3 [−3.3, +2.8]) and helps at N 4 (+2.7); N 16 /
64 are unchanged. The masked slotted memory is now at least as good as
one D 4,096 state of the same size at every N, better at N 4 / 16 / 64
(+5.3 / +6.0 / +4.9, CI > 0), and above plain Qwen at every N.

**Keys built for the linear read** (DeltaNet-style; retrained, masked
slotted setup, README amendment 2026-12-01): adding the previous token's
key to each stored key (order) gives 55.9 / 44.7 / 31.6 / 21.3, equal to
the masked slotted memory at every N (N 1: −1.7 [−4.7, +1.4]). A learned
key network over a 4-token window gives 50.1 / 41.8 / 30.2 / 19.9, worse
at N 1 (−7.4 [−10.4, −4.3]): it fits SQuAD better but does not transfer
to TriviaQA. Neither order nor learned keys close the gap to context at
N 1; what remains untested is the sharpness of the read itself.

**Sharpness diagnostic** (N 1, frozen Qwen, uncompressed store of the own
passage, the memory's weight fixed to Qwen's own, only its split among
content tokens varied; README amendment 2026-12-01): Qwen's read 68.3;
without positions 60.0 (−8.3); also without key lengths 49.4 (−10.5
more); the linear memory's key space made sharp at best 46.6; a
linear-like kernel 21.1; a degree-2 polynomial 22.5 (no better). Sharpness
matters (+22.9 from p 1 to p 64), but a polynomial feature map of usable
size cannot provide it, and positions and key lengths cost ~19 points on
their own. Qwen also keeps a near-zero-value attention sink in the memory
(the passage's first token) that a read must preserve. So closing the gap
to context needs a small softmax store with Qwen's own positional keys
next to the delta state, not a better linear kernel.

### Limits of the follow-up

One seed per configuration; one model size (1.7B); training banks of at
most 16 passages (64 for the SQuAD-trained reader v2 and slotted runs); small banks only (not the 4,342-passage corpus memory of
the original question).

## Provenance

- Runs up to 2026-11-25 were made from base commit `39f76cc`, later runs from
  `49a7381`, each with the experiment code uncommitted (`working_tree_dirty: true` in every `meta.json`); the code in
  this PR is the code that produced them (reorganised into fewer files on
  2026-12-02, see below). Earlier code states are not
  preserved separately; code changes between runs are listed as amendments in
  `README.md`.
- `runs/` is gitignored, so `records/runs.jsonl` holds every run's
  `meta.json` (full arguments, seed, trainable parameters, optimizer steps,
  checkpoint step, data-manifest hash, prompt, summary metrics), every dataset
  `manifest.json` (source and output SHA-256s), training logs
  (`*.log.json`), `probe_v2.json` and the queue logs, one JSON line per file
  (`{"path", "content"}`; `pack_records.py`). Until 2026-11-26 these were
  ~730 separate files under `records/`; they are packed unchanged. Home
  directory paths in logs are replaced by `~`. Checkpoints (`interface.pt`, LoRA/gate weights), per-question
  predictions and the 16 GB hidden-state cache stay local under
  `runs/delta-rule/`.
- **Scripts merged on 2026-12-02** (no change in behaviour: each former
  script's code is unchanged inside one function or step, and every
  analysis subcommand was checked to print exactly what its former script
  printed). Docs use the new commands. Queue logs in `records/runs.jsonl`
  keep the former names. Former name → now:
  - `run_original.sh <step>`: former `run_v1_global.sh` (v1-global),
    `sweep_v1_frozen.sh` (sweep-frozen), `sweep_v1_frozen_refine.sh`
    (sweep-frozen-refine), `sweep_v1_write_params.sh` (sweep-write-params),
    `run_v2.sh` (v2), `run_v1_expand.sh` (v1-expand), `run_queue_1116.sh`
    (queue-1116), `run_4b.sh` (4b), `run_4b_sweeps.sh` (4b-sweeps),
    `run_capacity.sh` (capacity), `run_capacity_sens.sh` (capacity-sens),
    `run_expand_fixed.sh` (expand-fixed);
  - `run_followup.sh <step>`: former `run_<step>.sh` with `-` for `_`
    (e.g. former `run_lora_tbeta.sh` = step lora-tbeta, former
    `run_slots_mask.sh` = step slots-mask);
  - `analyze.py <sub>`: former `analyze.py` (summary), `analyze_global.py`
    (global-summary), `bootstrap_global.py` (global-bootstrap),
    `select_v1_expand.py` (select-expand), `select_capacity_gate.py`
    (select-gate), `score_sweep.py` (score-sweep), `check_first_token.py`
    (first-token);
  - `sanity.py <sub>`: former `sanity_kv/inject/cloze/selfread.py`;
    `probes.py <sub>`: former `probe_head_retrieval/state_fidelity/v2.py`;
    `eval_v2.py <sub>`: former `eval_v2.py` (global), `eval_v2_banks.py`
    (banks); `diag_interference.py <sub>`: former `select_exact_ridge.py`
    (select-ridge), `diag_exact_write.py` (self-read), `diag_one_question.py`
    (one-question);
  - `ci/followup_ci.py <sub>`: former `ci/<sub>_ci.py` with `-` for `_`
    (`pq-wiring`, `pq-what`, `failures` and `context-failures` were
    `pq_wiring.py`, `pq_what.py`, `failure_examples.py` and
    `context_failure_examples.py`).
- Test set and tuning: V1 gates/write parameters were tuned on calibration
  (train) questions, the expanded-key gate on `train_seen`; V2 on WikiText
  only. No dev question influenced any choice; the V2b pilots used WikiText
  validation only.

## Contamination: questions the model already knows

"Known" = answered correctly closed-book (dev_in 93/512, dev_out 82/512).
A memory that supplies facts should raise EM on *unknown* dev_in questions
only. EM % on known / unknown (seed-averaged):

| Condition | dev_in | dev_out |
|---|---|---|
| BM25@1 | 74.2 / **47.5** | 41.5 / 7.7 |
| V1 gates Hebbian | 92.8 / 3.9 | 80.9 / 5.3 |
| V1 LoRA Hebbian | 79.2 / 13.4 | 70.7 / 14.7 |
| V1 LoRA Hebbian, S = 0 | 78.5 / 13.2 | 75.6 / 15.3 |
| V1 LoRA trained with S = 0 | 78.9 / 13.0 | 72.8 / 15.2 |
| V2 d = 1024 | 71.0 / 6.7 | 64.6 / 7.9 |

Only RAG is dev_in-specific. Every memory condition moves dev_in and dev_out
alike, and the LoRA rows are indistinguishable from their empty-memory
controls.

## Exposure budget

| Variant | trainable params | memory floats | training data | steps × batch |
|---|---:|---:|---|---|
| V1 frozen | 0 | 3.7 M (28 × 8 × 128²) | — | — |
| V1 gates | 448 | 3.7 M | 3,318 TriviaQA-train questions × 2 | 416 × 16 |
| V1 LoRA | 1.84 M | 3.7 M | same | 416 × 16 |
| V1 expanded keys | 0 | 14.7 / 29.4 / 58.7 / 117 M | — | — |
| V2 d = 512 … 4096 | 4.2 / 8.4 / 16.8 / 33.6 M | 0.26 / 1.05 / 4.2 / 16.8 M | WikiText cloze, no TriviaQA | 2,000 × 32 |
| 4B V1 gates / LoRA | 1,152 / 3.84 M | 4.7 M (36 × 8 × 128²) | as 1.7B | 416 × 16 |
| 4B V1 expanded keys | 0 | 18.9 / 37.7 / 75.5 / 151 M | — | — |
| 4B V2 d = 512 … 4096 | 5.2 / 10.5 / 21.0 / 41.9 M | 0.26 / 1.05 / 4.2 / 16.8 M | WikiText cloze | 2,000 × 32 |
| 4B V2b d = 1024 | 10.5 M | 1.05 M | WikiText cloze | 1,000 × 32 |

Every condition writes the same 4,342 passages (183,667 tokens) once.

## What later stages may rely on

- Neither variant is a working factual memory at corpus scale here; do not
  build on them as such.
- Reusable pieces: exact chunk-parallel delta rule
  (`memwmlm.memory.delta_rule.write_chunked`), the global-memory protocol
  with dev_in/dev_out/counterfactual groups and its baselines, the
  right-vs-wrong-memory probe (`probes.py v2`) as a cheap positive control
  for any trained memory interface, and the layer-hidden cache.
- Unproven: whether a trained interface can learn retrieval with a
  different objective (e.g. contrastive right-vs-wrong loss, retrieval
  pre-training), more steps, or reads at several layers; training V2b on
  large N for 4B; whether the 4B N = 1 small-bank signal can be made useful
  without the read's harm; whether a read with better query–key matching
  (trained or not) plus enough key space works at corpus scale.
- Follow-up (small banks): a trained reader (LoRA + per-token β) makes the
  delta-rule memory useful up to ~16 passages for Variant 1, and a
  general-text-trained writer/reader initialised from Qwen's heads retrieves
  for Variant 2. Open: scaling past 64 passages, the V2 reader's damage to
  closed-book recall, other seeds and model sizes.
- Follow-up (2026-11-30 → 12-01, SQuAD-trained only): a separate reader
  must start from Qwen's own query; slots with learned routing plus the
  empty-slot mask are the best memory without TriviaQA training (57.5 /
  45.6 / 32.3 / 21.6, above plain Qwen at every N). The read is the limit:
  it needs to be sharp, positional and keep Qwen's attention sink, which a
  linear state cannot do. Reusable: `memwmlm.models.delta_reader`
  (`QueryReader`, `SlotRouter`), `--knn-kernel` sharpness diagnostic.
  Untested: a two-level memory (routing + small per-passage softmax store).

## Reproduction

```bash
P=experiments/issue-6-delta-rule-memory
.venv/bin/python $P/prepare_banks.py --output runs/delta-rule/banks-v2
.venv/bin/python $P/prepare_banks.py --output runs/delta-rule/banks-first-v1 --selection first
.venv/bin/python $P/prepare_global.py
$P/run_original.sh v1-global 0 frozen; for s in 0 1 2; do $P/run_original.sh v1-global $s; done
.venv/bin/python $P/prepare_wikitext_cloze.py --output runs/delta-rule/wikitext-cloze-v1
.venv/bin/python $P/cache_hidden.py
$P/run_original.sh v2 0 "512 1024 2048"; $P/run_original.sh queue-1116   # d=4096 + expanded keys
$P/run_original.sh 4b   # Qwen3-4B; then, since V2b passed its rule:
.venv/bin/python $P/eval_v2.py global --checkpoint runs/delta-rule/qwen3-4b/v2b/d1024-fewshot/interface.pt
$P/run_original.sh 4b-sweeps   # 4B V2 d 512/2048/4096 + expanded keys
$P/run_original.sh capacity    # 2026-11-18 fixes + small-bank capacity test
.venv/bin/python $P/analyze.py select-expand 4b
$P/run_original.sh expand-fixed   # 2026-11-18 global D 4,096 rerun with both fixes, then:
.venv/bin/python $P/analyze.py select-expand 1.7b runs/delta-rule/expand-fixed/1.7b
.venv/bin/python $P/analyze.py select-expand 4b runs/delta-rule/expand-fixed/4b
BOOTSTRAP_REF=runs/delta-rule/qwen3-4b/global/frozen-delta .venv/bin/python $P/analyze.py global-bootstrap <4B run dirs>
.venv/bin/python $P/probes.py v2 --checkpoint runs/delta-rule/v2/d2048-s0/interface.pt
.venv/bin/python $P/analyze.py global-summary; .venv/bin/python $P/analyze.py global-bootstrap <run dirs>
.venv/bin/python $P/analyze.py select-expand
```

Follow-up (2026-11-19 → 25), in order:

```bash
.venv/bin/python $P/sanity.py kv; .venv/bin/python $P/sanity.py inject
$P/run_followup.sh knn-upper; $P/run_followup.sh whiten; $P/run_followup.sh sanity3
.venv/bin/python $P/train_feature_map.py; $P/run_followup.sh trained   # V1T + cloze check
$P/run_followup.sh passage-query; $P/run_followup.sh passage-query-fixed
$P/run_followup.sh lora-banks; $P/run_followup.sh lora-beta; $P/run_followup.sh lora-tbeta; $P/run_followup.sh lora-dtbeta
$P/run_followup.sh context-check; $P/run_followup.sh v2-banks; $P/run_followup.sh v2q
.venv/bin/python $P/ci/<script>.py   # tables in NOTES.md (see ci/README.md)
.venv/bin/python $P/pack_records.py  # refresh records/runs.jsonl
```

Diagnostics and readers (2026-11-26 → 12-01), in order (one script, one step each):

```bash
$P/run_followup.sh v2q-d          # V2 step B, wider keys
$P/run_followup.sh exact-write    # interference diagnostic, incl. diag_interference.py select-ridge / self-read
.venv/bin/python $P/diag_interference.py one-question sfq_23035 odql_88
.venv/bin/python $P/prepare_squad.py   # SQuAD train/val (no TriviaQA)
.venv/bin/python $P/train_reader.py --output runs/delta-rule/reader/reader-squad.pt   # Variant R (see NOTES)
$P/run_followup.sh reader         # Variant R eval
$P/run_followup.sh lora-squad     # SQuAD-trained LoRA control
$P/run_followup.sh reader2; $P/run_followup.sh reader2-b
$P/run_followup.sh slots; $P/run_followup.sh slots-mask
$P/run_followup.sh keys           # key shift / learned key writer
$P/run_followup.sh sharpness      # sharpness diagnostic (no training)
.venv/bin/python $P/ci/followup_ci.py <table>   # tables in NOTES.md (see ci/README.md)
```

Every run directory has a `meta.json` with all arguments, data manifest
hashes, repository commit and `working_tree_dirty`. Runs were made on an
uncommitted working tree on branch `delta-rule`: base `39f76cc` up to
2026-11-25, `49a7381` from 2026-11-26.
