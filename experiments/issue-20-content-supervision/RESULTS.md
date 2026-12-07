# Issue 20: interim results on content supervision and state swaps

**Status:** exploratory results, 2026-12-08. This file records the runs currently
available under `runs/issue-20/`. The experiment and GPU commands are in
[RUNBOOK.md](RUNBOOK.md). Results for a single trained seed do not establish a
general architectural claim.

## Question and setup

Direction C asks whether an LLM's hidden state is a useful representation of
the *content* of a story, rather than only a feature vector for next-token
prediction. These runs test three narrower questions:

1. Can Qwen3-4B answer where an object is when the full story remains in context?
2. Does replacing the hidden vector at the last story token with one from a
   counterfactual story change Qwen's answer toward the donor story?
3. Can the decoder trained with Aux recover the final world state from the
   hidden vector after block 31, especially on unseen names and event
   compositions?

The model is `Qwen/Qwen3-4B` at revision
`1cfa9a7208912126459214e8b04321603b3df60c`. The data use the
`content-supervision-v2` generator and counterfactual story pairs. Each pair
has the same final sentence but a different final room for the transferred
object. The `test_names` split has unseen surface names with trained event
compositions; `test_compositions` has trained names with the unseen
`parallel_meet_transfer` composition; `test_combined` changes both. See the
dataset manifest and generator for exact provenance.
`validation` has development names and the held-out
`actor_detour_transfer` composition.

LoRA-only and Aux used the same seed-0 schedule: 10,000 steps, batch size 1,
learning rate `1e-4` for rank-8, alpha-16 LoRA on the attention q/v projections
of all 36 blocks. The backbone and LM head were frozen. Both variants learned
next-token prediction on plain training stories. Aux additionally trained a
decoder on sentence-end state and event labels from zero-based block 31. The
decoder is **not** used to produce Qwen's answers in the question test.

The current question evaluation uses Qwen's chat template with thinking
disabled. It asks which of two alphabetically ordered rooms contains the
object and compares the log probabilities of the single-token answers `A` and
`B`. **Clean accuracy means the correct letter has higher probability; it is
not generated-answer accuracy.** The earlier raw-room prompt had tokenization
and unequal answer-length problems. Its historical runs are not relabeled as
`chat_choice` results. The prompt change occurred after `test_combined` had
already been inspected, so new results on that split are exploratory.

## Full-context answers

| Model | Split | Correct A/B preference | Evaluated story directions |
|---|---|---:|---:|
| Frozen base | `validation` | 97.7% | 1,000 |
| Frozen base | `test_combined` | 98.05% | 2,000 |
| LoRA-only, seed 0 | `test_combined` | 36.0% | 2,000 |
| Aux, seed 0 | `test_combined` | 32.8% | 2,000 |

The base model can answer this two-choice question while reading the whole
story. This does not imply it has a single reusable story-end world-state
vector. It may use other story positions when it sees the question.

Both adapted models perform much worse under this prompt. LoRA-only favors
letter `B` in 1,485 of 2,000 cases, and Aux in 1,538 of 2,000; the correct
letters are balanced 1,000/1,000. The label bias explains part of the drop,
but not all of it: LoRA-only is wrong on both counterfactual members in 341 of
1,000 families, and Aux in 376. The LoRA-only checkpoint is therefore not a
reliable question-answering readout under this evaluation. It remains unclear
how much of the regression comes from narrow next-token fine-tuning, the new
chat/A-B format, or their interaction. The original Qwen weights were not
changed; the regression is observed with the adapter active.

A user-run open-answer example also produced a stale location: after Felix
entered the observatory and received the glove, LoRA-only answered that the
glove was with Felix in the gallery. This is a qualitative observation, not a
separately scored aggregate. An earlier notebook run generated repeated `!`
with FP16 and automatic CPU offloading after attaching the custom LoRA; that
run does not reproduce the BF16, fully loaded GPU evaluator and is not counted
as checkpoint evidence.

## Causal state swaps

The intervention replaces only the **last story token's** hidden vector after
one block. The question and other story-token vectors remain available. A
positive effect means that the donor-room log-probability margin increased.
The zero-based block 31 is the preselected primary layer because Aux's decoder
was trained there. Blocks 8, 17, and 26 are secondary.

| Model and split | Block 17 mean margin change | Block 17 new donor-answer flips | Block 31 mean margin change | Block 31 new donor-answer flips |
|---|---:|---:|---:|---:|
| Base, `validation` | +1.5305 | 19 / 977 initially correct | +0.0065 | 0 |
| Base, `test_combined` | +0.7978 | 20 / 1,961 initially correct | +0.0045 | 0 |
| LoRA-only seed 0, `test_combined` | +0.0845 | 48 / 720 initially correct | -0.0004 | 0 |
| Aux seed 0, `test_combined` | -0.0816 | 3 / 656 initially correct | -0.0027 | 0 |

Thus the base model has a directional probability shift at block 17, but its
answer rarely changes. At the primary block 31, the swap does not produce a
meaningful answer change. The adapted-model swap effects are difficult to
interpret because their clean answer preference is poor. The paired seed-0
Aux-minus-LoRA effect at block 31 was -0.00225, with family-bootstrap 95% CI
[-0.00919, +0.00462]. This interval accounts for sampled families, not
training-seed variation.

The other tested blocks, 8 and 26, had mean margin changes near zero in all
four evaluations; their exact values are in the summary artifacts.

On base `validation`, simultaneously replacing blocks 17 and 26 did not help:
the mean margin change was +1.5366 versus +1.5305 for block 17 alone, with
18 versus 19 new donor-answer flips. There were no new donor-answer flips
under the two-block self-state control. The joint choice was made after
inspecting validation and is exploratory.

These interventions do **not** show that state is absent from other layers,
other story positions, or a representation that needs a trained reader. They
show that the tested single-token, single-block intervention at block 31 did
not causally redirect the model's answer under this protocol.

## Aux decoder: final-state reconstruction

The saved Aux decoder receives the hidden vector after block 31 at the final
sentence of a **plain story**, with no question or answer options. It must
predict entity identities and fields without being given gold slot assignments
at evaluation time. `Object rooms` counts both the transferred object and the
other object. `Exact state` requires every final entity field to be correct.

| Split | Object rooms | Person rooms | Exact final state |
|---|---:|---:|---:|
| `validation` | 1,812/2,000 (90.6%) | 1,973/2,000 (98.65%) | 798/1,000 (79.8%) |
| `test_names` | 1,944/2,000 (97.2%) | 1,980/2,000 (99.0%) | 917/1,000 (91.7%) |
| `test_compositions` | 962/2,000 (48.1%) | **0/2,000 (0%)** | **0/1,000 (0%)** |

The aggregate object-room result on `test_compositions` hides the decisive
split between objects:

| Split | Transferred object's room | Other object's room |
|---|---:|---:|
| `validation` | 911/1,000 | 901/1,000 |
| `test_names` | 980/1,000 | 964/1,000 |
| `test_compositions` | **1/1,000** | 961/1,000 |

In `test_compositions`, both people move to a meeting room before the transfer.
The decoder often reports an earlier room instead: for the transferred object,
its prediction equals the object's initial room in 815 of 1,000 stories. In
contrast, on `validation` it identifies the transferred object's room in both
members of 418 of 500 counterfactual pairs, despite their identical last
sentence. The decoder therefore uses earlier context on some compositions,
and generalizes well to new names, but its learned state reconstruction does
not transfer to the held-out parallel-meeting composition.

This failure does not locate the defect by itself. The correct state might be
missing from the Aux hidden vector on the novel composition, or the trained
decoder might fail to extract it. The decoder has **not** yet been run on
`test_combined`, so these results do not reveal its prediction for the
specific Felix/glove story above.

## Interpretation and limits

- The base model's strong full-context A/B result establishes task competence
  under that prompt. It does not establish compact semantic memory.
- Aux's block-31 state is decodable on `validation` and `test_names`, including
  counterfactual pairs. The severe `test_compositions` failure rules out a
  claim of broadly transferable world-state reconstruction from this decoder.
- Decodability and causal use are different: the Aux decoder can read some
  states, while the tested block-31 swap does not redirect Qwen's answer.
- LoRA-only and Aux both lose clean A/B performance on `test_combined`. The
  current data do not isolate an implementation bug from task adaptation or
  prompt mismatch, and only seed 0 has evaluation artifacts for this prompt.
- The experiment leaves the source story in the application context. It has
  not tested answering from stored state after removing the story, nor transfer
  into the existing writer/reader memory system.
- No general-text NLL result artifact is present under `runs/issue-20/`, so
  the planned general-language quality gate is unassessed here.

## Artifact index

The following paths are relative to the repository root. `runs/issue-20/` and
`datasets/issue-20-v2/` are local artifacts, not bundled into the repository.

| Evidence | Path |
|---|---|
| Base clean/swap, validation | `runs/issue-20/base-validation-chat_choice.jsonl` and `.summary.json` |
| Base two-block swap, validation | `runs/issue-20/base-validation-chat_choice-joint-17-26.jsonl` and `.summary.json` |
| Base clean/swap, combined test | `runs/issue-20/base-test_combined-chat_choice.jsonl` and `.summary.json` |
| LoRA-only seed-0 clean/swap | `runs/issue-20/lora_only-seed-0-test_combined-chat_choice.jsonl` and `.summary.json` |
| Aux seed-0 clean/swap | `runs/issue-20/aux-seed-0-test_combined-chat_choice.jsonl` and `.summary.json` |
| Paired swap comparison | `runs/issue-20/state-swap-comparison-seed-0-chat_choice.json` |
| Aux decoder summaries and per-story rows | `runs/issue-20/aux-seed-0-{validation,test_names,test_compositions}-decoder-state.json` and corresponding `.jsonl` |
| Training configs and logs | `runs/issue-20/{lora_only,aux}-seed-0/config.json`, `train.jsonl`, and `checkpoint.pt` |
| Dataset provenance | `datasets/issue-20-v2/manifest.json` |
