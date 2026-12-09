# Issue #20 follow-up: reading room information without answer options

This experiment tests where a frozen Qwen3-4B uses information from a story
while answering a room question. The story stays in context. The experiment
does not yet test source-free memory.

## Original validation without answer options

Before interpreting the 69% on the new letter-room stories against the earlier
97.7%, run this diagnostic on **the original issue #20 validation file**. It
uses the same 500 counterfactual families, same frozen Qwen3-4B revision, and
the existing `chat_room` question format, which lists no answer options and
asks for exactly one room name. The model generates its answer greedily; this
is a different measurement from scoring the next-token likelihood of A/B/C.

```bash
.venv/bin/python experiments/issue-20-query-reading/evaluate_original_validation_open.py \
  --dataset-dir datasets/issue-20-v2 \
  --output-dir runs/issue-20/original-validation-open-room
```

The script checks the original dataset and generator hashes, writes each raw
answer under `pairs/`, resumes completed pairs, and creates `summary.json`.
`strict_correct` requires the entire generated answer to be just a room name
(with an optional article or final punctuation). `first_mention_correct`
allows extra text and counts the first room mentioned. Inspect both numbers
and raw answers; do not compare this generated-answer accuracy directly with
the earlier two-option likelihood score as if only the options changed.

## Dataset

The local generator reuses the event simulator and counterfactual family
construction from issue #20. It creates 200 pairs, with three rooms named
`Room A`, `Room B`, and `Room C`. Their assignment to the simulator's three
rooms varies between families. After the object is transferred, the giver
walks through 2–4 rooms; the giver no longer holds the queried object. This
postlude is shared by the two stories in a pair, so the final sentence is the
same while the transferred object's final room still differs. The evaluator
selects that transferred object from the `give` event, not from the last
unrelated movement.
All room names in the rendered story use the natural form `in Room A` rather
than `in the Room A`.

```bash
.venv/bin/python experiments/issue-20-query-reading/generate_letter_rooms.py \
  --output-dir datasets/issue-20-query-reading --pairs 200 --seed 0
```

The generator refuses to overwrite an existing dataset. It writes
`data.jsonl` and `manifest.json`; the manifest records hashes of the data and
both the source simulator and this generator. These generated files are local
and ignored by Git. Regenerate them after checking out the experiment branch,
before the model run. The seed `0` and pair count `200` in the command above
reproduce the same dataset; the evaluator checks the manifest hashes.
Keep the dataset fixed for the model run. The same 200 families are used in
both swap directions; 400 story
directions are **not** 400 independent examples.

For this fixed dataset, the last room named in the story is correct in 145/400
directions; choosing the second through fifth most recently named room gives
114/400, 158/400, 183/400, and 147/400. These checks reduce simple recency
shortcuts but do not guarantee that the model uses a general world state.

## Prompt and score

Frozen Qwen3-4B uses its chat template with thinking disabled. The model sees
the story and a question **without listed rooms or answer options**:

```text
Story:
{story}

Question: Which room is the {object} in now?
Answer with the room letter only.
```

`A`, `B`, and `C` are three distinct single tokens in the pinned Qwen
tokenizer. Score their next-token log probabilities at the final prompt
position. The clean answer is correct only when the true room letter is the
highest-scoring of the three. For a counterfactual pair, the causal margin is
the target room's log probability minus the donor room's log probability.
The third room remains a possible answer: a donor-answer flip requires the
donor letter to be top-scoring, not just to beat the target letter.

This constrained one-token score should be interpreted as room-letter choice,
not free-form generation accuracy. Inspect clean accuracy before drawing
conclusions from activation swaps.

## Hidden states and swaps

Capture the output of every transformer block at every token overlapping
`Which room is the {object} in now?`, plus the final prompt token immediately
before the first answer token. The latter sees the whole question and output
instruction but no answer options. For each block and position, patch just
one donor-history hidden vector into the target-history run. Repeat in both
directions and with a self-state patch at the same location.

The main donor shift is the target-minus-donor margin under the self patch
minus the margin under the donor patch. A positive shift means movement toward
the donor room. The summary averages two directions within a family before
bootstrapping families. Report clean three-way accuracy, donor-answer flips,
and the self-patch control. A single-vector patch can have little effect if
the target story is read again downstream; a strong effect shows where a state
can causally control the answer, not the unique layer where it was computed.

For interpretation, also restrict to families where the clean model answers
**both** counterfactual stories correctly. This ensures both the target and
the donor have a correct baseline answer. In the 200-pair run, 276/400 clean
directions are correct (69%), but only 93/200 families have both directions
correct. Use these 93 families as the primary conditional swap analysis and
retain the all-family summary for comparison. This subset is selected by
observed clean performance, so it describes model behavior on solvable cases,
not performance over the full dataset.

## GPU run

After stopping any run made with the earlier dataset schema, discard its
partial output directory before starting this protocol:

```bash
rm -r runs/issue-20-query-reading/open-200
```

After updating the branch, remove any local dataset generated with the earlier
schema, then run the generation command above. Verify that
`datasets/issue-20-query-reading/manifest.json` reports
`issue-20-query-reading-v2` before running the model.

Run the clean-answer check first. It writes `baseline.json` and does not run
activation swaps. If the frozen model cannot answer these stories reliably,
interpretation of its internal answer mechanism is weak.

```bash
.venv/bin/python experiments/issue-20-query-reading/evaluate_query_token_swaps.py \
  --dataset-dir datasets/issue-20-query-reading \
  --pairs 200 --output-dir runs/issue-20-query-reading/open-200 \
  --patch-batch-size 8 --baseline-only
```

If the clean accuracy is adequate, run the full intervention:

```bash
.venv/bin/python experiments/issue-20-query-reading/evaluate_query_token_swaps.py \
  --dataset-dir datasets/issue-20-query-reading \
  --pairs 200 --output-dir runs/issue-20-query-reading/open-200 \
  --patch-batch-size 8

.venv/bin/python experiments/issue-20-query-reading/summarize_query_token_swaps.py \
  --output-dir runs/issue-20-query-reading/open-200

.venv/bin/python experiments/issue-20-query-reading/summarize_query_token_swaps.py \
  --output-dir runs/issue-20-query-reading/open-200 --subset both_clean
```

The evaluator writes `manifest.json`, captured states under `states/`, and
per-family scores under `pairs/`. Completed pairs are skipped on rerun after
manifest verification. A baseline-only directory can be reused by the full
run; no files need to be deleted between the two commands. Run the summary
only after all 200 pair files exist. `summary.csv` groups positions by distance from the
end of the question; inspect the saved token strings before naming a column.
`summary-both-clean.csv` has the same columns for the 93 families with both
clean answers correct. Bootstrap intervals are pointwise across many
layer-position cells; do not identify a unique first computation layer from
their uncorrected bounds alone.
The run covers 36 blocks, every question token, the final prompt position,
donor and self conditions, and both directions, so it requires substantial
GPU time. Reduce `--patch-batch-size` if memory is tight.

CPU protocol checks:

```bash
.venv/bin/python -m unittest discover \
  -s experiments/issue-20-query-reading -p 'test_*.py' -v
```
