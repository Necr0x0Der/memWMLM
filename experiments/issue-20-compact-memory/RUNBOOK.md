# Candidate histories for compact source memory

This is the story and full-context screening stage. It does **not** train or
evaluate compact memory yet. The future capacity comparison is 1, 4, and 16
memory cells, not 1, 4, and 16 transformer layers.

The generator reuses the event simulator and counterfactual families from
issue #20. Each pair changes the transferred object's room while keeping the
people, objects, question, and final sentence matched. After transfer, the
giver moves through several rooms and ends in a third room. The giver no
longer holds the queried object. Consequently, the last named room is wrong
for the transferred object in **both** stories. Each story also has four
annotated room questions: transferred object, other object, recipient, giver.
Only the transferred-object question is screened in the command below.

Generate candidates locally; these files are ignored by Git:

```bash
.venv/bin/python experiments/issue-20-compact-memory/generate_candidates.py \
  --output-dir datasets/issue-20-compact-memory-candidates \
  --pairs 1000 --seed 271828
```

The generator refuses to overwrite a nonempty directory. The manifest records
the seed, row count, and hashes of the data and both generators. It marks the
stories as **not screened with Qwen**. The final candidate count is not a
claim about model accuracy.

Use the frozen Qwen3-4B at the pinned revision with the full story in context.
There are no answer options. The script generates room names under two
phrasings of the same transferred-object question. A pair is selected only if
both histories are answered correctly under both phrasings and the geometric
mean probability of generated answer tokens is at least 0.5 in all four
responses. This probability is a screening heuristic, not a calibrated
confidence estimate. The script saves raw answers, per-pair results, selected
family IDs, and a summary; it resumes completed pairs.

```bash
.venv/bin/python experiments/issue-20-compact-memory/screen_full_context.py \
  --dataset-dir datasets/issue-20-compact-memory-candidates \
  --output-dir runs/issue-20-compact-memory/full-context-screen
```

For a smoke run, use `--max-pairs 10` with a **separate** output directory.
Do not silently reselect pairs or change the probability threshold after
inspecting results. The other three questions require their own full-context
baseline before being used as memory evaluation targets. Selection on the
same questions used to evaluate a memory method can bias conclusions; keep a
fresh held-out seed for final claims.

The existing [`SourceWriter`](../../src/memwmlm/memory/embedding_memory.py)
currently writes one cell per source position, then projects each cell into a
key and a value. The proposed 1/4/16-cell study would change the writer's
compression, while retaining separate keys and values per resulting cell.
These candidate stories establish a source-dependent task for that later
comparison; they do not imply that current hidden states already admit such
compression.
