# Paired numeric memory check

Local follow-up protocol for [#26](https://github.com/Necr0x0Der/memWMLM/issues/26).
The existing SQuAD test results have already been inspected. This is an exploratory
diagnostic. Use validation for decisions and leave test for the final comparison.

The claim is that changing a fact in written memory changes the answer accordingly.
Qwen stays frozen. Train the content writer and readers from scratch with one
source paragraph, no retrieval loss, graph, updates or LoRA. Every optimizer step
averages answer CE for the original paragraph and a changed version with the
identical question. The changed answer is the training target for that version.
Each source is independently encoded in blocks of at most 128 tokens.

This first diagnostic selects single-reference integer answers of 1–4 digits,
occurring once as a standalone number in the paragraph and absent from the question.
It substitutes another number of the same digit length, deterministically by question
ID. Decimal, percentage, signed and slash-adjacent matches are excluded.
This is a numerical extraction diagnostic. Some substitutions can make real-world
claims or chronology implausible. Inspect the exported pairs before interpreting
results. It does not test arbitrary named entities or general semantic memory.
Questions remain separate training examples, including questions about one paragraph.

## Preparation

Run from the repository root using the existing virtual environment and prepared
article-disjoint SQuAD splits.

```bash
.venv/bin/python -m unittest discover -s experiments/squad-content-check -p 'test_*.py' -v

.venv/bin/python experiments/squad-content-check/check.py audit \
  --data-dir runs/squad-address-memory/data-seed42 \
  --output runs/squad-content-check/audit
```

The audit exports all accepted original/changed pairs and split counts without
loading Qwen or running GPU inference.

## Train

Start with eight vectors per block. Training has 10,000 optimizer steps, two
answer examples per step, and validation CE on a fixed seeded sample of up to
64 pairs every 250 steps. Best checkpoint selection uses mean paired validation CE.
The training sample is drawn with replacement. This exposure differs from the
earlier 10,000-step pilot, which presented one question per step.

```bash
.venv/bin/python experiments/squad-content-check/check.py train \
  --data-dir runs/squad-address-memory/data-seed42 \
  --output runs/squad-content-check/v8-seed42 \
  --variant 8 --steps 10000 --device cuda
```

For matched-step comparisons repeat with `--variant 32` and output
`runs/squad-content-check/v32-seed42`, then `--variant tokens` and output
`runs/squad-content-check/tokens-seed42`. Each uses the same seed and sampled pairs.
The token variant uses LayerNorm → linear projection → LayerNorm, one vector per
source token. It reduces hidden width to 1024 but does not pool token positions.
The pooled variants use the original learned-query attention writer. Parameter
counts and compute differ, so this is not a pure capacity ablation.

Checkpoints save the trainable weights for evaluation. This initial diagnostic
does not implement optimizer resume. Existing output directories are rejected.
Do not start all variants simultaneously on one GPU.

## Evaluate

Begin with a small validation sample.

```bash
.venv/bin/python experiments/squad-content-check/check.py evaluate \
  --checkpoint runs/squad-content-check/v8-seed42/best.pt \
  --data-dir runs/squad-address-memory/data-seed42 \
  --split validation --limit 64 \
  --output runs/squad-content-check/v8-validation64 --device cuda
```

The checkpoint determines the variant. Repeat for the other checkpoints using
different output directories. Increase `--limit` to evaluate more pairs. A limit
larger than the eligible split evaluates the entire split.

Every pair gets eight generations, four for each source version. Conditions are
correct memory, the opposite version's memory, no memory, and source text in context.
The opposite-version control preserves almost all source content but deliberately
changes the requested answer. Number digit length is preserved, tokenizer length
need not be. No unrelated-paragraph shuffle is included in this narrow diagnostic.

Primary metrics are EM on modified answers and the fraction of pairs for which
both original and modified answers are correct. Also report EM/F1 for all controls.
Evidence of content use requires correct memory to outperform opposite-version
memory and null memory, alongside success on both versions. High original-only
accuracy is insufficient. Report the text baseline to establish task feasibility.

Artifacts include run metadata, validation IDs, loss history, best/last checkpoints,
per-example predictions with both source texts, and an evaluation report.
Do not interpret improvement on this narrow numerical subset as general memory.
No GPU result exists yet. The initial planned seed is 42.
