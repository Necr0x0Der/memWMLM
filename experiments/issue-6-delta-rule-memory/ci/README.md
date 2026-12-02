# Analysis of the post-PR checks (2026-11-19 → 2026-12-01)

One script, `followup_ci.py`, with one subcommand per table in `NOTES.md`.
Each reads per-question predictions under `runs/delta-rule/` (local,
gitignored) and prints EM, paired bootstrap 95% CIs (10,000 resamples, seed
20261111, `analyze.bootstrap_diff`) and N\*. Run from the repository root:

    .venv/bin/python experiments/issue-6-delta-rule-memory/ci/followup_ci.py <subcommand> [args]

The subcommands were 29 single-file scripts until 2026-12-02 (merged, output
unchanged; the old names are listed in `RESULTS.md` "Provenance").

| subcommand | NOTES section |
|---|---|
| `knn` | Upper bound for V1: uncompressed key–value memory |
| `whiten` | Whitening V1 keys: QA test |
| `sanity3` | Sanity check 4 (QA-pair memory) |
| `cloze` | Sanity check 5 (cloze) |
| `pq`, `pq-fixed` | Sanity check 6 (+ fixed-gate row) |
| `pq-wiring`, `pq-what` | Check 6: code verification and why it fails (load Qwen) |
| `lora` | V1-LoRA on small banks |
| `lora-beta` | V1-LoRA + learned β (option 1) |
| `lora-tbeta` | V1-LoRA + per-token β (option 2) |
| `lora-dtbeta` | per-token β + bigger memory |
| `context` | passages in the context instead of memory |
| `v2banks` | Variant 2 on small banks (step A) |
| `v2q` | Variant 2 step B |
| `v2q-d` | Variant 2 step B, bigger keys |
| `length` | Interference diagnostic, part 1 (passage length) |
| `exact-write` | Interference diagnostic, part 2 (exact vs delta write) |
| `failures` | Failure examples at N = 1: context right, delta memory wrong |
| `context-failures` | Failure examples at N = 1 with the passage in context (frozen Qwen) |
| `answerable` | Re-analysis on passages judged to answer their question; lenient metric |
| `reader` | Variant R: SQuAD-trained reader network vs V1 LoRA reader and V2 step B |
| `lora-squad` | Control: option-2 LoRA recipe trained on SQuAD vs on TriviaQA |
| `reader2` | Reader v2 (QueryReader from Qwen's query, SQuAD-trained) vs the SQuAD LoRA control; retrieval-loss ablation |
| `reader2-b` | Reader v2 with the bigger memory (DPFP ν 16, D 4,096) vs reader v2 D 128 and option 2 + DPFP |
| `slots` | Slotted memory (16 learned-routing slots) vs reader v2 D 4,096 / D 128; slot accuracy |
| `slots-mask` | Slotted memory with the empty-slot mask at read vs unmasked, reader v2 D 4,096, plain Qwen |
| `keys` | Key shift (KS) and learned key writer (KW) vs the masked slotted memory, plain Qwen; KW − KS |
| `sharpness` | Sharpness diagnostic at N 1: kernel ladder over an uncompressed store (fixed memory weight, sink kept) |
| (data) `../data/context_failure_review.jsonl` | Manual review of the 64 answerable in-context failures (post hoc) |
