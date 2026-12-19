# Candidate data audit — 2026-12-19

## Follow-up: EverMemBench-Dynamic is a better pilot candidate

Source: https://huggingface.co/datasets/EverMind-AI/EverMemBench-Dynamic
Construction: https://arxiv.org/html/2602.01313v2

This is synthetic workplace group dialogue, not real employee correspondence.
The release covers five topics and supplies questions, answers and references
to dated messages. Inspected files `01/dialogue.json` and `01/qa_01.json` from
the source's mutable `main`: 254 daily records, 10,222 messages, 488 questions.
54 question IDs start with `MA_U`; these are not all manually validated updates.
Only topic 01 was inspected, so treat it as development data in future work.

Verified example `MA_U_Top01_002`, all evidence in Group 1:

- May 2, messages 1–5: team adopts asynchronous report generation.
- May 5, messages 1–3: several people repeat/confirm the decision.
- June 23, messages 5, 7, 9: a special synchronous processing rule is introduced
  for compliance audit reports, overriding the general rule for that report type.
- July 2, messages 5–6 and 10: the special rule is documented and confirmed.
- The supplied multiple-choice question asks which implementation a new engineer
  should use. Correct option D preserves the general asynchronous rule while
  applying synchronous processing to compliance audit reports.

Thus actual repetition and a scoped knowledge update are present in inspected
dialogue and exercised by an existing question. This is more relevant than an
ask-to-forget task. It does not yet establish their frequency across the corpus,
annotation reliability, or any compression/accuracy advantage over RAG.

Downloaded artifacts: `runs/semantic-memory-search/evermem-audit/`. No model run.
The small number of topic histories limits training diversity. A Hugging Face
split named `train` is not evidence of an official independent training/test
protocol; split by complete histories/topics, never random question rows sharing
the same history. Keep LongMemEval held out. Do not feed supplied character
profiles, reference snippets or answers into the memory writer.

Other candidates checked at documentation level only:

- RHELM: https://microsoft.github.io/RHELM/ — synthetic evolving conversations,
  emails and attachments, 1,305 QA pairs for ten personas; promising additional
  evaluation, not yet inspected locally.
- StreamingQA: https://github.com/google-deepmind/streamingqa — 99,402 training
  questions over dated news, with validation/evaluation splits. Better scale for
  training, but requires reconstructing the separate WMT article corpus and
  auditing which questions actually depend on replacement of prior facts.

The existing local synthetic generators remain mechanism checks; their limited
templates and repetition schedules are not sufficient evidence of universal
memory. Finding a better pilot corpus does not change that limitation.

Scope: data inspection for #33, not a model-quality experiment. The goal is
question-blind organization of repeated observations and changed knowledge for
previously unseen questions. No validation/test examples were inspected here.

## PersonaMem-v2: not selected as the primary corpus

Inspected the complete text training CSV and one 32K training history (persona
229). Downloaded from the official repository:

- https://huggingface.co/datasets/bowen-upenn/PersonaMem-v2/resolve/main/benchmark/text/train.csv
- https://huggingface.co/datasets/bowen-upenn/PersonaMem-v2/resolve/main/data/chat_history_32k/chat_history_250913_163134_persona229.json
- Dataset description: https://huggingface.co/datasets/bowen-upenn/PersonaMem-v2

The authors describe LLM-generated conversations and removal of repetition from
source preferences. That does not establish how often facts recur in dialogue.

Measured on the downloaded training CSV:

| Property | Count |
| --- | ---: |
| Question rows | 18,549 |
| Personas / distinct 32K history links | 800 / 800 |
| Questions per persona | 6–39 |
| Rows with `updated=True` | 3,617 |
| Updated rows whose preference starts with `Do not remember` | 3,617 |
| Other updated rows | 0 |

This corrects the preliminary recommendation: `updated` cannot be treated as a
label for replacing an old world fact with a new one. In this training release it
marks forgetting requests. It does NOT prove that no incidental factual changes
exist anywhere in the conversations; those have not been comprehensively audited.

The inspected history has 242 messages, including a system message containing a
ready-made persona, and 23 explicit user requests to forget information. One
example asks the assistant to forget the user's interest in maritime news; the
associated question asks about shipping-industry developments. The target becomes
a generic answer, not an answer based on a newly changed interest.

Multiple questions share a history, which is useful. But this is predominantly
personalized response selection, not broad relational QA. Semantic recurrence,
cross-entity reasoning coverage and compression potential remain unmeasured.

If used as an auxiliary forgetting test, exclude the supplied persona system
message and gold fields (`expanded_persona`, `preference`, `prev_pref`, evidence
snippets, answers) from memory input. Preserve raw user/assistant order. This
input policy is a deliberate variant of the source benchmark. Even removing the
system profile does not remove persona information already reflected in generated
assistant messages. Count it as observed dialogue, not independent user evidence.

## Reproducibility

Local ignored artifacts: `runs/semantic-memory-search/personamem-audit/` contains
the CSV, sample history and `audit.json`. Run:

```bash
python experiments/semantic-memory-search/audit_personamem.py \
  runs/semantic-memory-search/personamem-audit/personamem-v2-train.csv \
  --history runs/semantic-memory-search/personamem-audit/personamem-v2-history229.json
```

CSV SHA256: `62abb042f529818a22be4ced84b683364f000af68608008c20186527740276d6`.
History SHA256: `6e7ce6a26358bab6952372a1c2052b130e9c7462d0a6efd975038cbc9ea96a32`.
These identify downloaded bytes; URLs use mutable `main`.

No training, memory construction or RAG comparison was run. LongMemEval remains
reserved for evaluation. LoCoMo and alternative training corpora still need a
separate audit. A primary training corpus for repeated facts plus genuine state
updates has NOT yet been established. Do not silently substitute forgetting
accuracy for fact-update accuracy or assume that long histories imply useful
compression.
