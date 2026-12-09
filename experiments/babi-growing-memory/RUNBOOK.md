# Run the bAbI growing-memory experiment

## Available steps

Data download, episode preparation and protocol checks are runnable. Training
and model evaluation are pending implementation. The experiment protocol and
planned controls are recorded in [README.md](README.md).

Run the commands below from the repository root on branch
`experiment/babi-growing-memory`. Data preparation uses the Python standard
library. Python 3.12+ supports the archive extraction filter used by the existing
downloader. Network access is needed for the initial download.

```bash
git branch --show-current
python3 --version
```

## 1. Check episode preparation

```bash
python3 -m unittest discover \
  -s experiments/babi-growing-memory -p 'test_*.py' -v
python3 experiments/babi-growing-memory/prepare.py --help
```

Expected result is four passing tests. They check question boundaries, mapping
of supporting facts to memory records, splitting whole episodes, output hashes
and protection against overwriting prepared datasets.

## 2. Obtain original bAbI data

```bash
python3 scripts/download_babi.py --output-dir artifacts/babi
```

Use the English 10k directory
`artifacts/babi/tasks_1-20_v1-2/en-10k`. If the archive is already extracted
elsewhere, supply its `en-10k` path in the preparation command. The downloader
reuses an existing extracted dataset directory. Preparation checks for the
requested task files.

## 3. Prepare the first QA1 experiment

```bash
python3 experiments/babi-growing-memory/prepare.py \
  --data-dir artifacts/babi/tasks_1-20_v1-2/en-10k \
  --output-dir runs/babi-growing-memory/data-qa1-seed42 \
  --tasks 1 \
  --val-fraction 0.1 \
  --seed 42
```

The output directory contains `train.jsonl`, `validation.jsonl`, `test.jsonl`
and `manifest.json`. Training episodes are split into train and validation.
All questions from one episode remain together. Official test episodes retain
their split. The printed counts are episodes, questions and sentences for each
output. Counts of questions can differ from a 90/10 ratio because splitting
operates on whole episodes.

The command requires a new output directory. To reuse an existing preparation,
verify it with the next step. For changed settings, choose another directory.

## 4. Verify prepared artifacts and inspect one training episode

```bash
python3 - <<'PY'
import hashlib
import json
from pathlib import Path

root = Path("runs/babi-growing-memory/data-qa1-seed42")
manifest = json.loads((root / "manifest.json").read_text())
for split, expected in manifest["outputs"].items():
    path = root / f"{split}.jsonl"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected["sha256"], split
    counts = {"episodes": 0, "questions": 0, "sentences": 0}
    with path.open() as stream:
        for line in stream:
            episode = json.loads(line)
            counts["episodes"] += 1
            visible = 0
            for event in episode["events"]:
                if event["type"] == "write":
                    assert event["record_index"] == visible
                    visible += 1
                    counts["sentences"] += 1
                else:
                    assert event["type"] == "question"
                    assert event["visible_record_count"] == visible
                    assert all(0 <= i < visible for i in event["supporting_record_indices"])
                    counts["questions"] += 1
    assert all(count == expected[name] for name, count in counts.items()), split
    print(split, counts, "verified")
with (root / "train.jsonl").open() as stream:
    print(json.dumps(json.loads(next(stream)), indent=2))
PY
```

Each episode is a chronological list of `write` and `question` events.
`visible_record_count` specifies how much of the story exists at each question.
The model runner must process this order. Feeding the entire episode to the
writer before answering its first question would expose future events.

The answer and support fields provide supervision and evaluation targets.
Only write-event text enters the source encoder. The question enters a fresh
application pass after writing, with memory as the source-information channel.

## 5. Prepare additional tasks

```bash
python3 experiments/babi-growing-memory/prepare.py \
  --data-dir artifacts/babi/tasks_1-20_v1-2/en-10k \
  --output-dir runs/babi-growing-memory/data-five-tasks-seed42 \
  --tasks 1 2 3 11 14 \
  --val-fraction 0.1 \
  --seed 42
```

To inspect this preparation, change `root` in step 4 to the new output path.
Each episode carries a `task` field for per-task training and reporting.
Keep the dataset manifest with every model run.

## Training and evaluation implementation queue

| Stage | Required entry point and verification |
| --- | --- |
| Sentence storage | Writer that pools contextual sentence states and produces runtime records. Verify gradients through stored values and isolation of the source KV cache. |
| Oracle reading | Train writer and reader on answer CE, supplying supporting records from the visible prefix. Select checkpoints using validation CE. |
| Content fidelity | Generate paired source changes with recomputed answers. Evaluate follow rate and preservation of unaffected answers. |
| Learned retrieval | Train question queries and keys with multiple positive supporting records. Evaluate top-8 recall and free-generation answer EM. |
| Updates | Produce explicit write-action supervision, then train address selection, action and gated content update with retained versions. |
| Growth | Keep target questions fixed while increasing distractor records to 10, 100, 1000 and 10000. Report retrieval and answer metrics with memory size and latency. |

Each training entry point still needs a runnable command. Before its first model
run, record model revision, source-context budget, record dimensions, optimizer,
step budget, prompts and seed in a run config. Planned model seeds are 42, 43 and
44. Save checkpoints and metrics under `runs/babi-growing-memory/` along with
the code commit and dataset manifest. Existing bAbI training scripts implement
the earlier memory architecture; this experiment needs its own training runner.

## Verification status

The four protocol tests and preparation CLI help were verified on small
fixtures. Download and conversion of the official archive remain to be run.
There are no model checkpoints or measured model results for this experiment.
