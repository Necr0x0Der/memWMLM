"""Convert original bAbI files into chronological memory episodes (stdlib only)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import tempfile
from pathlib import Path


def load_episodes(path: Path) -> list[dict]:
    episodes = []
    episode = None
    record_ids = []
    previous_id = 0
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            number, payload = line.split(" ", 1)
            event_id = int(number)
            if event_id == 1:
                episode = {"episode_id": f"{path.stem}:{len(episodes)}", "events": []}
                episodes.append(episode)
                record_ids = []
                previous_id = 0
            if episode is None or event_id <= previous_id:
                raise ValueError("episode must start at 1 and have increasing event IDs")
            previous_id = event_id
            if "\t" in payload:
                question, answer, support = payload.split("\t")
                support_ids = [int(value) for value in support.split()]
                if not question.strip() or not answer.strip() or not support_ids:
                    raise ValueError("question, answer and supporting facts must be present")
                support_indices = [record_ids.index(value) for value in support_ids]
                event = {
                    "type": "question", "event_id": event_id,
                    "question": question.strip(), "answer": answer.strip(),
                    "visible_record_count": len(record_ids),
                    "supporting_fact_ids": support_ids,
                    "supporting_record_indices": support_indices,
                }
            else:
                if not payload.strip():
                    raise ValueError("empty sentence")
                event = {
                    "type": "write", "event_id": event_id,
                    "record_index": len(record_ids), "text": payload.strip(),
                }
                record_ids.append(event_id)
            episode["events"].append(event)
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: {error}") from error
    if not episodes or any(
        not any(event["type"] == "question" for event in item["events"])
        for item in episodes
    ):
        raise ValueError(f"{path}: each episode must contain a question")
    return episodes


def split_training(episodes: list[dict], fraction: float, seed: int) -> tuple[list, list]:
    if len(episodes) < 2 or not 0 < fraction < 1:
        raise ValueError("need at least two training episodes and 0 < val_fraction < 1")
    indices = list(range(len(episodes)))
    random.Random(seed).shuffle(indices)
    count = max(1, min(len(episodes) - 1, round(len(episodes) * fraction)))
    validation = set(indices[:count])
    return (
        [episode for i, episode in enumerate(episodes) if i not in validation],
        [episode for i, episode in enumerate(episodes) if i in validation],
    )


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(data_dir: Path, output_dir: Path, tasks: list[int], fraction: float, seed: int) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")
    splits = {name: [] for name in ("train", "validation", "test")}
    sources = []
    for task in sorted(set(tasks)):
        parsed = {}
        for split in ("train", "test"):
            paths = sorted(data_dir.glob(f"qa{task}_*_{split}.txt"))
            if len(paths) != 1:
                raise ValueError(f"Expected one qa{task} {split} file in {data_dir}, found {len(paths)}")
            path = paths[0]
            parsed[split] = load_episodes(path)
            for episode in parsed[split]:
                episode["task"] = task
            sources.append({"path": str(path.resolve()), "sha256": sha256(path)})
        train, validation = split_training(parsed["train"], fraction, seed + task)
        splits["train"].extend(train)
        splits["validation"].extend(validation)
        splits["test"].extend(parsed["test"])

    manifest = {
        "format_version": 1, "tasks": sorted(set(tasks)), "seed": seed,
        "validation_fraction": fraction, "split_unit": "whole_episode",
        "sources": sources, "outputs": {},
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as temporary:
        staging = Path(temporary) / "prepared"
        staging.mkdir()
        for split, episodes in splits.items():
            path = staging / f"{split}.jsonl"
            with path.open("w", encoding="utf-8") as stream:
                for episode in episodes:
                    stream.write(json.dumps(episode, ensure_ascii=False) + "\n")
            manifest["outputs"][split] = {
                "sha256": sha256(path), "episodes": len(episodes),
                "questions": sum(event["type"] == "question" for episode in episodes for event in episode["events"]),
                "sentences": sum(event["type"] == "write" for episode in episodes for event in episode["events"]),
            }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(output_dir)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Original en-10k directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks", type=int, nargs="+", default=[1, 2, 3, 11, 14])
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = prepare(args.data_dir, args.output_dir, args.tasks, args.val_fraction, args.seed)
    print(json.dumps(result["outputs"], indent=2))


if __name__ == "__main__":
    main()
