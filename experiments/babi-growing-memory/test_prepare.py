"""Protocol checks for future-fact leakage and splitting shared histories."""

import json
import tempfile
import unittest
from pathlib import Path

from prepare import load_episodes, prepare, sha256, split_training


STORY = (
    "1 Mary went to the kitchen.\n"
    "2 Where is Mary?\tkitchen\t1\n"
    "3 Mary went to the garden.\n"
    "4 Where is Mary?\tgarden\t3\n"
)


class PreparationTests(unittest.TestCase):
    def test_interleaved_questions_preserve_prefix_and_support_indices(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "qa1_train.txt"
            path.write_text(STORY * 2)
            episodes = load_episodes(path)
        self.assertEqual(len(episodes), 2)
        events = episodes[0]["events"]
        self.assertEqual([event["type"] for event in events], ["write", "question", "write", "question"])
        self.assertEqual(events[1]["visible_record_count"], 1)
        self.assertEqual(events[3]["visible_record_count"], 2)
        self.assertEqual(events[3]["supporting_fact_ids"], [3])
        self.assertEqual(events[3]["supporting_record_indices"], [1])

    def test_future_or_question_support_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "qa1_train.txt"
            for bad in (STORY.replace("kitchen\t1", "kitchen\t3"), STORY.replace("garden\t3", "garden\t2")):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    load_episodes(path)

    def test_split_is_deterministic_and_keeps_episodes_whole(self):
        episodes = [{"episode_id": str(i), "events": [1, 2, 3]} for i in range(10)]
        train, validation = split_training(episodes, 0.2, 42)
        self.assertEqual((train, validation), split_training(episodes, 0.2, 42))
        self.assertEqual((len(train), len(validation)), (8, 2))
        self.assertFalse({x["episode_id"] for x in train} & {x["episode_id"] for x in validation})

    def test_preparation_manifest_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "qa1_single-supporting-fact_train.txt").write_text(STORY * 3)
            (root / "qa1_single-supporting-fact_test.txt").write_text(STORY)
            output = root / "prepared"
            manifest = prepare(root, output, [1], 0.1, 42)
            self.assertEqual(manifest["outputs"]["train"]["questions"], 4)
            self.assertEqual(manifest["outputs"]["validation"]["questions"], 2)
            self.assertEqual(manifest["outputs"]["test"]["sha256"], sha256(output / "test.jsonl"))
            self.assertEqual(json.loads((output / "manifest.json").read_text()), manifest)
            with self.assertRaises(FileExistsError):
                prepare(root, output, [1], 0.1, 42)


if __name__ == "__main__":
    unittest.main()
