from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).parent))
from generate_candidates import generate
from screen_full_context import answer


class CandidateTests(unittest.TestCase):
    def test_paired_stories_hide_transferred_room_from_final_mention(self):
        records, _ = generate(30, 3)
        self.assertEqual(len(records), 60)
        for a, b in zip(records[::2], records[1::2]):
            self.assertEqual(a["family_id"], b["family_id"])
            self.assertEqual(a["steps"][-1]["sentence"], b["steps"][-1]["sentence"])
            self.assertEqual(a["last_named_room"], b["last_named_room"])
            self.assertNotEqual(a["questions"][0]["answer"], b["questions"][0]["answer"])
            for record in (a, b):
                self.assertEqual([q["role"] for q in record["questions"]], [
                    "transferred_object", "other_object", "recipient", "giver",
                ])
                self.assertNotEqual(record["questions"][0]["answer"],
                                    record["last_named_room"])
                self.assertEqual(record["questions"][-1]["answer"],
                                 record["last_named_room"])

    def test_screen_reads_chat_template_input_ids(self):
        class FakeTokenizer:
            eos_token_id = 0
            all_special_ids = [0]

            def apply_chat_template(self, *_args, **_kwargs):
                return {"input_ids": torch.tensor([[1, 2, 3]])}

            def decode(self, _tokens, **_kwargs):
                return "workshop"

        class FakeModel:
            def generate(self, input_ids, **_kwargs):
                scores = torch.zeros((1, 10))
                scores[0, 9] = 5
                return SimpleNamespace(
                    sequences=torch.cat((input_ids, torch.tensor([[9]])), dim=1),
                    scores=(scores,),
                )

        result = answer(FakeModel(), FakeTokenizer(), "A story.",
                        "Where is the badge?", ["attic", "workshop"], "cpu")
        self.assertEqual(result["strict_room"], "workshop")
        self.assertGreater(result["mean_generated_token_probability"], 0.5)

    def test_seed_reproduces_data_across_python_hash_orders(self):
        hashes = []
        for hash_seed in ("1", "2"):
            with tempfile.TemporaryDirectory() as temporary:
                subprocess.run([
                    sys.executable, str(Path(__file__).parent / "generate_candidates.py"),
                    "--output-dir", temporary, "--pairs", "5", "--seed", "271828",
                ], check=True, capture_output=True, env={**os.environ, "PYTHONHASHSEED": hash_seed})
                manifest = json.loads((Path(temporary) / "manifest.json").read_text())
                hashes.append(manifest["data_sha256"])
        self.assertEqual(hashes[0], hashes[1])


if __name__ == "__main__":
    unittest.main()
