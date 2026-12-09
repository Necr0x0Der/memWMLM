"""CPU protocol checks for query-token activation capture and patching."""
from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).parent))
from evaluate_query_token_swaps import (build_example, candidate_ids, capture,
                                        ensure_run_manifest, evaluate_direction,
                                        make_pairs, score)
from generate_letter_rooms import generate
from summarize_query_token_swaps import summarize


class CharChatTokenizer:
    is_fast = True

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        value = {"input_ids": [ord(char) for char in text]}
        if return_offsets_mapping:
            value["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
            return value
        return SimpleNamespace(**value)

    def apply_chat_template(self, messages, tokenize, add_generation_prompt,
                            enable_thinking):
        assert not tokenize and add_generation_prompt and not enable_thinking
        return f"<user>\n{messages[0]['content']}\n</user>\n<assistant>\n"


class Cumulative(torch.nn.Module):
    def forward(self, hidden):
        return hidden.cumsum(dim=1)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.marker = torch.nn.Parameter(torch.zeros(()), requires_grad=False)
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([Cumulative(), Cumulative(), Cumulative()])

    def forward(self, input_ids, use_cache=False):
        hidden = torch.zeros_like(input_ids, dtype=torch.float).unsqueeze(-1)
        hidden[input_ids == ord("X")] = 1
        hidden[input_ids == ord("Y")] = -1
        for layer in self.model.layers:
            hidden = layer(hidden)
        logits = torch.zeros((*input_ids.shape, 128), dtype=torch.float)
        logits[..., ord("A")] = hidden[..., 0]
        logits[..., ord("B")] = -hidden[..., 0]
        logits[..., ord("C")] = 0
        return SimpleNamespace(logits=logits)


class QueryTokenSwapTests(unittest.TestCase):
    def test_baseline_manifest_can_resume_without_mixing_patch_runs(self):
        expected = {"script_sha256": "new", "room_labels": ["Room A", "Room B", "Room C"],
                    "answer_token_ids": [32, 33, 34], "pairs": 200}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "manifest.json"
            path.write_text(json.dumps({**expected, "script_sha256": "old"}))
            (path.parent / "baseline.json").write_text("{}")
            ensure_run_manifest(path, expected)
            self.assertEqual(json.loads(path.read_text()), expected)
            ensure_run_manifest(path, expected)
            (path.parent / "states").mkdir()
            (path.parent / "states" / "0000.pt").write_bytes(b"patch")
            path.write_text(json.dumps({**expected, "script_sha256": "old"}))
            with self.assertRaisesRegex(ValueError, "script_sha256"):
                ensure_run_manifest(path, expected)

    def test_all_question_tokens_are_selected_with_same_question_ids(self):
        tokenizer = CharChatTokenizer()
        a = build_example(tokenizer, "X is in Room A.", "key")
        b = build_example(tokenizer, "Y is in Room B.", "key")
        selected = "".join(chr(a.ids[i]) for i in a.positions)
        self.assertEqual(selected, "Which room is the key in now?")
        self.assertEqual(a.question_ids, b.question_ids)
        self.assertEqual(a.ids[a.answer_position], ord("\n"))
        self.assertLess(a.positions[-1], a.answer_position)
        self.assertNotIn("A:", "".join(map(chr, a.ids)))
        self.assertNotIn("B:", "".join(map(chr, a.ids)))

    def test_generated_rooms_are_lettered_and_paired(self):
        records = generate(40, 0)
        self.assertEqual(len(records), 80)
        last_room_correct = 0
        for pair in make_pairs(records):
            a, b = pair["a"], pair["b"]
            self.assertEqual(a["steps"][-1]["sentence"], b["steps"][-1]["sentence"])
            transfer = next(step for step in reversed(a["steps"])
                            if step["event_slot"]["type"] == "give")
            transferred_ref = transfer["event_slot"]["fields"]["object"]["value_ref"]
            transferred_name = next(entity["surface"] for entity in a["entities"]
                                    if entity["ref"] == transferred_ref)
            self.assertEqual(pair["object"], transferred_name)
            self.assertTrue(all(entity["surface"] in {"Room A", "Room B", "Room C"}
                                for entity in a["entities"] if entity["kind"] == "room"))
            last_mentions = [re.findall(r"Room [ABC]", record["text"])[-1]
                             for record in (a, b)]
            self.assertEqual(last_mentions[0], last_mentions[1])
            last_room_correct += last_mentions[0] == pair["a_room"]
            last_room_correct += last_mentions[1] == pair["b_room"]
        self.assertLess(last_room_correct, 60)

    def test_donor_patch_changes_answer_and_self_patch_is_null(self):
        tokenizer = CharChatTokenizer()
        model = TinyModel().eval()
        a = build_example(tokenizer, "X is in Room A.", "key")
        b = build_example(tokenizer, "Y is in Room B.", "key")
        a_states = capture(model, a, "cpu")
        b_states = capture(model, b, "cpu")
        self.assertEqual(a_states.shape, (3, len(a.positions) + 1, 1))
        choices = candidate_ids(tokenizer)
        clean = score(model, a.ids, choices, "cpu")[0]
        position = a.positions[-1]
        self_patch = score(model, a.ids, choices, "cpu", 0, [position],
                           a_states[0, -2:-1])[0]
        donor_patch = score(model, a.ids, choices, "cpu", 0, [position],
                            b_states[0, -2:-1])[0]
        self.assertTrue(torch.allclose(clean, self_patch, atol=1e-5))
        self.assertFalse(torch.allclose(clean, donor_patch, atol=1e-5))
        result = evaluate_direction(model, a, a_states, b_states, "A", "B", choices,
                                    "cpu", batch_size=5)
        self.assertEqual(len(result["rows"]), 3 * (len(a.positions) + 1) * 2)
        self.assertLess(max(abs(row["effect"]) for row in result["rows"]
                            if row["source"] == "self"), 1e-5)
        self.assertTrue(any(abs(row["effect"]) > 1e-5 for row in result["rows"]
                            if row["source"] == "donor"))

    def test_summary_uses_family_as_unit_and_preserves_self_control(self):
        rows = [
            {"layer": 0, "position_type": "question",
             "question_position_from_end": 0, "source": "donor",
             "target_minus_donor": -1.0, "effect": -2.0, "donor_top": True},
            {"layer": 0, "position_type": "question",
             "question_position_from_end": 0, "source": "self",
             "target_minus_donor": 1.5, "effect": 0.5, "donor_top": False},
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "pairs").mkdir()
            (root / "manifest.json").write_text(json.dumps({"pairs": 1}))
            (root / "pairs" / "0000-family.json").write_text(json.dumps({
                "family_id": "family", "directions": {
                    "a_to_b": {"clean_correct": True, "rows": rows},
                    "b_to_a": {"clean_correct": True, "rows": rows},
                },
            }))
            result = summarize(root, bootstrap_draws=100)
            both_clean = summarize(root, bootstrap_draws=100, subset="both_clean")
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["families"], 1)
        self.assertEqual(result[0]["mean_donor_shift_vs_self"], 2.5)
        self.assertEqual(result[0]["mean_abs_self_shift"], 0.5)
        self.assertEqual(result[0]["new_donor_answer_flips"], 2)
        self.assertEqual(both_clean[0]["mean_donor_shift_vs_self"], 2.5)

    def test_both_clean_excludes_pairs_with_one_wrong_baseline(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "pairs").mkdir()
            (root / "manifest.json").write_text(json.dumps({"pairs": 1}))
            (root / "pairs" / "0000-family.json").write_text(json.dumps({
                "family_id": "family", "directions": {
                    "a_to_b": {"clean_correct": True, "rows": []},
                    "b_to_a": {"clean_correct": False, "rows": []},
                },
            }))
            with self.assertRaisesRegex(ValueError, "No results in the both_clean subset"):
                summarize(root, subset="both_clean")


if __name__ == "__main__":
    unittest.main()
