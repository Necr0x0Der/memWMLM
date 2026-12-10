"""CPU checks for pairing, token boundaries, causal patching and comparisons."""
import importlib.util
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import data
from content_decoder import ContentDecoder, entity_slot_loss, event_fields_loss
from check_nll import compare as compare_nll
from compare_state_swaps import compare, paired_bootstrap
from evaluate_state_swap import (answer_ids, capture_states, default_layers, make_pairs,
                                 encoded_with_boundary, prompt_for, score_margin,
                                 story_prefix_and_question)
import evaluate_joint_state_swap as joint_swap
from evaluate_decoder_state import decode_slots, score_final_state
from state_layers import primary_layer
from train import select_aux_hidden

spec = importlib.util.spec_from_file_location("generator_protocol", HERE / "generate_dataset.py")
generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)


class CharTokenizer:
    is_fast = True

    def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False,
                 truncation=False):
        result = {"input_ids": [ord(char) for char in text]}
        if return_offsets_mapping:
            result["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return SimpleNamespace(**result) if not return_offsets_mapping else result


class BoundaryMergingTokenizer(CharTokenizer):
    """A tokenizer that merges the story's final period with the next newline."""

    def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False,
                 truncation=False):
        ids = []
        offsets = []
        index = 0
        while index < len(text):
            if text.startswith(".\n", index):
                ids.append(127)
                offsets.append((index, index + 2))
                index += 2
            else:
                ids.append(ord(text[index]))
                offsets.append((index, index + 1))
                index += 1
        result = {"input_ids": ids}
        if return_offsets_mapping:
            result["offset_mapping"] = offsets
        return SimpleNamespace(**result) if not return_offsets_mapping else result


class ChatTokenizer(CharTokenizer):
    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and not enable_thinking
        return f"<user>\n{messages[0]['content']}\n</user>\n<assistant>\n"


class Cumulative(torch.nn.Module):
    def forward(self, x):
        return x.cumsum(dim=1)


class TinyCausalModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = SimpleNamespace(layers=torch.nn.ModuleList([Cumulative(), Cumulative(), Cumulative()]))

    def forward(self, input_ids, use_cache=False):
        values = torch.zeros_like(input_ids, dtype=torch.float).unsqueeze(-1)
        values[input_ids == ord("A")] = 1
        values[input_ids == ord("B")] = -1
        for layer in self.model.layers:
            values = layer(values)
        logits = torch.zeros(input_ids.shape[0], input_ids.shape[1], 128)
        logits[:, :, ord("A")] = values.squeeze(-1)
        logits[:, :, ord("B")] = -values.squeeze(-1)
        return SimpleNamespace(logits=logits)


class ProtocolTests(unittest.TestCase):
    def test_generated_pair_and_decoder_training_contract(self):
        records = generator.family_records(0, "validation", 0, 9, 15, 1, 1)
        pairs = make_pairs(records)
        self.assertEqual(len(pairs), 1)
        self.assertNotEqual(pairs[0]["a_room"], pairs[0]["b_room"])
        self.assertEqual(pairs[0]["a"]["steps"][-1]["sentence"],
                         pairs[0]["b"]["steps"][-1]["sentence"])
        examples = []
        for record in records:
            count = len(record["steps"])
            examples.append({"id": record["id"], "family_id": record["family_id"],
                             "text": record["text"], "steps": record["steps"],
                             "entities": record["entities"], "input_ids": list(range(1, count + 1)),
                             "attention_mask": [1] * count,
                             "sentence_end_indices": list(range(count))})
        batch = data.collate_story_batch(examples, pad_token_id=0)
        decoder = ContentDecoder(hidden_size=8, decoder_size=16)
        predictions = decoder(torch.randn(len(records), batch["sentence_mask"].shape[1], 8))
        state = entity_slot_loss(predictions, batch)
        event = event_fields_loss(predictions, batch)
        (state["total"] + event["explicit"] + event["context"]).backward()
        self.assertIsNotNone(decoder.input_proj.weight.grad)

    def test_hook_changes_question_score_and_self_patch_is_null(self):
        model = TinyCausalModel()
        tokenizer = CharTokenizer()
        layers = [0]
        a = capture_states(model, [ord("A"), ord(".")], 1, layers, "cpu")
        b = capture_states(model, [ord("B"), ord(".")], 1, layers, "cpu")
        story = "B."
        clean = score_margin(model, tokenizer, story, "key", "A", "B", len(story),
                             None, None, "cpu")
        own = score_margin(model, tokenizer, story, "key", "A", "B", len(story),
                           0, b[0], "cpu")
        swapped = score_margin(model, tokenizer, story, "key", "A", "B", len(story),
                               0, a[0], "cpu")
        self.assertAlmostEqual(clean, own, places=5)
        self.assertGreater(swapped, clean)
        self.assertEqual(default_layers(36), [8, 17, 26, 31])
        self.assertEqual(primary_layer(36), 31)
        hidden_states = tuple(torch.full((1, 2, 1), float(i)) for i in range(37))
        self.assertEqual(float(select_aux_hidden(hidden_states, 31)[0, 0, 0]), 32.0)
        with self.assertRaises(ValueError):
            select_aux_hidden(hidden_states, 35)
        ids, positions, position = answer_ids(tokenizer, story, "key", "A")
        self.assertEqual(ids[positions[0]], ord("A"))
        self.assertEqual(position, 1)

    def test_story_question_boundary_merge_does_not_break_patch(self):
        model = TinyCausalModel()
        tokenizer = BoundaryMergingTokenizer()
        story = "B."
        prompt = prompt_for(story, "key")
        with self.assertRaisesRegex(ValueError, "No token ends"):
            encoded_with_boundary(tokenizer, prompt + "A", len(story))
        donor = capture_states(model, [ord("A"), ord(".")], 1, [0], "cpu")
        own = capture_states(model, [ord("B"), ord(".")], 1, [0], "cpu")
        clean = score_margin(model, tokenizer, story, "key", "A", "B", len(story),
                             None, None, "cpu")
        self_patch = score_margin(model, tokenizer, story, "key", "A", "B", len(story),
                                  0, own[0], "cpu")
        swap = score_margin(model, tokenizer, story, "key", "A", "B", len(story),
                            0, donor[0], "cpu")
        self.assertAlmostEqual(clean, self_patch, places=5)
        self.assertGreater(swap, clean)

    def test_chat_room_uses_same_story_prefix_for_capture_and_scoring(self):
        model = TinyCausalModel()
        tokenizer = ChatTokenizer()
        a_prefix, a_pos, _ = story_prefix_and_question(tokenizer, "A.", "key", "chat_room")
        b_prefix, b_pos, _ = story_prefix_and_question(tokenizer, "B.", "key", "chat_room")
        self.assertEqual(a_prefix[:-2], b_prefix[:-2])
        ids, answer_positions, scored_pos = answer_ids(tokenizer, "B.", "key", "A", "chat_room")
        self.assertEqual(ids[:len(b_prefix)], b_prefix)
        self.assertEqual(scored_pos, b_pos)
        self.assertEqual(ids[answer_positions[0]], ord("A"))
        a = capture_states(model, a_prefix, a_pos, [0], "cpu")
        b = capture_states(model, b_prefix, b_pos, [0], "cpu")
        clean = score_margin(model, tokenizer, "B.", "key", "A", "B", 2,
                             None, None, "cpu", "chat_room")
        own = score_margin(model, tokenizer, "B.", "key", "A", "B", 2,
                           0, b[0], "cpu", "chat_room")
        swapped = score_margin(model, tokenizer, "B.", "key", "A", "B", 2,
                               0, a[0], "cpu", "chat_room")
        self.assertAlmostEqual(clean, own, places=5)
        self.assertGreater(swapped, clean)

    def test_chat_choice_scores_single_token_letters(self):
        tokenizer = ChatTokenizer()
        options = ("archive", "nursery")
        prefix, position, suffix = story_prefix_and_question(
            tokenizer, "B.", "key", "chat_choice", options)
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content":
              "Story:\nB.\n\nQuestion: Which room is the key in now?\n"
              "A: archive\nB: nursery\nAnswer with only A or B."}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        self.assertEqual("".join(map(chr, prefix + suffix)), rendered)
        ids_a, positions_a, pos_a = answer_ids(
            tokenizer, "B.", "key", "A", "chat_choice", options)
        ids_b, positions_b, pos_b = answer_ids(
            tokenizer, "B.", "key", "B", "chat_choice", options)
        self.assertEqual((position, pos_a, pos_b), (position, position, position))
        self.assertEqual(len(positions_a), 1)
        self.assertEqual(len(positions_b), 1)
        self.assertEqual(ids_a[:positions_a[0]], ids_b[:positions_b[0]])
        self.assertIn("archive", rendered)
        self.assertIn("nursery", rendered)
        model = TinyCausalModel()
        donor_prefix, donor_pos, _ = story_prefix_and_question(
            tokenizer, "A.", "key", "chat_choice", options)
        donor = capture_states(model, donor_prefix, donor_pos, [0], "cpu")
        own = capture_states(model, prefix, position, [0], "cpu")
        clean = score_margin(model, tokenizer, "B.", "key", "archive", "nursery", 2,
                             None, None, "cpu", "chat_choice")
        self_patch = score_margin(model, tokenizer, "B.", "key", "archive", "nursery", 2,
                                  0, own[0], "cpu", "chat_choice")
        swapped = score_margin(model, tokenizer, "B.", "key", "archive", "nursery", 2,
                               0, donor[0], "cpu", "chat_choice")
        self.assertAlmostEqual(clean, self_patch, places=5)
        self.assertGreater(swapped, clean)

    def test_joint_patch_changes_answer_and_own_states_reproduce_clean(self):
        model = TinyCausalModel()
        tokenizer = ChatTokenizer()
        options = ("archive", "nursery")
        donor_ids, donor_pos, _ = story_prefix_and_question(
            tokenizer, "A.", "key", "chat_choice", options)
        target_ids, target_pos, _ = story_prefix_and_question(
            tokenizer, "B.", "key", "chat_choice", options)
        donor = capture_states(model, donor_ids, donor_pos, [0, 1], "cpu")
        own = capture_states(model, target_ids, target_pos, [0, 1], "cpu")
        clean = score_margin(model, tokenizer, "B.", "key", "archive", "nursery", 2,
                             None, None, "cpu", "chat_choice")
        with patch.object(joint_swap, "JOINT_LAYERS", (0, 1)):
            self_patch = joint_swap.score_pair_joint(
                model, tokenizer, "B.", "key", "archive", "nursery", own, "cpu")
            swapped = joint_swap.score_pair_joint(
                model, tokenizer, "B.", "key", "archive", "nursery", donor, "cpu")
        self.assertAlmostEqual(clean, self_patch["margin"], places=5)
        self.assertGreater(swapped["margin"], clean)
        self.assertEqual(len(model.model.layers[0]._forward_hooks), 0)
        self.assertEqual(len(model.model.layers[1]._forward_hooks), 0)

    def test_decoder_state_scoring_uses_predicted_identity_without_oracle_matching(self):
        record = generator.family_records(0, "validation", 0, 9, 15, 1, 1)[0]
        gold = copy.deepcopy(record["steps"][-1]["entity_slots"])
        scores, _ = score_final_state(list(reversed(gold)), record)
        self.assertEqual(scores["correct_object_rooms"], scores["object_rooms"])
        self.assertEqual(scores["exact_final_states"], 1)
        missing = [slot for slot in gold if slot["kind"] != "object"]
        scores, _ = score_final_state(missing, record)
        self.assertEqual(scores["correct_object_rooms"], 0)
        self.assertEqual(scores["exact_final_states"], 0)
        duplicate = gold + [copy.deepcopy(gold[-1])]
        scores, _ = score_final_state(duplicate, record)
        self.assertEqual(scores["exact_final_states"], 0)

    def test_decoder_slot_argmax_decodes_only_existing_slots(self):
        prediction = {
            "slot_exists": torch.tensor([[[[0., 4.], [4., 0.]]]]),
            "kind": torch.tensor([[[[0., 4.], [4., 0.]]]]),
            "identity": torch.zeros(1, 1, 2, 10),
            "state_status": torch.zeros(1, 1, 2, 3, 3),
            "state_value": torch.zeros(1, 1, 2, 3, 10),
        }
        prediction["identity"][0, 0, 0, 3] = 4.
        prediction["state_value"][0, 0, 0, 0, 7] = 4.
        slots = decode_slots(prediction)
        self.assertEqual(len(slots), 1)
        self.assertEqual((slots[0]["kind"], slots[0]["identity_ref"]), ("object", 3))
        self.assertEqual(slots[0]["fields"]["room"], {"status": "value", "value_ref": 7})

    def test_paired_comparison(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths = []
            for variant, effect in (("base", 0.1), ("lora", 0.2), ("aux", 0.4)):
                path = Path(temporary) / f"{variant}.jsonl"
                path.write_text("".join(json.dumps({"family_id": str(family),
                    "surface_variant": 0, "paraphrase": 0, "direction": direction,
                    "layer": layer, "effect": effect}) + "\n"
                    for family in range(3) for direction in ("a_to_b", "b_to_a")
                    for layer in (0, 1)))
                paths.append(path)
            result = compare(paths[0], [paths[1]], [paths[2]])
            self.assertAlmostEqual(result["layers"]["0"]["aux_minus_lora"]["mean_difference"], 0.2)
            self.assertAlmostEqual(result["layers"]["1"]["base_mean_effect"], 0.1)
            self.assertEqual(result["prompt_style"], "legacy_raw")
            aux_rows = [json.loads(line) for line in paths[2].read_text().splitlines()]
            aux_rows[0]["prompt_style"] = "chat_room"
            paths[2].write_text("".join(json.dumps(row) + "\n" for row in aux_rows))
            with self.assertRaisesRegex(ValueError, "different prompt styles"):
                compare(paths[0], [paths[1]], [paths[2]])
            with self.assertRaises(ValueError):
                paired_bootstrap({"a": 1.0}, {"b": 1.0})

    def test_general_text_nll_gate(self):
        with tempfile.TemporaryDirectory() as temporary:
            reports = []
            for seed in range(3):
                pair = []
                for variant, score in (("lora_only", 2.0), ("aux", 2.04)):
                    path = Path(temporary) / f"{variant}-{seed}.json"
                    path.write_text(json.dumps({"variant": variant, "mean_nll_nats_per_token": score,
                        "scored_tokens": 20, "documents": 2, "corpus_sha256": "corpus",
                        "model": "model", "revision": "revision", "max_tokens": 2048,
                        "checkpoint_seed": seed}))
                    pair.append(path)
                reports.append(pair)
            self.assertTrue(compare_nll([pair[0] for pair in reports],
                                        [pair[1] for pair in reports])["gate_passed"])

    def test_missing_general_text_corpus_is_reported_before_model_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            missing = Path(temporary) / "missing.jsonl"
            result = subprocess.run(
                [sys.executable, str(HERE / "evaluate_nll.py"),
                 "--corpus", str(missing), "--variant", "base",
                 "--output", str(Path(temporary) / "score.json")],
                capture_output=True, text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Corpus not found", result.stderr)


if __name__ == "__main__":
    unittest.main()
