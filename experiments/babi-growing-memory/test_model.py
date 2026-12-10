"""CPU verification of training, isolation, generation and checkpoint resume."""

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

import run
from model import SentenceMemoryQwen, answer_loss, episode_questions, generate_answer, prompt_ids, supporting_memory
from memwmlm.memory.embedding_memory import MemoryState
from prepare import prepare


class ByteTokenizer:
    eos_token_id = 1
    chat_template = None

    def encode(self, text, **kwargs):
        return [byte + 2 for byte in text.encode()]

    def decode(self, ids, **kwargs):
        return bytes(token - 2 for token in ids if token >= 2).decode(errors="replace")


def tiny_model(config=None, device="cpu"):
    backbone = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=258, hidden_size=32, intermediate_size=48,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, max_position_embeddings=2048,
        eos_token_id=1, pad_token_id=0,
    )).to(device)
    vectors = (config or {}).get("vectors_per_sentence", 1)
    return SentenceMemoryQwen(backbone, width=16, heads=2, injection_indices=(0, 1),
                              vectors_per_sentence=vectors), ByteTokenizer()


STORY = (
    "1 Mary went to the kitchen.\n"
    "2 Where is Mary?\tkitchen\t1\n"
    "3 Mary went to the garden.\n"
    "4 Where is Mary?\tgarden\t3\n"
)


class ModelTests(unittest.TestCase):
    def test_oracle_preserves_pairs_positions_and_mask(self):
        keys = torch.arange(24).reshape(1, 12, 2).float()
        values = keys + 100
        mask = torch.zeros(1, 12, dtype=torch.bool)
        mask[:, 9] = True
        memory = MemoryState(keys, values, mask)
        selected = supporting_memory(memory, [2, 0], 4)
        positions = [0, 1, 2, 3, 8, 9, 10, 11]
        self.assertTrue(torch.equal(selected.keys, keys[:, positions]))
        self.assertTrue(torch.equal(selected.values, values[:, positions]))
        self.assertTrue(torch.equal(selected.mask, mask[:, positions]))
        for invalid in ([], [-1], [3]):
            with self.assertRaises(ValueError):
                supporting_memory(memory, invalid, 4)

    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_write_gradients_frozen_backbone_and_source_isolation(self):
        model, tokenizer = tiny_model()
        calls = []
        handle = model.qwen.register_forward_pre_hook(
            lambda module, positional, keyword: calls.append(keyword), with_kwargs=True)
        history, first = model.write_sentence(tokenizer, "Mary went to the kitchen.", [], None, 128)
        saved = first.values.clone()
        history, second = model.write_sentence(tokenizer, "Mary went to the garden.", history, first, 128)
        self.assertEqual(second.values.shape, (1, 2, 16))
        self.assertTrue(torch.equal(saved, second.values[:, :1]))
        loss = answer_loss(model, tokenizer, "Where is Mary?", "garden", second)
        loss.backward()
        self.assertGreater(float(model.writer.query.grad.norm()), 0)
        self.assertGreater(float(model.writer.projection.weight.grad.norm()), 0)
        self.assertTrue(any(parameter.grad is not None and parameter.grad.norm() > 0 for parameter in model.readers.parameters()))
        self.assertTrue(all(parameter.grad is None for parameter in model.qwen.parameters()))
        self.assertEqual(len(calls), 3)
        for call in calls:
            self.assertNotIn("past_key_values", call)
            self.assertFalse(call["use_cache"])
        prefix = prompt_ids(tokenizer, "Where is Mary?")
        self.assertEqual(calls[-1]["input_ids"][0, :len(prefix)].tolist(), prefix)
        self.assertNotIn("kitchen", tokenizer.decode(calls[-1]["input_ids"][0].tolist()))
        handle.remove()
        model.close()

    def test_generation_matches_manual_greedy(self):
        model, tokenizer = tiny_model()
        model.eval()
        with torch.no_grad():
            _, memory = model.write_sentence(tokenizer, "Mary went to the kitchen.", [], None, 128)
            result = generate_answer(model, tokenizer, "Where is Mary?", memory, 3)
            tokens = prompt_ids(tokenizer, "Where is Mary?")
            expected = []
            for _ in range(3):
                ids = torch.tensor([tokens])
                token = int(model(input_ids=ids, attention_mask=torch.ones_like(ids), memory=memory,
                                  use_cache=False).logits[0, -1].argmax())
                if token == tokenizer.eos_token_id:
                    break
                expected.append(token)
                tokens.append(token)
        self.assertEqual(result, tokenizer.decode(expected).strip())
        model.close()

    def test_bfloat_backbone_with_float_writer_and_readers(self):
        model, tokenizer = tiny_model()
        model.qwen.to(dtype=torch.bfloat16)
        _, memory = model.write_sentence(tokenizer, "Mary went to the kitchen.", [], None, 128)
        self.assertEqual(memory.values.dtype, torch.float32)
        loss = answer_loss(model, tokenizer, "Where is Mary?", "kitchen", memory)
        loss.backward()
        self.assertTrue(torch.isfinite(model.writer.query.grad).all())
        self.assertGreater(float(model.writer.query.grad.norm()), 0)
        model.close()

    def test_four_vectors_keep_sentence_order_and_receive_gradients(self):
        model, tokenizer = tiny_model({"vectors_per_sentence": 4})
        episode = {"events": [
            {"type": "write", "text": "Mary went to the kitchen."},
            {"type": "question", "visible_record_count": 1},
            {"type": "write", "text": "Mary went to the garden."},
            {"type": "question", "visible_record_count": 2},
        ]}
        positions = []
        handle = model.writer.register_forward_pre_hook(lambda module, inputs: positions.append(inputs[1]))
        questions = list(episode_questions(model, tokenizer, episode, 128))
        self.assertEqual(positions, [0, 1])
        self.assertEqual([memory.keys.shape[1] for _, memory, _ in questions], [4, 8])
        self.assertTrue(torch.equal(questions[0][1].values, questions[1][1].values[:, :4]))
        loss = answer_loss(model, tokenizer, "Where is Mary?", "garden", questions[-1][1])
        loss.backward()
        self.assertTrue((model.writer.query.grad.norm(dim=-1) > 0).all())
        handle.remove()
        model.close()

    def test_shared_initialization_and_old_checkpoint(self):
        torch.manual_seed(7)
        single, _ = tiny_model()
        single_state = single.trainable_state_dict()
        torch.manual_seed(7)
        multiple, _ = tiny_model({"vectors_per_sentence": 4})
        multiple_state = multiple.trainable_state_dict()
        for name, value in single_state.items():
            if name == "writer.query":
                self.assertTrue(torch.equal(value, multiple_state[name][:, :1]))
            else:
                self.assertTrue(torch.equal(value, multiple_state[name]), name)
        restored, _ = tiny_model()
        restored.load_trainable_state_dict(single_state)
        self.assertEqual(restored.vectors_per_sentence, 1)
        for model in (single, multiple, restored):
            model.close()

    def test_fixed_training_subset_matches_evaluation(self):
        episodes = [{"episode_id": str(i)} for i in range(50)]
        selected = run.training_subset(episodes, 32, 42)
        checkpoint = {"provenance": {"training_episode_ids": [item["episode_id"] for item in selected]}}
        self.assertEqual(run.checkpoint_training_subset(episodes, checkpoint), selected)
        self.assertEqual(run.checkpoint_training_subset(episodes, {}), episodes)
        self.assertEqual(run.training_subset(episodes, 32, 42), selected)
        with self.assertRaises(ValueError):
            run.training_subset(episodes, 51, 42)

    def test_full_train_resume_and_evaluation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "qa1_fixture_train.txt").write_text(STORY * 4)
            (root / "qa1_fixture_test.txt").write_text(STORY * 2)
            data = root / "data"
            prepare(root, data, [1], 0.25, 42)
            config = json.loads(Path(__file__).with_name("qa1.json").read_text())
            config.update(steps=2, validation_every=1, validation_episodes=1,
                          source_window=128, max_new_tokens=2, dtype="float32",
                          train_episodes=2, vectors_per_sentence=4)
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config))
            output = root / "training"
            args = argparse.Namespace(config=config_path, resume=None, data_dir=data, output=output, device="cpu")
            original_save = run.save_checkpoint

            def save_first(path, payload):
                original_save(path, payload)
                if path.name == "last.pt" and payload["step"] == 1:
                    original_save(output / "step1.pt", payload)

            # Fixed backbone initialization models reloading identical pretrained weights.
            def load_fixed(config, device):
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(123)
                    return tiny_model(config, device)

            with patch.object(run, "load_model", side_effect=load_fixed), patch.object(run, "save_checkpoint", side_effect=save_first):
                run.train(args)
                first_run = torch.load(output / "last.pt", weights_only=False)
                args.resume = output / "step1.pt"
                run.train(args)
                resumed = torch.load(output / "last.pt", weights_only=False)
                for name, value in first_run["model_state"].items():
                    self.assertTrue(torch.equal(value, resumed["model_state"][name]), name)
                evaluate_args = argparse.Namespace(checkpoint=output / "best.pt", data_dir=data,
                    split="test", output=root / "evaluation", device="cpu", limit=2)
                run.evaluate(evaluate_args)
                evaluate_args.oracle_support = True
                evaluate_args.output = root / "oracle-evaluation"
                run.evaluate(evaluate_args)
                evaluate_args.oracle_support = False
                evaluate_args.split = "train"
                evaluate_args.limit = 0
                evaluate_args.output = root / "train-evaluation"
                run.evaluate(evaluate_args)
            report = json.loads((root / "evaluation/report.json").read_text())
            self.assertEqual(report["metrics"]["original_memory"]["count"], 4)
            self.assertEqual(report["metrics"]["shuffled_memory"]["count"], 4)
            self.assertEqual(report["metrics"]["counterfactual_memory"]["count"], 4)
            self.assertEqual(report["skipped_shuffles"], 0)
            oracle_report = json.loads((root / "oracle-evaluation/report.json").read_text())
            self.assertEqual(set(oracle_report["metrics"]), {"original_memory", "oracle_support_memory"})
            self.assertEqual(oracle_report["metrics"]["oracle_support_memory"]["count"], 4)
            oracle_rows = [json.loads(line) for line in (root / "oracle-evaluation/predictions.jsonl").read_text().splitlines()]
            original_rows = [json.loads(line) for line in (root / "evaluation/predictions.jsonl").read_text().splitlines()]
            self.assertEqual([x["prediction"] for x in oracle_rows if x["condition"] == "original_memory"],
                             [x["prediction"] for x in original_rows if x["condition"] == "original_memory"])
            self.assertTrue(all(x["memory_vectors"] == 4 and x["read_records"] == 1
                                for x in oracle_rows if x["condition"] == "oracle_support_memory"))
            train_report = json.loads((root / "train-evaluation/report.json").read_text())
            self.assertEqual(train_report["episodes"], 2)
            predictions = [json.loads(line) for line in (root / "train-evaluation/predictions.jsonl").read_text().splitlines()]
            self.assertEqual({row["episode_id"] for row in predictions},
                             set(first_run["provenance"]["training_episode_ids"]))
            self.assertTrue(all(row["memory_vectors"] == row["records"] * 4 for row in predictions))

    def test_counterfactual_changes_locations_and_answers(self):
        episode = {"events": [
            {"type": "write", "text": "Mary went to the kitchen."},
            {"type": "question", "question": "Where is Mary?", "answer": "kitchen"},
        ]}
        swapped = run.counterfactual(episode)
        self.assertEqual(swapped["events"][0]["text"], "Mary went to the office.")
        self.assertEqual(swapped["events"][1]["answer"], "office")
        self.assertEqual(episode["events"][1]["answer"], "kitchen")


if __name__ == "__main__":
    unittest.main()
