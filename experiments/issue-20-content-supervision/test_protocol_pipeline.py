"""Lightweight integration checks without downloading or loading Qwen3-4B."""
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import data
from content_decoder import ContentDecoder, entity_slot_loss, event_fields_loss
from check_nll import compare as compare_nll
from compare_probes import family_differences
from extract_probe_features import targets_for_record
from fit_probe import evaluate, fit

spec = importlib.util.spec_from_file_location("generator_protocol", HERE / "generate_dataset.py")
generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)


class ProtocolTests(unittest.TestCase):
    def test_real_family_targets_and_full_decoder_gradients(self):
        records = generator.family_records(0, "validation", 0, 9, 15, 1, 1)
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
        self.assertTrue(torch.isfinite(state["total"]))
        self.assertGreater(float(event["context"].detach()), 0)
        self.assertIsNotNone(decoder.input_proj.weight.grad)
        targets = targets_for_record(records[0])
        self.assertTrue(all(row["step"] == len(records[0]["steps"]) - 1 for row in targets))
        self.assertTrue(any(row["field"] == "previous_distinct_room" for row in targets))
        self.assertTrue(all("question" in row for row in targets))

    def test_linear_probe_uses_only_hidden_vector(self):
        torch.manual_seed(0)
        vectors = torch.randn(24, 8)
        labels = (vectors[:, 0] > 0).long()
        rows = [{"provenance": "implicit_update" if i % 2 else "carried_forward"}
                for i in range(len(labels))]
        model = fit(vectors, labels, 0.01, 0, 2, "cpu")
        scores, predictions = evaluate(model, vectors, labels, rows, "cpu")
        self.assertEqual(model.in_features, 8)
        self.assertEqual(len(predictions), len(rows))
        self.assertEqual(scores["implicit_count"], 12)
        self.assertTrue(0 <= scores["accuracy"] <= 1)

    def test_final_implicit_slice_survives_later_sentences(self):
        found = False
        for family_index in range(20):
            for record in generator.family_records(0, "probe_train", family_index, 5, 15, 1, 1):
                final = targets_for_record(record)
                last_step = record["steps"][-1]
                for row in final:
                    if row["field"] != "object_room" or row["provenance"] != "implicit_update":
                        continue
                    slot = next(slot for slot in last_step["entity_slots"]
                                if slot["identity_ref"] == row["entity_ref"])
                    if slot["fields"]["room"]["provenance"] != "implicit_update":
                        found = True
                        break
                if found:
                    break
            if found:
                break
        self.assertTrue(found, "Expected a final state whose implicit move preceded the last sentence")

    def test_probe_cli_and_paired_bootstrap(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = {}
            for split in ("probe_train", "validation", "test_combined"):
                rows = [{"field": "object_room", "entity_ref": index % 2,
                         "question": f"object_{index % 2}_room", "target": index % 2,
                         "provenance": "implicit_update", "family_id": f"{split}-{index}",
                         "story_id": f"{split}-{index}-story", "step": 0, "last_step": 0,
                         "room_mentions": [index % 2]}
                        for index in range(8)]
                path = root / f"{split}.pt"
                torch.save({"features": torch.randn(8, 8), "rows": rows,
                            "provenance": {"split": split, "pooling": "final_layer_last_sentence_token",
                                           "variant": "base",
                                           "checkpoint_sha256": None}}, path)
                paths[split] = path
            output = root / "probe"
            subprocess.run([sys.executable, str(HERE / "fit_probe.py"),
                            "--train-features", str(paths["probe_train"]),
                            "--validation-features", str(paths["validation"]),
                            "--test-features", str(paths["test_combined"]),
                            "--output-dir", str(output), "--epochs", "1"],
                           check=True, capture_output=True)
            self.assertEqual(len((output / "predictions.jsonl").read_text().splitlines()), 8)
            report = json.loads((output / "report.json").read_text())
            self.assertIn("test", report)
            self.assertEqual(report["questions"], ["object_0_room", "object_1_room"])
            saved = torch.load(output / "probe.pt", map_location="cpu", weights_only=False)
            self.assertEqual(saved["input_size"], 8)
            self.assertEqual(set(saved["state_dicts"]), set(report["questions"]))
            differences = family_differences(output / "predictions.jsonl", output / "predictions.jsonl")
            self.assertEqual(len(differences), 8)
            self.assertTrue(all(value == 0 for value in differences.values()))

    def test_general_text_nll_gate(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths = []
            for variant, score in (("lora_only", 2.0), ("aux", 2.04)):
                path = Path(temporary) / f"{variant}.json"
                path.write_text(json.dumps({"variant": variant, "mean_nll_nats_per_token": score,
                                            "scored_tokens": 20, "documents": 2,
                                            "corpus_sha256": "corpus", "model": "model",
                                            "revision": "revision", "max_tokens": 2048,
                                            "checkpoint_seed": 0}))
                paths.append(path)
            reports = []
            for seed in range(3):
                pair = []
                for source in paths:
                    payload = json.loads(source.read_text())
                    payload["checkpoint_seed"] = seed
                    destination = Path(temporary) / f"{source.stem}-{seed}.json"
                    destination.write_text(json.dumps(payload))
                    pair.append(destination)
                reports.append(pair)
            report = compare_nll([pair[0] for pair in reports], [pair[1] for pair in reports])
            self.assertTrue(report["gate_passed"])
            self.assertAlmostEqual(report["mean_difference"], 0.04)


if __name__ == "__main__":
    unittest.main()
