"""Run with: python -m unittest discover -s experiments/issue-20-content-supervision."""
import importlib.util
import json
from collections import defaultdict
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).with_name("generate_dataset.py")
spec = importlib.util.spec_from_file_location("generator", SCRIPT)
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)


def small_cli(directory):
    command = [sys.executable, str(SCRIPT), "--output-dir", str(directory)]
    for split in g.SPLIT_SPECS:
        command.extend([f"--{split.replace('_', '-')}-families", "2"])
    command.extend(["--surface-variants", "2", "--paraphrases", "2"])
    return command


class GeneratorTests(unittest.TestCase):
    def test_simulator_carry_transfer_and_put(self):
        state = g.blank_state()
        events = [
            {"type": "person_location", "actor": "person_0", "to": "room_0"},
            {"type": "person_location", "actor": "person_1", "to": "room_1"},
            {"type": "object_location", "object": "object_0", "room": "room_0",
             "container": "container_0"},
            g.pickup("person_0", "object_0", "room_0"),
            g.move("person_0", "room_0", "room_1"),
            g.give("person_0", "person_1", "object_0", "room_1"),
            g.put("person_1", "object_0", "room_1"),
        ]
        for event in events:
            g.apply_event(state, event)
        self.assertEqual(
            state["objects"]["object_0"],
            {"room": "room_1", "holder": None, "container": "container_1"},
        )
        with self.assertRaises(ValueError):
            g.apply_event(state, g.give("person_0", "person_1", "object_0", "room_1"))

    def test_counterfactual_family_and_slot_targets(self):
        records = g.family_records(0, "test_combined", 0, 8, 15, 2, 2)
        self.assertEqual(len(records), 8)
        self.assertEqual(len({record["family_id"] for record in records}), 1)
        grouped = defaultdict(list)
        for record in records:
            g.validate_record(record)
            grouped[(record["surface_variant"], record["paraphrase"])].append(record)
        for pair in grouped.values():
            self.assertEqual(len(pair), 2)
            self.assertEqual(len({row["steps"][-1]["sentence"] for row in pair}), 1)
            self.assertEqual(
                len({row["steps"][-1]["event_debug"]["room"] for row in pair}), 2
            )

        record = records[0]
        self.assertIn("heldout_names", record["slice_tags"])
        self.assertIn("heldout_composition", record["slice_tags"])
        self.assertIn("implicit_update", record["slice_tags"])
        give_step = record["steps"][-1]
        self.assertEqual(give_step["event_slot"]["fields"]["location"]["source"], "context")
        implicit = [
            field
            for step in record["steps"]
            for slot in step["entity_slots"]
            for field in slot["fields"].values()
            if field.get("provenance") == "implicit_update"
        ]
        self.assertTrue(implicit)

    def test_unknown_and_not_applicable_are_distinct(self):
        record = g.family_records(3, "adapter_train", 0, 8, 12, 1, 1)[0]
        first = record["steps"][0]
        self.assertTrue(first["unknown_entity_refs"])
        person_slots = [slot for slot in first["entity_slots"] if slot["kind"] == "person"]
        if person_slots:
            self.assertEqual(person_slots[0]["fields"]["holder"]["status"], "not_applicable")
        object_slots = [slot for step in record["steps"] for slot in step["entity_slots"]
                        if slot["kind"] == "object"]
        self.assertTrue(any(
            slot["fields"]["holder"]["status"] == "known_none" for slot in object_slots
        ))

    def test_reserved_compositions_and_vocabularies(self):
        for split, spec in g.SPLIT_SPECS.items():
            records = g.family_records(5, split, 0, 8 if not spec["long"] else 20,
                                       15 if not spec["long"] else 25, 1, 1)
            self.assertTrue({row["composition"] for row in records} <= set(spec["compositions"]))
            vocab = g.VOCABULARIES[spec["vocabulary"]]
            allowed = set().union(*map(set, vocab.values()))
            for row in records:
                self.assertTrue({entity["surface"] for entity in row["entities"]} <= allowed)
        self.assertTrue(set(g.TEST_COMPOSITIONS).isdisjoint(g.TRAIN_COMPOSITIONS))
        self.assertTrue(set(g.DEV_COMPOSITIONS).isdisjoint(g.TRAIN_COMPOSITIONS))

    def test_action_coverage(self):
        kinds = set()
        for family_index in range(100):
            for row in g.family_records(1, "adapter_train", family_index, 10, 15, 1, 1):
                kinds.update(step["event_debug"]["type"] for step in row["steps"])
        self.assertTrue({"move", "pickup", "put", "give"} <= kinds)

    def test_cli_reproducibility_family_isolation_and_overwrite_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirs = [Path(tmp) / name for name in ("a", "b")]
            for directory in dirs:
                subprocess.run(small_cli(directory), check=True, capture_output=True)
            seen = set()
            abstract_seen = set()
            for path in sorted(dirs[0].glob("*.jsonl")):
                self.assertEqual(path.read_bytes(), (dirs[1] / path.name).read_bytes())
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                family_ids = {row["family_id"] for row in rows}
                self.assertFalse(seen & family_ids)
                self.assertEqual(len(rows), len(family_ids) * 2 * 2 * 2)
                seen.update(family_ids)
                by_family = defaultdict(set)
                for row in rows:
                    by_family[row["family_id"]].add(g.digest(
                        [step["event_debug"] for step in row["steps"]]
                    ))
                for abstract_ids in by_family.values():
                    self.assertFalse(abstract_seen & abstract_ids)
                    abstract_seen.update(abstract_ids)
            self.assertEqual(
                (dirs[0] / "manifest.json").read_bytes(),
                (dirs[1] / "manifest.json").read_bytes(),
            )
            result = subprocess.run(small_cli(dirs[0]), capture_output=True)
            self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
