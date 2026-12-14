import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
import check

spec = importlib.util.spec_from_file_location('pilot_tests', check.PILOT / 'test_pipeline.py')
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


class Checks(unittest.TestCase):
    def test_numeric_pairs(self):
        group = dict(paragraphs=['It opened in 1985.'], questions=[
            dict(id='one', question='When did it open?', answers=['1985'], paragraph=0),
            dict(id='two', question='What happened in 1985?', answers=['1985'], paragraph=0)])
        with patch.object(check, 'read_split', return_value=[group]):
            rows = check.examples(None, None)
        self.assertEqual(len(rows), 1)
        self.assertNotEqual(rows[0]['answer'], rows[0]['replacement'])
        self.assertNotIn('1985', rows[0]['changed'])

    def test_gradients_and_roundtrip(self):
        torch.set_num_threads(1)
        for variant in ['8', '32', 'tokens']:
            config = pilot.settings()
            config.update(variant=variant, content_vectors=2 if variant=='8' else 4)
            with patch.object(check, 'load_model', side_effect=pilot.load_tiny):
                model, tokenizer = check.setup(config, 'cpu')
            row = dict(original='Year 1985.', changed='Year 1992.',
                       question='Year?', answer='1985', replacement='1992')
            loss = check.pair_loss(model, tokenizer, row)
            loss.backward()
            for module in [model.writer, model.readers]:
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters()))
            self.assertTrue(all(p.grad is None for p in model.qwen.parameters()))
            self.assertTrue(all(p.grad is None for p in model.address.parameters()))
            self.assertIsNone(model._active_memory)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/'model.pt'
                check.save(path, model.trainable_state_dict())
                model.load_trainable_state_dict(torch.load(path, weights_only=False))
            model.close()
