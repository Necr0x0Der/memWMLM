"""CPU checks for source isolation, retrieval gradients and the CLI pipeline."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

import run
from model import AddressMemory, answer_loss, retrieval_loss
from prepare import prepare, read_split


class Tokenizer:
    eos_token_id = 1
    chat_template = None

    def encode(self, text, **kwargs):
        return [byte + 2 for byte in text.encode()]

    def decode(self, tokens, **kwargs):
        return bytes(token - 2 for token in tokens if token >= 2).decode(errors='replace')


def settings():
    config = json.loads(Path(__file__).with_name('qwen3-1.7b.json').read_text())
    config.update(content_width=16, content_vectors=2, address_width=8,
                  reader_heads=2, injection_indices=[0, 1], block_tokens=32,
                  steps=2, validation_every=1, validation_questions=1, max_new_tokens=2)
    return config


def load_tiny(config, device):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        qwen = Qwen3ForCausalLM(Qwen3Config(vocab_size=258, hidden_size=32,
            intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, head_dim=8, max_position_embeddings=2048,
            eos_token_id=1)).to(device)
        return AddressMemory(qwen, config), Tokenizer()


def article(title):
    return dict(title=title, paragraphs=[dict(context='Mary is in Rome.', qas=[dict(
        id=title, question='Where is Mary?', answers=[dict(text='Rome', answer_start=11)])]),
        dict(context='John is in Paris.', qas=[dict(id=title+'-2', question='Where is John?',
            answers=[dict(text='Paris', answer_start=11)])])])


class PipelineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_gradients_and_source_isolation(self):
        model, tokenizer = load_tiny(settings(), 'cpu')
        content, keys, owners, blocks = model.write(tokenizer, ['Mary is in Rome.', 'John is in Paris.'])
        self.assertEqual(content.dtype, torch.bfloat16)
        self.assertEqual(keys.shape, (2, 2, 8))
        before = model.states(tokenizer.encode('Where is Mary?'))
        scores = model.scores(model.query(tokenizer, 'Where is Mary?'), keys)
        loss = retrieval_loss(scores, torch.tensor([0])) + answer_loss(model, tokenizer,
            'Where is Mary?', 'Rome', model.memory(content, [0]))
        loss.backward()
        for module in [model.writer, model.address, model.question, model.readers]:
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()))
        self.assertTrue(all(p.grad is None for p in model.qwen.parameters()))
        self.assertIsNone(model._active_memory)
        self.assertTrue(torch.equal(before, model.states(tokenizer.encode('Where is Mary?'))))
        model.close()

    def test_bfloat16_backbone_and_two_key_gradients(self):
        model, tokenizer = load_tiny(settings(), 'cpu')
        model.qwen.to(torch.bfloat16)
        content, keys, _, _ = model.write(tokenizer, ['Mary is in Rome.', 'John is in Paris.'])
        scores = model.scores(model.query(tokenizer, 'Where is Mary?'), keys)
        loss = retrieval_loss(scores, torch.tensor([0])) + answer_loss(model, tokenizer,
            'Where is Mary?', 'Rome', model.memory(content, [0]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue((model.address.queries.grad.abs().sum(dim=-1) > 0).all())
        self.assertEqual(next(model.readers.parameters()).dtype, torch.float32)
        model.close()

    def test_train_resume_evaluate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / 'train.json'
            dev = root / 'dev.json'
            train.write_text(json.dumps(dict(data=[article('A'), article('B'), article('C')])))
            dev.write_text(json.dumps(dict(data=[article('D'), article('E')])))
            data = root / 'data'
            prepare(train, dev, data, size=2)
            with self.assertRaises(FileExistsError):
                prepare(train, dev, data)
            manifest = json.loads((data / 'manifest.json').read_text())
            self.assertFalse(set(manifest['outputs']['train']['articles']) & set(manifest['outputs']['validation']['articles']))
            config = settings()
            config_path = root / 'config.json'
            config_path.write_text(json.dumps(config))
            output = root / 'training'
            args = argparse.Namespace(config=config_path, resume=None, data_dir=data, output=output, device='cpu')
            original_save = run.save
            def capture(path, payload):
                original_save(path, payload)
                if path.name == 'last.pt' and payload['step'] == 1:
                    original_save(output / 'step1.pt', payload)
            with patch.object(run, 'load_model', side_effect=load_tiny), patch.object(run, 'save', side_effect=capture):
                run.train(args)
                first = torch.load(output / 'last.pt', weights_only=False)
                args.resume = output / 'step1.pt'
                run.train(args)
                resumed = torch.load(output / 'last.pt', weights_only=False)
                for name, value in first['model_state'].items():
                    self.assertTrue(torch.equal(value, resumed['model_state'][name]), name)
                evaluation = argparse.Namespace(checkpoint=output/'best.pt', data_dir=data,
                    output=root/'evaluation', split='test', limit_groups=0, device='cpu')
                run.evaluate(evaluation)
            report = json.loads((evaluation.output/'report.json').read_text())
            self.assertEqual(report['questions'], 4)
            self.assertEqual(len(report['metrics']), 8)
            self.assertTrue(all(row['count'] == 4 for row in report['metrics'].values()))
            self.assertEqual(run.metrics('The Rome.', ['Rome']), (1., 1.))
            self.assertEqual(run.metrics('New', ['New York']), (0., 2/3))
            (data/'test.jsonl').write_text('{}\n')
            with self.assertRaises(ValueError):
                read_split(data, 'test')


if __name__ == '__main__':
    unittest.main()
