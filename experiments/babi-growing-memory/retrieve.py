"""Train a supervised sentence selector with a frozen memory checkpoint."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn

from model import episode_questions, generate_answer, prompt_ids, supporting_memory
from run import digest, load_model, normalized, read_split


class Selector(nn.Module):
    def __init__(self, hidden, width, vectors):
        super().__init__()
        self.key = nn.Sequential(nn.Linear(2 * width * vectors, 256), nn.GELU(), nn.Linear(256, 128))
        self.query = nn.Linear(hidden, 128)
        self.rank = nn.Sequential(nn.Linear(129, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, records, question):
        interactions = self.key(records) * self.query(question)
        # Explicit age helps distinguish successive facts about the same entity.
        age = torch.arange(len(records) - 1, -1, -1, device=records.device).float().log1p()
        return self.rank(torch.cat((interactions, age[:, None]), dim=-1)).squeeze(-1)


def features(memory, vectors):
    keys = memory.keys[0].reshape(-1, vectors * memory.keys.shape[-1])
    values = memory.values[0].reshape_as(keys)
    return torch.cat((keys, values), dim=-1).float()


@torch.no_grad()
def encode_question(model, tokenizer, question):
    ids = torch.tensor([prompt_ids(tokenizer, question)], device=model.device)
    result = model.qwen(input_ids=ids, use_cache=False, output_hidden_states=True, return_dict=True)
    return result.hidden_states[-1][0, -1].float()


@torch.no_grad()
def collect(model, tokenizer, episodes, config):
    samples = []
    for episode in episodes:
        for event, memory, _ in episode_questions(model, tokenizer, episode, config['source_window']):
            supports = event['supporting_record_indices']
            if len(supports) != 1:
                raise ValueError('This selector pilot requires exactly one supporting sentence')
            samples.append((features(memory, config.get('vectors_per_sentence', 1)).cpu(),
                            encode_question(model, tokenizer, event['question']).cpu(), supports[0]))
    return samples


@torch.no_grad()
def score(selector, samples, device):
    correct = 0
    for records, question, target in samples:
        correct += int(selector(records.to(device), question.to(device)).argmax().item() == target)
    return correct / len(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['train', 'evaluate'])
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--selector', type=Path)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--split', choices=['validation', 'test'], default='validation')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs must be positive')
    if args.command == 'evaluate' and args.selector is None:
        parser.error('evaluate requires --selector')
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if digest(args.data_dir / 'manifest.json') != checkpoint['manifest_sha256']:
        raise ValueError('Dataset manifest mismatch')
    config = checkpoint['config']
    torch.manual_seed(42)
    model, tokenizer = load_model(config, args.device)
    model.load_trainable_state_dict(checkpoint['model_state'])
    model.requires_grad_(False)
    model.eval()
    vectors = config.get('vectors_per_sentence', 1)
    selector = Selector(model.qwen.config.hidden_size, config['memory_width'], vectors).to(args.device)
    metadata = {'checkpoint_sha256': digest(args.checkpoint), 'manifest_sha256': checkpoint['manifest_sha256'],
                'seed': 42, 'epochs': args.epochs, 'learning_rate': 0.0001,
                'source_sha256': digest(Path(__file__)), 'config': config}
    (args.output / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n')
    if args.command == 'train':
        print('Encoding training and validation histories once; frozen features are cached in RAM.', flush=True)
        train = collect(model, tokenizer, read_split(args.data_dir, 'train'), config)
        validation = collect(model, tokenizer, read_split(args.data_dir, 'validation'), config)
        optimizer = torch.optim.AdamW(selector.parameters(), lr=1e-4)
        generator = torch.Generator().manual_seed(42)
        best = -1
        with (args.output / 'train.jsonl').open('w') as stream:
            for epoch in range(1, args.epochs + 1):
                selector.train()
                total = 0
                for index in torch.randperm(len(train), generator=generator).tolist():
                    records, question, target = train[index]
                    optimizer.zero_grad(set_to_none=True)
                    logits = selector(records.to(args.device), question.to(args.device))
                    loss = nn.functional.cross_entropy(logits[None], torch.tensor([target], device=args.device))
                    loss.backward()
                    nn.utils.clip_grad_norm_(selector.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    total += loss.item()
                selector.eval()
                accuracy = score(selector, validation, args.device)
                payload = dict(metadata, state=selector.state_dict(), epoch=epoch, validation_accuracy=accuracy)
                torch.save(payload, args.output / 'last.pt')
                if accuracy > best:
                    best = accuracy
                    torch.save(payload, args.output / 'best.pt')
                row = dict(epoch=epoch, loss=total / len(train), validation_top1=accuracy)
                stream.write(json.dumps(row) + '\n')
                stream.flush()
                print(json.dumps(row), flush=True)
    else:
        saved = torch.load(args.selector, map_location='cpu', weights_only=False)
        if saved['checkpoint_sha256'] != metadata['checkpoint_sha256']:
            raise ValueError('Selector was trained with a different memory checkpoint')
        selector.load_state_dict(saved['state'])
        selector.eval()
        counts = dict(count=0, retrieval_correct=0, answer_correct=0)
        with torch.no_grad(), (args.output / 'predictions.jsonl').open('w') as stream:
            for episode in read_split(args.data_dir, args.split):
                for event, memory, _ in episode_questions(model, tokenizer, episode, config['source_window']):
                    logits = selector(features(memory, vectors), encode_question(model, tokenizer, event['question']))
                    selected = logits.argmax().item()
                    state = supporting_memory(memory, [selected], vectors)
                    prediction = generate_answer(model, tokenizer, event['question'], state, config['max_new_tokens'])
                    retrieved = selected in event['supporting_record_indices']
                    correct = normalized(prediction) == normalized(event['answer'])
                    counts['count'] += 1
                    counts['retrieval_correct'] += int(retrieved)
                    counts['answer_correct'] += int(correct)
                    stream.write(json.dumps(dict(episode_id=episode['episode_id'], event_id=event['event_id'],
                        selected_record=selected, supporting_records=event['supporting_record_indices'],
                        prediction=prediction, answer=event['answer'], correct=correct, retrieved=retrieved)) + '\n')
                stream.flush()
                print(episode['episode_id'], flush=True)
        report = dict(metadata, **counts, split=args.split, selector_sha256=digest(args.selector),
                      retrieval_top1=counts['retrieval_correct']/counts['count'],
                      answer_exact_match=counts['answer_correct']/counts['count'])
        (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2))
    model.close()


if __name__ == '__main__':
    main()
