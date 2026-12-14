"""Paired numeric content transmission diagnostic; reuses the address pilot readers."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import sys

import torch
from torch import nn

PILOT = Path(__file__).resolve().parents[1] / 'squad-address-memory'
sys.path.insert(0, str(PILOT))
from model import answer_loss, generate
from prepare import read_split, digest
from run import load_model, metrics, save


def examples(directory, split):
    """Only unambiguous standalone integers, absent from the question."""
    result = []
    for group in read_split(directory, split):
        for q in group['questions']:
            answers = set(q['answers'])
            if len(answers) != 1:
                continue
            answer = next(iter(answers))
            if not re.fullmatch(r'[1-9][0-9]{0,3}', answer):
                continue
            pattern = r'(?<![\w.,/+-])' + re.escape(answer) + r'(?![\w/%-]|[.,][0-9])'
            source = group['paragraphs'][q['paragraph']]
            if len(re.findall(pattern, source)) != 1 or answer in q['question']:
                continue
            seed = int(hashlib.sha256(q['id'].encode()).hexdigest()[:16], 16)
            rng = random.Random(seed)
            candidates = [str(n) for n in range(10 ** (len(answer)-1), 10 ** len(answer))
                          if str(n) != answer and str(n) not in source and str(n) not in q['question']]
            if not candidates:
                continue
            replacement = rng.choice(candidates)
            result.append(dict(id=q['id'], question=q['question'], original=source,
                changed=re.sub(pattern, replacement, source), answer=answer, replacement=replacement))
    if not result:
        raise ValueError('No eligible numeric questions')
    return result


def setup(config, device):
    model, tokenizer = load_model(config, device)
    if config['variant'] == 'tokens':
        model.writer = nn.Sequential(nn.LayerNorm(model.qwen.config.hidden_size),
            nn.Linear(model.qwen.config.hidden_size, config['content_width']),
            nn.LayerNorm(config['content_width'])).to(model.device)
    model.address.requires_grad_(False)
    model.question.requires_grad_(False)
    return model, tokenizer


def write(model, tokenizer, source):
    tokens = tokenizer.encode(source, add_special_tokens=False)
    chunks = []
    for start in range(0, len(tokens), model.settings['block_tokens']):
        hidden = model.states(tokens[start:start + model.settings['block_tokens']])
        content = model.writer(hidden)
        chunks.append(content.reshape(-1, model.settings['content_width']))
    content = torch.cat(chunks).to(torch.bfloat16).float().unsqueeze(0)
    from memwmlm.memory.embedding_memory import MemoryState
    return MemoryState(content, content)


def pair_loss(model, tokenizer, row):
    losses = []
    for field, target in [('original', 'answer'), ('changed', 'replacement')]:
        memory = write(model, tokenizer, row[field])
        losses.append(answer_loss(model, tokenizer, row['question'], row[target], memory))
    return sum(losses) / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['audit', 'train', 'evaluate'])
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--variant', choices=['8', '32', 'tokens'], default='8')
    parser.add_argument('--steps', type=int, default=10000)
    parser.add_argument('--validation-every', type=int, default=250)
    parser.add_argument('--limit', type=int, default=64)
    parser.add_argument('--split', choices=['validation', 'test'], default='validation')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if min(args.steps, args.validation_every, args.limit) <= 0:
        parser.error('steps, validation-every and limit must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    if args.command == 'audit':
        counts = {}
        for split in ['train', 'validation', 'test']:
            rows = examples(args.data_dir, split)
            counts[split] = len(rows)
            (args.output / (split + '.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows))
        (args.output / 'counts.json').write_text(json.dumps(counts, indent=2))
        print(counts)
        return
    config = json.loads((PILOT / 'qwen3-1.7b.json').read_text())
    config.update(variant=args.variant, content_vectors=int(args.variant) if args.variant != 'tokens' else 8)
    checkpoint = None
    if args.command == 'evaluate':
        if args.checkpoint is None:
            parser.error('evaluate requires --checkpoint')
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        config = checkpoint['config']
        if checkpoint['manifest'] != digest(args.data_dir / 'manifest.json'):
            raise ValueError('Dataset mismatch')
    random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    model, tokenizer = setup(config, args.device)
    meta = dict(config=config, manifest=digest(args.data_dir / 'manifest.json'),
        script_sha256=digest(Path(__file__)),
        dependency_hashes={n: digest(PILOT / n) for n in ['model.py', 'run.py', 'prepare.py']},
        steps=args.steps, validation_every=args.validation_every, limit=args.limit,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    (args.output / 'run.json').write_text(json.dumps(meta, indent=2))
    if args.command == 'train':
        train = examples(args.data_dir, 'train')
        heldout = examples(args.data_dir, 'validation')
        random.Random(42).shuffle(heldout)
        heldout = heldout[:args.limit]
        (args.output / 'validation_ids.json').write_text(json.dumps([r['id'] for r in heldout]))
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=config['learning_rate'])
        best = float('inf')
        model.train()
        with (args.output / 'train.jsonl').open('w') as stream:
            for step in range(1, args.steps + 1):
                row = random.choice(train)
                optimizer.zero_grad(set_to_none=True)
                loss = pair_loss(model, tokenizer, row)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                optimizer.step()
                stat = dict(step=step, loss=loss.item(), gradient_norm=float(norm))
                if step % args.validation_every == 0 or step == args.steps:
                    model.eval()
                    with torch.no_grad():
                        val = sum(pair_loss(model, tokenizer, r).item() for r in heldout) / len(heldout)
                    if not torch.isfinite(torch.tensor(val)):
                        raise ValueError('Nonfinite validation loss')
                    stat['validation_loss'] = val
                    payload = dict(meta, step=step, model_state=model.trainable_state_dict())
                    save(args.output / 'last.pt', payload)
                    if val < best:
                        best = val
                        save(args.output / 'best.pt', payload)
                    model.train()
                stream.write(json.dumps(stat)+'\n')
                stream.flush()
                print(json.dumps(stat), flush=True)
    else:
        model.load_trainable_state_dict(checkpoint['model_state'])
        model.eval()
        rows = examples(args.data_dir, args.split)
        random.Random(42).shuffle(rows)
        rows = rows[:args.limit]
        totals = {}
        both = 0
        with torch.no_grad(), (args.output / 'predictions.jsonl').open('w') as stream:
            for index, row in enumerate(rows):
                memories = {f: write(model, tokenizer, row[f]) for f in ['original', 'changed']}
                correct = []
                for field, target, other in [('original','answer','changed'), ('changed','replacement','original')]:
                    for condition, memory, source in [
                        ('memory', memories[field], None), ('swapped', memories[other], None),
                        ('null', None, None), ('text', None, row[field])]:
                        prediction = generate(model, tokenizer, row['question'], memory, source)
                        em, f1 = metrics(prediction, [row[target]])
                        stat = totals.setdefault(field+'_'+condition, [0, 0., 0.])
                        stat[0] += 1
                        stat[1] += em
                        stat[2] += f1
                        if condition == 'memory':
                            correct.append(em)
                        stream.write(json.dumps(dict(row, field=field, condition=condition,
                            prediction=prediction, em=em, f1=f1))+'\n')
                both += all(correct)
                stream.flush()
                print(f'Evaluated {index+1}/{len(rows)} pairs', flush=True)
        report = dict(pairs=len(rows), both_correct=both/len(rows), split=args.split,
            checkpoint_sha256=digest(args.checkpoint), step=checkpoint['step'],
            metrics={k:dict(count=v[0], em=v[1]/v[0], f1=v[2]/v[0]) for k,v in totals.items()})
        (args.output / 'report.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    model.close()


if __name__ == '__main__':
    main()
