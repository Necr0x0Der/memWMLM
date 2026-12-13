"""Train and evaluate compressed content with learned address keys on SQuAD."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import re
import string
import subprocess

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from model import AddressMemory, answer_loss, generate, retrieval_loss
from prepare import digest, read_split


def load_model(config, device):
    qwen = AutoModelForCausalLM.from_pretrained(config['model'], revision=config['revision'],
        torch_dtype=getattr(torch, config['dtype']), attn_implementation='sdpa').to(device)
    config['revision'] = getattr(qwen.config, '_commit_hash', None) or config['revision']
    tokenizer = AutoTokenizer.from_pretrained(config['model'], revision=config['revision'])
    return AddressMemory(qwen, config), tokenizer


def save(path, payload):
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def validate(config):
    for key in ['content_vectors', 'content_width', 'address_keys', 'address_width', 'reader_heads',
                'block_tokens', 'top_k', 'steps', 'validation_every', 'validation_questions',
                'max_new_tokens', 'key_temperature', 'retrieval_temperature', 'learning_rate']:
        if config[key] <= 0:
            raise ValueError(f'{key} must be positive')
    if config['content_width'] % config['reader_heads']:
        raise ValueError('content_width must be divisible by reader_heads')
    if config['dtype'] not in ['bfloat16', 'float32']:
        raise ValueError('Unsupported backbone dtype')
    if not 0 <= config['oracle_training_probability'] <= 1:
        raise ValueError('Invalid oracle probability')
    if config['retrieval_weight'] < 0 or config['oracle_warmup_steps'] < 0:
        raise ValueError('Loss weight and warmup must be nonnegative')


def inventory(data):
    return [(i, j) for i, group in enumerate(data) for j in range(len(group['questions']))]


def selected_indices(scores, count):
    return scores.topk(min(count, scores.numel())).indices.sort().values


def positives(owners, question, device):
    indices = [i for i, owner in enumerate(owners) if owner == question['paragraph']]
    if not indices:
        raise ValueError('Question source paragraph has no records')
    return torch.tensor(indices, device=device)


@torch.no_grad()
def validation(model, tokenizer, data, pairs):
    model.eval()
    totals = dict(oracle_answer_ce=0., retrieval_loss=0., paragraph_hit_at_1=0., paragraph_hit_at_k=0.)
    for i, j in pairs:
        group, question = data[i], data[i]['questions'][j]
        content, keys, owners, _ = model.write(tokenizer, group['paragraphs'])
        scores = model.scores(model.query(tokenizer, question['question']), keys)
        positive = positives(owners, question, model.device)
        chosen = selected_indices(scores, model.settings['top_k'])
        totals['oracle_answer_ce'] += answer_loss(model, tokenizer, question['question'], question['answers'][0],
                                                 model.memory(content, positive)).item()
        totals['retrieval_loss'] += retrieval_loss(scores, positive).item()
        totals['paragraph_hit_at_1'] += owners[scores.argmax().item()] == question['paragraph']
        totals['paragraph_hit_at_k'] += any(owners[index] == question['paragraph'] for index in chosen.tolist())
    totals = {key: value / len(pairs) for key, value in totals.items()}
    totals['selection_loss'] = totals['oracle_answer_ce'] + model.settings['retrieval_weight'] * totals['retrieval_loss']
    model.train()
    return totals


def provenance(args, config):
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
    return dict(config=config, manifest_sha256=digest(args.data_dir / 'manifest.json'), git_commit=commit,
        torch_version=str(torch.__version__), source_hashes={name: digest(Path(__file__).with_name(name))
        for name in ['run.py', 'model.py', 'prepare.py']})


def train(args):
    checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False) if args.resume else None
    config = checkpoint['config'] if checkpoint else json.loads(args.config.read_text())
    validate(config)
    if checkpoint:
        if checkpoint['manifest_sha256'] != digest(args.data_dir / 'manifest.json'):
            raise ValueError('Resume dataset mismatch')
        if Path(checkpoint['output']).resolve() != args.output.resolve():
            raise ValueError('Resume in the original output directory')
    else:
        args.output.mkdir(parents=True, exist_ok=False)
    random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    model, tokenizer = load_model(config, args.device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=config['learning_rate'])
    step, best = 0, float('inf')
    if checkpoint:
        model.load_trainable_state_dict(checkpoint['model_state'])
        optimizer.load_state_dict(checkpoint['optimizer_state'])
        step, best = checkpoint['step'], checkpoint['best_validation_loss']
        random.setstate(checkpoint['python_rng'])
        torch.set_rng_state(checkpoint['torch_rng'])
        if args.device.startswith('cuda'):
            torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
    data = read_split(args.data_dir, 'train')
    heldout = read_split(args.data_dir, 'validation')
    pairs = inventory(data)
    validation_pairs = random.Random(config['seed']).sample(inventory(heldout),
                            min(config['validation_questions'], len(inventory(heldout))))
    meta = provenance(args, config)
    meta['validation_pairs'] = [[heldout[i]['id'], heldout[i]['questions'][j]['id']] for i, j in validation_pairs]
    meta['trainable_parameters'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    name = f'resume-{step}.json' if checkpoint else 'run.json'
    (args.output / name).write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps(dict(event='initialized', training_questions=len(pairs), **meta)), flush=True)
    model.train()
    with (args.output / 'train.jsonl').open('a') as log:
        for step in range(step + 1, config['steps'] + 1):
            i, j = random.choice(pairs)
            group, question = data[i], data[i]['questions'][j]
            optimizer.zero_grad(set_to_none=True)
            content, keys, owners, _ = model.write(tokenizer, group['paragraphs'])
            scores = model.scores(model.query(tokenizer, question['question']), keys)
            positive = positives(owners, question, model.device)
            use_oracle = step <= config['oracle_warmup_steps'] or random.random() < config['oracle_training_probability']
            chosen = positive if use_oracle else selected_indices(scores, config['top_k'])
            reading_loss = answer_loss(model, tokenizer, question['question'], question['answers'][0], model.memory(content, chosen))
            search_loss = retrieval_loss(scores, positive)
            loss = reading_loss + config['retrieval_weight'] * search_loss
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1., error_if_nonfinite=True)
            optimizer.step()
            row = dict(step=step, answer_loss=reading_loss.item(), retrieval_loss=search_loss.item(),
                       oracle=use_oracle, gradient_norm=float(norm))
            if step % config['validation_every'] == 0 or step == config['steps']:
                metrics = validation(model, tokenizer, heldout, validation_pairs)
                if not all(torch.isfinite(torch.tensor(v)) for v in metrics.values()):
                    raise FloatingPointError('Non-finite validation metrics')
                row['validation'] = metrics
                improved = metrics['selection_loss'] < best
                best = min(best, metrics['selection_loss'])
                payload = dict(meta, step=step, best_validation_loss=best, output=str(args.output.resolve()),
                    model_state=model.trainable_state_dict(), optimizer_state=optimizer.state_dict(),
                    python_rng=random.getstate(), torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if args.device.startswith('cuda') else None)
                save(args.output / 'last.pt', payload)
                if improved:
                    save(args.output / 'best.pt', payload)
            log.write(json.dumps(row) + '\n')
            log.flush()
            print(json.dumps(row), flush=True)
    model.close()


def normalize(text):
    text = ''.join(c for c in text.lower() if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def metrics(prediction, answers):
    predicted = normalize(prediction).split()
    best_em, best_f1 = 0., 0.
    for answer in answers:
        target = normalize(answer).split()
        best_em = max(best_em, float(predicted == target))
        common = sum((Counter(predicted) & Counter(target)).values())
        f1 = 2 * common / (len(predicted) + len(target)) if predicted or target else 1.
        best_f1 = max(best_f1, f1)
    return best_em, best_f1


def bm25(question, blocks, tokenizer):
    documents = [normalize(tokenizer.decode(tokens)).split() for tokens in blocks]
    query = set(normalize(question).split())
    average = sum(map(len, documents)) / len(documents) or 1
    scores = []
    for document in documents:
        value = 0.
        for term in query:
            frequency = document.count(term)
            df = sum(term in other for other in documents)
            idf = math.log(1 + (len(documents) - df + .5) / (df + .5))
            value += idf * frequency * 2.2 / (frequency + 1.2 * (.25 + .75 * len(document) / average))
        scores.append(value)
    return sorted(range(len(scores)), key=lambda index: (-scores[index], index))


@torch.no_grad()
def evaluate(args):
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if checkpoint['manifest_sha256'] != digest(args.data_dir / 'manifest.json'):
        raise ValueError('Dataset mismatch')
    model, tokenizer = load_model(checkpoint['config'], args.device)
    model.load_trainable_state_dict(checkpoint['model_state'])
    model.eval()
    data = read_split(args.data_dir, args.split)
    random.Random(model.settings['seed']).shuffle(data)
    if args.limit_groups:
        data = data[:args.limit_groups]
    args.output.mkdir(parents=True, exist_ok=False)
    totals = {}
    count = 0
    hits = dict(paragraph_hit_at_1=0, paragraph_hit_at_k=0, bm25_paragraph_hit_at_k=0)
    with (args.output / 'predictions.jsonl').open('w') as stream:
        for group_index, group in enumerate(data):
            content, keys, owners, blocks = model.write(tokenizer, group['paragraphs'])
            foreign = data[(group_index + 1) % len(data)]
            foreign_content = None
            if foreign['id'] != group['id']:
                foreign_content = model.write(tokenizer, foreign['paragraphs'])[0]
            for question in group['questions']:
                scores = model.scores(model.query(tokenizer, question['question']), keys)
                positive = positives(owners, question, model.device)
                chosen = selected_indices(scores, model.settings['top_k'])
                lexical = bm25(question['question'], blocks, tokenizer)[:model.settings['top_k']]
                hits['paragraph_hit_at_1'] += owners[scores.argmax().item()] == question['paragraph']
                hits['paragraph_hit_at_k'] += any(owners[i] == question['paragraph'] for i in chosen.tolist())
                hits['bm25_paragraph_hit_at_k'] += any(owners[i] == question['paragraph'] for i in lexical)
                count += 1
                conditions = dict(learned=(model.memory(content, chosen), None),
                    oracle=(model.memory(content, positive), None),
                    full_memory=(model.memory(content, list(range(len(content)))), None),
                    null=(None, None),
                    full_context=(None, '\n\n'.join(group['paragraphs'])),
                    oracle_text=(None, group['paragraphs'][question['paragraph']]),
                    bm25=(model.memory(content, sorted(lexical)), None))
                if foreign_content is not None:
                    n = min(len(chosen), len(foreign_content))
                    conditions['shuffled'] = (model.memory(foreign_content, list(range(n))), None)
                for name, (memory, text) in conditions.items():
                    prediction = generate(model, tokenizer, question['question'], memory, text)
                    em, f1 = metrics(prediction, question['answers'])
                    stat = totals.setdefault(name, dict(count=0, exact_match=0., f1=0.))
                    stat['count'] += 1
                    stat['exact_match'] += em
                    stat['f1'] += f1
                    condition_records = {
                        'learned': chosen.tolist(), 'oracle': positive.tolist(),
                        'full_memory': list(range(len(content))), 'null': [],
                        'full_context': [], 'oracle_text': [], 'bm25': sorted(lexical),
                        'shuffled': list(range(min(len(chosen), len(foreign_content)))) if foreign_content is not None else [],
                    }
                    row = dict(group_id=group['id'], question_id=question['id'], condition=name,
                        question=question['question'], answers=question['answers'], prediction=prediction,
                        exact_match=em, f1=f1, selected_records=condition_records[name],
                        learned_selected_records=chosen.tolist(), record_owners=owners,
                        donor_group_id=foreign['id'] if name == 'shuffled' else None,
                        positive_records=positive.tolist(), records=len(content),
                        read_vectors=0 if memory is None else memory.keys.shape[1],
                        stored_bytes=content.numel()*content.element_size()+keys.numel()*keys.element_size(),
                        source_embedding_bytes=sum(map(len, blocks))*model.qwen.config.hidden_size*2)
                    stream.write(json.dumps(row) + '\n')
            stream.flush()
            print(json.dumps(dict(evaluated_group=group['id'], questions=count)), flush=True)
    for stat in totals.values():
        stat['exact_match'] /= stat['count']
        stat['f1'] /= stat['count']
    report = dict(provenance(args, model.settings), checkpoint_sha256=digest(args.checkpoint),
        checkpoint_step=checkpoint['step'], split=args.split, groups=len(data), questions=count,
        metrics=totals, retrieval={key:value/count for key,value in hits.items()},
        shuffle_protocol='next foreign group in seeded order, first min(top-k, available) records; lengths and answers may differ')
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    model.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ['train', 'evaluate']:
        command = sub.add_parser(name)
        command.add_argument('--data-dir', type=Path, required=True)
        command.add_argument('--output', type=Path, required=True)
        command.add_argument('--device', default='cuda')
        if name == 'train':
            command.add_argument('--config', type=Path, default=Path(__file__).with_name('qwen3-1.7b.json'))
            command.add_argument('--resume', type=Path)
        else:
            command.add_argument('--checkpoint', type=Path, required=True)
            command.add_argument('--split', choices=['validation', 'test'], default='validation')
            command.add_argument('--limit-groups', type=int, default=0)
    args = parser.parse_args()
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        parser.error('CUDA unavailable')
    if getattr(args, 'limit_groups', 0) < 0:
        parser.error('limit-groups must be nonnegative')
    (train if args.command == 'train' else evaluate)(args)


if __name__ == '__main__':
    main()
