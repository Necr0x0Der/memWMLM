"""Stage A training/evaluation, plus explicit oracle-read diagnostics for direct QA."""
import argparse
from contextlib import ExitStack
from collections import defaultdict
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path
import random
import subprocess
import time

import torch

from memory_model import (ANSWER_PROMPT, MODEL, REVISION, FORMAT, AddressBook, Config,
                          load_system, prompt, source_ids, tokenizer)
from worlds import compact, digest, dump, load


def encoded_target(tok, target):
    return tok(compact(target), add_special_tokens=False)['input_ids'] + [tok.eos_token_id]


def unroll(model, tok, episodes):
    memory, book, states = model.initial(), AddressBook(), []
    for episode in episodes:
        memory = model.write(memory, source_ids(tok, episode), book.specifications(tok, episode))
        states.append(memory)
    return states, book


def oracle_record(memory, book, question):
    """Select by annotated subject/relation, never by target value or source support."""
    query = question.get('query', {})
    if query.get('kind') != 'current':
        raise ValueError('oracle reads require a direct current-fact question with a query annotation')
    key = (book.entities[query['subject']], book.relations[query['relation']])
    return memory.select(key)


def counterfactual_question(world):
    fork = world['counterfactual']
    operations = fork['episodes'][-1]['operations']
    if len(operations) != 1:
        raise ValueError('counterfactual diagnostic requires one updated address')
    subject, relation = operations[0][:2]
    return {**fork, 'kind': 'counterfactual',
            'query': {'kind': 'current', 'subject': subject, 'relation': relation}}


def read_condition(memory, book, question, condition, seed):
    """Shuffle the whole bank BEFORE selecting the oracle row; preserve its address."""
    if condition.startswith('oracle'):
        control = {'oracle': 'memory', 'oracle_null': 'null', 'oracle_shuffled': 'shuffled'}[condition]
        return oracle_record(memory.control(control, seed), book, question)
    if condition in ('memory', 'null', 'shuffled'):
        return memory.control(condition, seed)
    if condition in ('no_source', 'full_context'):
        return None
    raise ValueError(f'unknown read condition: {condition}')


def selected_questions(world, check, count, seed, stage='all'):
    pool = check['questions']
    if stage in ('direct', 'updates', 'oracle'):
        pool = [q for q in pool if q['kind'].startswith('direct_')]
    rng = random.Random(f'{seed}:{world["id"]}:{check["label"]}:{stage}')
    if not pool:
        raise ValueError('no questions for requested curriculum stage')
    if count:
        # In the final phase ensure direct, inverse and group exposure, not only chance sampling.
        if stage == 'all':
            groups = [[q for q in pool if q['kind'].startswith(prefix)] for prefix in ('direct_', 'inverse_')]
            groups.append([q for q in pool if not q['kind'].startswith(('direct_', 'inverse_'))])
            selected = [rng.choice(g) for g in groups if g]
            remaining = [q for q in pool if q not in selected]
            selected += rng.sample(remaining, min(max(0, count-len(selected)), len(remaining)))
        else:
            selected = rng.sample(pool, min(count, len(pool)))
    else:
        selected = list(pool)
    return selected + check['probes']


def curriculum(step, total):
    fraction = step/max(total, 1)
    return 'direct' if fraction < .2 else ('updates' if fraction < .4 else 'all')


def objective(model, tok, world, check_index, count, seed, stage='all', read_scope='full', return_parts=False):
    if read_scope == 'oracle':
        stage = 'oracle'
    chosen = [check_index]
    # Train both sides of replacement in the same graph/step when using the updated checkpoint.
    if check_index == 2:
        chosen.insert(0, 1)
    after = max(world['checks'][i]['after'] for i in chosen)
    states, book = unroll(model, tok, world['episodes'][:after])
    losses, address_losses = [], []
    def add_question(memory, q):
        query = q.get('query', {})
        key = None
        if return_parts and model.cfg.address_loss_weight and read_scope == 'full' and query.get('kind') == 'current':
            key = (book.entities[query['subject']], book.relations[query['relation']])
        ce, ace = model.loss(memory, prompt(tok, ANSWER_PROMPT+q['question']),
                             encoded_target(tok, q['answer']), address_key=key, return_parts=True)
        losses.append(ce)
        if key is not None:
            address_losses.append(ace)
    for index in chosen:
        check = world['checks'][index]
        memory = states[check['after']-1]
        for q in selected_questions(world, check, count, seed, stage):
            active = oracle_record(memory, book, q) if read_scope == 'oracle' else memory
            add_question(active, q)
    # Identical question, alternative new value, same addresses and prefix.
    update = world['checks'][2]
    if stage != 'direct' and after >= update['after']:
        fork = counterfactual_question(world)
        episode = fork['episodes'][-1]
        changed = model.write(states[update['after']-2], source_ids(tok, episode), book.specifications(tok, episode))
        if read_scope == 'oracle':
            changed = oracle_record(changed, book, fork)
        add_question(changed, fork)
    answer_ce = torch.stack(losses).mean()
    address_ce = torch.stack(address_losses).mean() if address_losses else answer_ce.new_zeros(())
    return (answer_ce, address_ce, len(address_losses)) if return_parts else answer_ce


def preflight(tok, rows, limit, full_context=False, direct_only=False):
    maxima = dict(source=0, address=0, answer=0, target=0, full_context=0)
    @lru_cache(maxsize=16384)
    def prefix_length(text):
        return len(prompt(tok, text))
    @lru_cache(maxsize=16384)
    def target_length(text):
        return len(tok(text, add_special_tokens=False)['input_ids'])+1
    for world in rows:
        book = AddressBook()
        for e in world['episodes'] + world['counterfactual']['episodes']:
            maxima['source'] = max(maxima['source'], len(source_ids(tok, e)))
            maxima['address'] = max(maxima['address'], *(len(ids) for _, ids in book.specifications(tok, e)))
        checks = [(c, c['questions']+c['probes']) for c in world['checks']]
        checks.append((world['checks'][2], [world['counterfactual']]))
        for check, questions in checks:
            if direct_only:
                questions = [q for q in questions if q.get('query', {}).get('kind') == 'current'
                             or 'episodes' in q]  # the counterfactual question
            text = '\n'.join(e['text'] for e in world['episodes'][:check['after']])
            for q in questions:
                target = target_length(compact(q['answer']))
                maxima['target'] = max(maxima['target'], target)
                maxima['answer'] = max(maxima['answer'], prefix_length(ANSWER_PROMPT+q['question'])+target)
                if full_context:
                    full = text+'\n\n'+ANSWER_PROMPT.replace('from memory only', 'from the text above')+q['question']
                    maxima['full_context'] = max(maxima['full_context'], prefix_length(full))
    if max(maxima[k] for k in ('source', 'address', 'answer')) > limit:
        raise ValueError(f'No truncation allowed: {maxima}, limit={limit}')
    return maxima


def metadata(args, manifest, cfg):
    import transformers
    return {'format': FORMAT, 'model': MODEL, 'revision': REVISION, 'config': asdict(cfg), 'data': manifest,
            'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            'torch': str(torch.__version__), 'transformers': str(transformers.__version__),
            'code': {p.name: digest(p) for p in Path(__file__).parent.glob('*.py')},
            'git': subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()}


def save(path, model, meta, step, metric):
    temp = path.with_suffix('.tmp')
    torch.save(dict(format=FORMAT, metadata=meta, step=step, validation_ce=metric, weights=model.weights()), temp)
    temp.replace(path)


def parse_output(tok, tokens, ended):
    raw = tok.decode(tokens, skip_special_tokens=True)
    try:
        if not ended:
            raise ValueError('generation token limit reached')
        return json.loads(raw), raw, None
    except (ValueError, TypeError) as error:
        return None, raw, str(error)


def answer_equal(pred, target):
    return type(pred) is type(target) and pred == target


def generate_row(model, tok, memory, q, maximum, limit, source=None):
    text = ANSWER_PROMPT+q['question']
    if source is not None:
        text = source+'\n\n'+ANSWER_PROMPT.replace('from memory only', 'from the text above')+q['question']
    prefix = prompt(tok, text)
    if len(prefix)+maximum > min(limit, model.base.config.max_position_embeddings):
        raise ValueError('generation would exceed context limit')
    tokens, ended = model.generate(memory, prefix, maximum, tok.eos_token_id)
    pred, raw, error = parse_output(tok, tokens, ended)
    return dict(question=q['question'], target=q['answer'], prediction=pred, raw=raw, error=error,
                correct=error is None and answer_equal(pred, q['answer']))


@torch.no_grad()
def validation_generation(model, tok, rows, args):
    records = []
    oracle = getattr(args, 'read_scope', 'full') == 'oracle'
    for world in rows[:args.generation_worlds]:
        check = world['checks'][2]
        states, book = unroll(model, tok, world['episodes'][:check['after']])
        memory = states[-1]
        for q in selected_questions(world, check, 3, args.seed, 'oracle' if oracle else 'all'):
            for condition in (('oracle', 'oracle_null', 'oracle_shuffled') if oracle else ('memory', 'null', 'shuffled')):
                active = read_condition(memory, book, q, condition, args.seed)
                result = generate_row(model, tok, active, q,
                                      args.max_new_tokens, args.max_length)
                records.append(dict(world=world['id'], kind=q['kind'], condition=condition,
                                    read_records=len(active.keys), **result))
    return records


def summarize(records):
    groups = defaultdict(list)
    for row in records:
        for suffix in ('all', row['kind']):
            groups[f'{row["condition"]}/{suffix}'].append(row)
    report = {}
    for key, rows in groups.items():
        stats = dict(examples=len(rows), correct=sum(r['correct'] for r in rows),
                     exact_match=sum(r['correct'] for r in rows)/len(rows),
                     invalid=sum(r['error'] is not None for r in rows))
        lists = [r for r in rows if isinstance(r['target'], list) and all(isinstance(x, str) for x in r['target'])]
        if lists:
            tp = predicted = gold = 0
            for row in lists:
                expected = set(row['target'])
                value = row['prediction']
                actual = set(value) if row['error'] is None and isinstance(value, list) and all(isinstance(x, str) for x in value) else set()
                tp += len(expected & actual)
                predicted += len(actual)
                gold += len(expected)
            stats.update(list_examples=len(lists), list_precision=tp/predicted if predicted else 0.,
                         list_recall=tp/gold if gold else 0., list_tp=tp, list_gold=gold, list_predicted=predicted)
        report[key] = stats
    return report


def train(args):
    read_scope = getattr(args, 'read_scope', 'full')
    rows, manifest = load(args.data, 'train')
    validation, _ = load(args.data, 'validation')
    validation = random.Random(args.seed).sample(validation, min(args.val_worlds, len(validation)))
    torch.manual_seed(args.seed)
    tok, cfg = tokenizer(), Config(reader_key=args.reader_key, reader_value=getattr(args, 'reader_value', 'sum'),
                                  address_loss_weight=getattr(args, 'address_loss_weight', 0.0))
    if read_scope == 'oracle' and cfg.address_loss_weight:
        raise ValueError('address supervision requires full-memory reads')
    reports = {s: preflight(tok, worlds, args.max_length, direct_only=read_scope == 'oracle')
               for s, worlds in [('train', rows), ('validation', validation)]}
    if args.generation_worlds and reports['validation']['target'] > args.max_new_tokens:
        raise ValueError('validation generation limit smaller than gold targets')
    args.output.mkdir(parents=True, exist_ok=False)
    meta = metadata(args, manifest, cfg)
    dump(args.output/'run.json', meta)
    dump(args.output/'preflight.json', reports)
    if args.dry_run:
        return
    model = load_system(args.device, cfg)
    meta['hidden_size'] = model.base.config.hidden_size
    meta['trainable_parameters'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    dump(args.output/'run.json', meta)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0)
    total = args.steps if args.steps is not None else args.epochs*len(rows)
    rng, order = random.Random(args.seed), list(range(len(rows)))
    best, metric, start = float('inf'), float('inf'), time.monotonic()
    try:
        with (args.output/'metrics.jsonl').open('w', buffering=1) as log:
            for step in range(total+1):
                if step:
                    if (step-1) % len(rows) == 0:
                        rng.shuffle(order)
                    index = order[(step-1) % len(rows)]
                    stage = 'oracle' if read_scope == 'oracle' else curriculum(step-1, total)
                    check_index = 0 if stage == 'direct' else (2 if stage == 'updates' else rng.randrange(4))
                    model.train()
                    optimizer.zero_grad(set_to_none=True)
                    answer_ce, address_ce, address_questions = objective(model, tok, rows[index], check_index, args.questions_per_state,
                                     args.seed+step, stage, read_scope, return_parts=True)
                    loss = answer_ce + cfg.address_loss_weight * address_ce
                    if not torch.isfinite(loss):
                        raise ValueError('non-finite loss')
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                    record = dict(step=step, world=rows[index]['id'], stage=stage, check=check_index,
                                  answer_ce=float(answer_ce.detach()), address_ce=float(address_ce.detach()),
                                  total_loss=float(loss.detach()), address_questions=address_questions, grad_norm=float(norm), seconds=time.monotonic()-start)
                    log.write(compact(record)+'\n')
                    print(compact(record), flush=True)
                if step % args.val_every == 0 or step == total:
                    model.eval()
                    with torch.no_grad():
                        # Fixed validation distribution across the entire curriculum.
                        metrics = [objective(model, tok, w, i % 4, args.questions_per_state,
                                             args.seed, read_scope=read_scope).item()
                                   for i, w in enumerate(validation)]
                        metric = sum(metrics)/len(metrics)
                        generated = validation_generation(model, tok, validation, args)
                    dump(args.output/f'validation-{step}.json', dict(summary=summarize(generated), predictions=generated))
                    record = dict(step=step, validation_ce=metric, generation=summarize(generated))
                    log.write(compact(record)+'\n')
                    print(compact(record), flush=True)
                    if metric < best:
                        best = metric
                        save(args.output/'best.pt', model, meta, step, metric)
                        dump(args.output/'checkpoint.json', dict(step=step, validation_ce=metric, sha256=digest(args.output/'best.pt')))
            save(args.output/'last.pt', model, meta, total, metric)
            dump(args.output/'completed.json', dict(steps=total, best_validation_ce=best))
    finally:
        model.close()


def evaluate(args):
    direct_only = getattr(args, 'question_set', 'all') == 'direct'
    diagnostics = getattr(args, 'diagnostics', False)
    if diagnostics and not direct_only:
        raise ValueError('diagnostics require --question-set direct')
    conditions = args.conditions.split(',')
    if any(c.startswith('oracle') for c in conditions) and not direct_only:
        raise ValueError('oracle conditions require --question-set direct')
    rows, manifest = load(args.data, args.split)
    rows = rows[:args.limit]
    cp = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if cp['format'] != FORMAT or cp['metadata']['model'] != MODEL or cp['metadata']['revision'] != REVISION:
        raise ValueError('incompatible checkpoint; old recurrent checkpoints cannot be used')
    if cp['metadata']['data'] != manifest:
        raise ValueError('dataset manifest differs from training')
    # Original Stage-A checkpoints predate the switch and used content in keys.
    config = dict(cp['metadata']['config'])
    config.setdefault('reader_key', 'address_content')
    cfg, tok = Config(**config), tokenizer()
    report = preflight(tok, rows, args.max_length, 'full_context' in conditions, direct_only)
    if report['target'] > args.max_new_tokens:
        raise ValueError('generation limit smaller than gold targets')
    if 'full_context' in args.conditions.split(',') and report['full_context']+args.max_new_tokens > args.max_length:
        raise ValueError('full-context baseline exceeds --max-length')
    args.output.mkdir(parents=True, exist_ok=False)
    dump(args.output/'run.json', {**metadata(args, manifest, cfg), 'checkpoint_sha256': digest(args.checkpoint)})
    model = load_system(args.device, cfg).eval()
    model.restore(cp['weights'])
    records, storage = [], []
    try:
        with torch.no_grad(), ExitStack() as stack:
            stream = stack.enter_context((args.output/'predictions.jsonl').open('w', buffering=1))
            diagnostic_stream = stack.enter_context((args.output/'diagnostics.jsonl').open('w', buffering=1)) if diagnostics else None
            def emit(world, label, condition, active, q, book, source=None):
                result = generate_row(model, tok, active, q, args.max_new_tokens, args.max_length, source)
                row = dict(world=world['id'], profile=world['profile'], stage=label,
                           kind=q['kind'], condition=condition,
                           read_records=len(active.keys) if active is not None else 0, **result)
                records.append(row)
                stream.write(compact(row)+'\n')
                if diagnostic_stream is not None and active is not None:
                    query = q['query']
                    key = (book.entities[query['subject']], book.relations[query['relation']])
                    details = model.diagnose(active, prompt(tok, ANSWER_PROMPT+q['question']),
                                             encoded_target(tok, q['answer']), key)
                    diagnostic_stream.write(compact(dict(world=world['id'], stage=label,
                        kind=q['kind'], condition=condition, question=q['question'], **details))+'\n')
                dump(args.output/'summary.json', summarize(records))
            for world in rows:
                states, book = unroll(model, tok, world['episodes'])
                for check in world['checks']:
                    memory = states[check['after']-1]
                    storage.append(dict(world=world['id'], stage=check['label'], facts=len(memory.keys),
                        value_bytes=memory.values.numel()*memory.values.element_size(),
                        address_bytes=memory.addresses.numel()*memory.addresses.element_size(),
                        logical_id_bytes=16*len(memory.keys)))
                    for condition in conditions:
                        for q in selected_questions(world, check, args.questions_per_state, args.seed,
                                                    'direct' if direct_only else 'all'):
                            active = read_condition(memory, book, q, condition, args.seed)
                            if condition == 'full_context':
                                source = '\n'.join(e['text'] for e in world['episodes'][:check['after']])
                                emit(world, check['label'], condition, active, q, book, source)
                            else:
                                emit(world, check['label'], condition, active, q, book)
                fork = counterfactual_question(world)
                changed, fork_book = unroll(model, tok, fork['episodes'])
                # The same paired alternative is reported for all requested memory controls.
                for condition in conditions:
                    active = read_condition(changed[-1], fork_book, fork, condition, args.seed)
                    source = '\n'.join(e['text'] for e in fork['episodes']) if condition == 'full_context' else None
                    emit(world, 'counterfactual', condition, active, fork, fork_book, source)
                print(compact({'world': world['id'], 'predictions': len(records)}), flush=True)
        dump(args.output/'summary.json', summarize(records))
        dump(args.output/'storage.json', {'states': storage, 'note': 'Live tensors plus logical int64 IDs; Python container/tokenizer/model overhead excluded. No episode archive.'})
        dump(args.output/'completed.json', dict(worlds=len(rows), predictions=len(records)))
    finally:
        model.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('train', 'evaluate'):
        p = sub.add_parser(command)
        p.add_argument('--data', type=Path, required=True)
        p.add_argument('--output', type=Path, required=True)
        p.add_argument('--device', default='cuda')
        p.add_argument('--seed', type=int, default=42)
        p.add_argument('--max-length', type=int, default=4096)
        p.add_argument('--questions-per-state', type=int, default=3)
        p.add_argument('--max-new-tokens', type=int, default=512)
        if command == 'train':
            p.add_argument('--read-scope', choices=['full', 'oracle'], default='full',
                           help='oracle: direct QA only, with one gold-addressed record per read')
            p.add_argument('--reader-value', choices=['sum', 'concat_mlp'], default='sum')
            p.add_argument('--address-loss-weight', type=float, default=0.0)
            p.add_argument('--reader-key', choices=['address', 'address_content'], default='address')
            p.add_argument('--epochs', type=int, default=4)
            p.add_argument('--steps', type=int)
            p.add_argument('--lr', type=float, default=1e-4)
            p.add_argument('--val-every', type=int, default=250)
            p.add_argument('--val-worlds', type=int, default=8)
            p.add_argument('--generation-worlds', type=int, default=1)
            p.add_argument('--dry-run', action='store_true')
        else:
            p.add_argument('--diagnostics', action='store_true', help='teacher-forced per-layer/head measurements for direct QA')
            p.add_argument('--checkpoint', type=Path, required=True)
            p.add_argument('--split', choices=['train', 'validation', 'test'], default='validation')
            p.add_argument('--question-set', choices=['all', 'direct'], default='all')
            p.add_argument('--limit', type=int, default=4)
            p.add_argument('--conditions', default='memory,null,shuffled,no_source,full_context')
    args = parser.parse_args()
    for name in ('max_length', 'max_new_tokens', 'epochs', 'val_every', 'val_worlds', 'limit', 'steps'):
        value = getattr(args, name, None)
        if value is not None and value < 1:
            parser.error(f'{name} must be positive')
    if args.questions_per_state < 0 or getattr(args, 'generation_worlds', 0) < 0:
        parser.error('question/generation counts must be nonnegative')
    if args.command == 'train' and args.lr <= 0:
        parser.error('lr must be positive')
    if args.command == 'evaluate':
        conditions = args.conditions.split(',')
        if len(set(conditions)) != len(conditions) or not set(conditions) <= {
                'memory', 'null', 'shuffled', 'no_source', 'full_context', 'oracle', 'oracle_null', 'oracle_shuffled'}:
            parser.error('invalid/duplicate conditions')
        if any(c.startswith('oracle') for c in conditions) and args.question_set != 'direct':
            parser.error('oracle conditions require --question-set direct')
    (train if args.command == 'train' else evaluate)(args)


if __name__ == '__main__':
    main()
