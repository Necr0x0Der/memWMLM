"""Joint latent writer/update, fact decoder and Qwen reader experiment."""
import argparse
from collections import defaultdict
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path
import random
import subprocess
import time

import torch

from memory_model import (ANSWER_PROMPT, FACT_PROMPT, MODEL, REVISION, FORMAT, Config,
                          load_system, prompt, source_ids, tokenizer)
from worlds import compact, digest, dump, load


def encoded_target(tok, target):
    return tok(compact(target), add_special_tokens=False)['input_ids'] + [tok.eos_token_id]


def selected_questions(world, check, count, seed):
    pool = check['questions']
    stage = 'initial' if check['label'] == 'repeated' else check['label']
    rng = random.Random(f'{seed}:{world["id"]}:{stage}')
    selected = rng.sample(pool, min(count, len(pool))) if count else list(pool)
    return selected + check['probes']


def unroll(model, tok, episodes):
    memory = model.initial()
    states = []
    for episode in episodes:
        ids = torch.tensor([source_ids(tok, episode)], device=model.device)
        memory = model.write(memory, ids)
        states.append(memory)
    return states


def objective(model, tok, world, check, questions_per_state, seed, fact_weight):
    states = unroll(model, tok, world['episodes'][:check['after']])
    memory = states[-1]
    questions = selected_questions(world, check, questions_per_state, seed)
    qa = torch.stack([model.loss(memory, prompt(tok, ANSWER_PROMPT+q['question']),
                                encoded_target(tok, q['answer'])) for q in questions]).mean()
    facts = model.loss(memory, prompt(tok, FACT_PROMPT), encoded_target(tok, check['facts']), 'facts')
    return qa + fact_weight*facts, {'answer_ce': float(qa.detach()), 'facts_ce': float(facts.detach())}


def preflight(tok, rows, max_length):
    longest_source = longest_answer = longest_facts = 0
    longest_answer_target = longest_fact_target = longest_context = 0
    max_episode_count = 0
    @lru_cache(maxsize=8192)
    def prefix_length(text):
        return len(prompt(tok, text))
    @lru_cache(maxsize=8192)
    def target_length(text):
        return len(tok(text, add_special_tokens=False)['input_ids'])+1
    for world_index, world in enumerate(rows):
        if world_index and world_index % 1000 == 0:
            print(compact({'preflight_worlds': world_index, 'total': len(rows)}), flush=True)
        max_episode_count = max(max_episode_count, len(world['episodes']))
        for episode in world['episodes'] + world['counterfactual']['episodes']:
            longest_source = max(longest_source, len(source_ids(tok, episode)))
        for check in world['checks']:
            n = target_length(compact(check['facts']))
            longest_fact_target = max(longest_fact_target, n)
            longest_facts = max(longest_facts, prefix_length(FACT_PROMPT)+n)
            for q in check['questions'] + check['probes']:
                n = target_length(compact(q['answer']))
                longest_answer_target = max(longest_answer_target, n)
                longest_answer = max(longest_answer, prefix_length(ANSWER_PROMPT+q['question'])+n)
        # Conservative full-context bound: whole stream plus the longest local QA.
        source = '\n'.join(f"Episode {e['id']}: {e['text']}" for e in world['episodes'])
        longest_context = max(longest_context, len(tok(source, add_special_tokens=False)['input_ids']))
    if max(longest_source, longest_answer, longest_facts) > max_length:
        raise ValueError(f'No truncation permitted: source={longest_source}, answer={longest_answer}, facts={longest_facts} > {max_length}')
    return dict(worlds=len(rows), source_max=longest_source, answer_max=longest_answer,
                facts_max=longest_facts, max_episodes=max_episode_count,
                answer_target_max=longest_answer_target, fact_target_max=longest_fact_target,
                full_context_upper_bound=longest_context+longest_answer)


def training_schedule(rows, epochs, steps, seed):
    """Shuffle complete world passes; rotate state checkpoints across passes."""
    total = steps if steps is not None else epochs*len(rows)
    rng = random.Random(seed)
    order, epoch = [], -1
    for step in range(total):
        if step % len(rows) == 0:
            epoch += 1
            order = list(range(len(rows)))
            rng.shuffle(order)
        index = order[step % len(rows)]
        yield epoch, index, (index+epoch) % len(rows[index]['checks'])


def metadata(args, manifest, cfg):
    import transformers
    return {'format': FORMAT, 'model': MODEL, 'revision': REVISION, 'config': asdict(cfg), 'data': manifest,
            'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            'torch': str(torch.__version__), 'transformers': str(transformers.__version__),
            'code': {p.name: digest(p) for p in Path(__file__).parent.glob('*.py')},
            'git': subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()}


def checkpoint_save(path, model, meta, step, metric):
    temp = path.with_suffix('.tmp')
    torch.save({'format': FORMAT, 'metadata': meta, 'step': step, 'validation_ce': metric,
                'weights': model.weights()}, temp)
    temp.replace(path)


def train(args):
    if (args.steps is not None and args.steps < 1) or args.epochs < 1 or args.val_every < 1 or args.val_worlds < 1 or args.fact_weight <= 0 or args.questions_per_state < 1:
        raise ValueError('positive steps, validation frequency, fact weight and questions are required')
    rows, manifest = load(args.data, 'train')
    validation, _ = load(args.data, 'validation')
    validation = random.Random(args.seed).sample(validation, min(args.val_worlds, len(validation)))
    if not validation:
        raise ValueError('empty validation')
    torch.manual_seed(args.seed)
    total_steps = args.steps if args.steps is not None else args.epochs*len(rows)
    schedule = iter(training_schedule(rows, args.epochs, args.steps, args.seed))
    tok = tokenizer()
    report = {s: preflight(tok, data, args.max_length) for s, data in [('train', rows), ('validation', validation)]}
    if args.dry_run:
        test_rows, _ = load(args.data, 'test')
        report['test_shapes_only'] = preflight(tok, test_rows, args.max_length)
    cfg = Config(slots=args.slots, width=args.width, organization=args.organization)
    args.output.mkdir(parents=True, exist_ok=False)
    meta = metadata(args, manifest, cfg)
    meta['training_steps'] = total_steps
    meta['validation_ids'] = [w['id'] for w in validation]
    dump(args.output/'run.json', meta)
    dump(args.output/'preflight.json', report)
    print(compact(report), flush=True)
    if args.dry_run:
        return
    model = load_system(args.device, cfg)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0)
    meta['trainable_parameters'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    meta['semantic_state_bytes'] = cfg.slots*cfg.width*4
    dump(args.output/'run.json', meta)
    best = float('inf')
    start = time.monotonic()
    try:
        with (args.output/'metrics.jsonl').open('w', buffering=1) as log:
            for step in range(total_steps+1):
                if step:
                    model.train()
                    epoch, index, check_index = next(schedule)
                    world = rows[index]
                    check = world['checks'][check_index]
                    optimizer.zero_grad(set_to_none=True)
                    loss, losses = objective(model, tok, world, check, args.questions_per_state, args.seed+step, args.fact_weight)
                    if not torch.isfinite(loss):
                        raise ValueError('non-finite loss')
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                    record = dict(step=step, epoch=epoch+1, total_steps=total_steps,
                                  world=world['id'], after=check['after'], loss=float(loss.detach()),
                                  grad_norm=float(norm), elapsed_seconds=time.monotonic()-start, **losses)
                    log.write(compact(record)+'\n')
                    print(compact(record), flush=True)
                if step % args.val_every == 0 or step == total_steps:
                    model.eval()
                    with torch.no_grad():
                        # One fixed checkpoint per world, cycling across temporal stages.
                        metrics = [objective(model, tok, w, w['checks'][i % len(w['checks'])],
                                             args.questions_per_state, args.seed, args.fact_weight)[0].item()
                                   for i, w in enumerate(validation)]
                    value = sum(metrics)/len(metrics)
                    record = dict(step=step, validation_ce=value, validation_worlds=len(validation))
                    log.write(compact(record)+'\n')
                    print(compact(record), flush=True)
                    if value < best:
                        best = value
                        checkpoint_save(args.output/'best.pt', model, meta, step, best)
                        dump(args.output/'checkpoint.json', {'step': step, 'validation_ce': best, 'sha256': digest(args.output/'best.pt')})
            checkpoint_save(args.output/'last.pt', model, meta, total_steps, value)
        dump(args.output/'completed.json', {'steps': total_steps, 'best_validation_ce': best})
    finally:
        model.close()


def parse_output(tok, tokens, ended):
    raw = tok.decode(tokens, skip_special_tokens=True)
    try:
        if not ended:
            raise ValueError('token limit reached')
        value = json.loads(raw)
        return value, raw, None
    except (ValueError, TypeError) as error:
        return None, raw, str(error)


def answer_equal(pred, target):
    # bool and integer are distinct JSON answer types.
    return type(pred) is type(target) and pred == target


def fact_counts(pred, gold):
    valid = (isinstance(pred, list) and all(isinstance(row, list) and len(row) == 4
             and all(isinstance(x, str) for x in row) for row in pred))
    g = {tuple(row) for row in gold}
    if not valid:
        return {'tp': 0, 'predicted': 0, 'gold': len(g), 'valid': False}
    p = {tuple(row) for row in pred}
    return {'tp': len(p & g), 'predicted': len(pred), 'gold': len(g), 'valid': True}


def summarize(records):
    groups = defaultdict(list)
    for r in records:
        groups[f'{r["condition"]}/{r["kind"]}'].append(r)
        if 'stage' in r:
            groups[f'{r["condition"]}/{r["stage"]}/{r["kind"]}'].append(r)
        if 'profile' in r:
            groups[f'{r["condition"]}/profile={r["profile"]}/{r["kind"]}'].append(r)
    report = {}
    for key, rows in groups.items():
        value = {'examples': len(rows), 'invalid': sum(r['error'] is not None for r in rows)}
        if rows[0]['kind'] == 'facts':
            tp = sum(r['counts']['tp'] for r in rows)
            pred = sum(r['counts']['predicted'] for r in rows)
            gold = sum(r['counts']['gold'] for r in rows)
            value.update(precision=tp/pred if pred else 0, recall=tp/gold if gold else 0,
                         f1=2*tp/(pred+gold) if pred+gold else 0)
        else:
            value['exact_match'] = sum(r['correct'] for r in rows)/len(rows)
        report[key] = value
    return report


def evaluate(args):
    if args.limit < 2 or args.max_new_tokens < 1 or args.questions_per_state < 0:
        raise ValueError('evaluation needs limit >= 2 for shuffled controls, positive generation limit')
    rows, manifest = load(args.data, args.split)
    rows = rows[:args.limit]
    if len(rows) < 2:
        raise ValueError('at least two worlds needed')
    cp = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if cp['format'] != FORMAT or cp['metadata']['model'] != MODEL or cp['metadata']['revision'] != REVISION:
        raise ValueError('incompatible checkpoint')
    if cp['metadata']['data'] != manifest:
        raise ValueError('checkpoint data manifest differs')
    cfg = Config(**cp['metadata']['config'])
    tok = tokenizer()
    check = preflight(tok, rows, args.max_length)
    if check['answer_target_max'] > args.max_new_tokens or (args.decode_facts and check['fact_target_max'] > args.fact_max_new_tokens):
        raise ValueError(f'Generation limit cannot fit some gold targets: {check}')
    if 'full_context' in args.conditions.split(',') and check['full_context_upper_bound']+args.max_new_tokens > args.max_length:
        raise ValueError(f'Full-context reference needs a larger --max-length; conservative preflight: {check}')
    args.output.mkdir(parents=True, exist_ok=False)
    dump(args.output/'run.json', {**metadata(args, manifest, cfg), 'checkpoint_sha256': digest(args.checkpoint)})
    model = load_system(args.device, cfg).eval()
    model.restore(cp['weights'])
    records, banks, forks = [], [], []
    start = time.monotonic()
    try:
        with torch.no_grad(), (args.output/'episodes.jsonl').open('w') as episodes:
            for world in rows:
                states = unroll(model, tok, world['episodes'])
                banks.append([states[c['after']-1].detach().cpu() for c in world['checks']])
                forks.append(unroll(model, tok, world['counterfactual']['episodes'])[-1].detach().cpu())
                for world_id, sources in [(world['id'], world['episodes']),
                                          (world['id']+':counterfactual', world['counterfactual']['episodes'])]:
                    for e in sources:
                        # Text/token archive is never passed to answer/decode memory reads.
                        episodes.write(compact({'world': world_id, 'id': e['id'], 'text': e['text'],
                                                'tokens': source_ids(tok, e)})+'\n')
        torch.save({'config': asdict(cfg), 'world_ids': [w['id'] for w in rows], 'states': banks,
                    'counterfactual_states': forks,
                    'after': [[c['after'] for c in w['checks']] for w in rows]}, args.output/'memory.pt')
        dump(args.output/'storage.json', {
            'semantic_bytes_per_world_state': cfg.slots*cfg.width*4,
            'semantic_snapshots_file_bytes': (args.output/'memory.pt').stat().st_size,
            'episodic_archive_file_bytes': (args.output/'episodes.jsonl').stat().st_size,
            'source_utf8_bytes': sum(len(e['text'].encode()) for w in rows
                                    for e in w['episodes']+w['counterfactual']['episodes']),
            'note': 'Archives include four checkpoints and counterfactual branches, not just live state. Parameter weights and dataset labels are separate.'})
        with (args.output/'predictions.jsonl').open('w', buffering=1) as stream:
            def run_question(world, label, condition, memory, q, kind='answer'):
                text = FACT_PROMPT if kind == 'facts' else ANSWER_PROMPT+q['question']
                if condition == 'full_context':
                    count = next(c['after'] for c in world['checks'] if c['label'] == label)
                    source = '\n'.join(f"Episode {e['id']}: {e['text']}" for e in world['episodes'][:count])
                    text = source+'\n\n'+text.replace('from memory only', 'from the episodes above')
                prefix = prompt(tok, text)
                maximum = args.fact_max_new_tokens if kind == 'facts' else args.max_new_tokens
                if len(prefix)+maximum > min(args.max_length, model.base.config.max_position_embeddings):
                    raise ValueError('generation context exceeds configured limit')
                tokens, ended = model.generate(memory, prefix, maximum, tok.eos_token_id, kind)
                pred, raw, error = parse_output(tok, tokens, ended)
                row = dict(world=world['id'], profile=world.get('profile', 'standard'), stage=label, condition=condition,
                           kind='facts' if kind == 'facts' else q['kind'], question=q.get('question'),
                           target=q['answer'], prediction=pred, raw=raw, error=error,
                           generated_tokens=len(tokens), elapsed_seconds=time.monotonic()-start)
                if kind == 'facts':
                    row['counts'] = fact_counts(pred, q['answer'])
                    if not row['counts']['valid'] and error is None:
                        row['error'] = 'invalid fact schema'
                else:
                    row['correct'] = error is None and answer_equal(pred, q['answer'])
                records.append(row)
                stream.write(compact(row)+'\n')
                print(compact({k: row[k] for k in ['world', 'stage', 'condition', 'kind', 'generated_tokens', 'elapsed_seconds']}), flush=True)
                dump(args.output/'summary.json', summarize(records))
            for i, world in enumerate(rows):
                for j, check in enumerate(world['checks']):
                    memory = banks[i][j].to(model.device)
                    for condition in args.conditions.split(','):
                        active = memory if condition == 'memory' else (torch.zeros_like(memory) if condition == 'null'
                                   else banks[(i+1) % len(banks)][j].to(model.device))
                        if condition in ('full_context', 'no_source'):
                            active = None
                        for q in selected_questions(world, check, args.questions_per_state, args.seed):
                            run_question(world, check['label'], condition, active, q)
                    if args.decode_facts:
                        run_question(world, check['label'], 'memory', memory,
                                     {'answer': check['facts']}, 'facts')
                changed = forks[i].to(model.device)
                q = {**world['counterfactual'], 'kind': 'counterfactual'}
                run_question(world, 'counterfactual', 'memory', changed, q)
        dump(args.output/'completed.json', {'worlds': len(rows), 'predictions': len(records)})
    finally:
        model.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for command in ('train', 'evaluate'):
        q = sub.add_parser(command)
        q.add_argument('--data', type=Path, required=True)
        q.add_argument('--output', type=Path, required=True)
        q.add_argument('--device', default='cuda')
        q.add_argument('--seed', type=int, default=42)
        q.add_argument('--max-length', type=int, default=4096)
        q.add_argument('--questions-per-state', type=int, default=2)
        if command == 'train':
            q.add_argument('--organization', choices=['recurrent', 'independent'], default='recurrent')
            q.add_argument('--slots', type=int, default=32)
            q.add_argument('--width', type=int, default=128)
            q.add_argument('--steps', type=int, default=None, help='Explicit step cap overrides --epochs (for smoke or deliberate budget changes)')
            q.add_argument('--epochs', type=int, default=4)
            q.add_argument('--val-every', type=int, default=500)
            q.add_argument('--val-worlds', type=int, default=32)
            q.add_argument('--lr', type=float, default=1e-4)
            q.add_argument('--fact-weight', type=float, default=1.)
            q.add_argument('--dry-run', action='store_true')
        else:
            q.add_argument('--checkpoint', type=Path, required=True)
            q.add_argument('--split', choices=['validation', 'test'], default='validation')
            q.add_argument('--limit', type=int, default=4)
            q.add_argument('--max-new-tokens', type=int, default=256)
            q.add_argument('--fact-max-new-tokens', type=int, default=1024)
            q.add_argument('--decode-facts', action='store_true')
            q.add_argument('--conditions', default='memory,null,shuffled,full_context,no_source')
    args = p.parse_args()
    if args.command == 'evaluate':
        conditions = args.conditions.split(',')
        if len(set(conditions)) != len(conditions) or not set(conditions) <= {'memory', 'null', 'shuffled', 'full_context', 'no_source'}:
            p.error('invalid or duplicate evaluation conditions')
    (train if args.command == 'train' else evaluate)(args)


if __name__ == '__main__':
    main()
