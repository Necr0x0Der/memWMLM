"""Fixed training-set oracle diagnostic. Does not measure generalization.

Free vectors are deliberately optimized against gold answers. Both arms start
from identical writer-produced values and fresh, identically seeded readers.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import torch

from memory_model import Config, Memory, ANSWER_PROMPT, load_system, tokenizer, prompt, source_ids
from run import (unroll, encoded_target, oracle_record, read_condition, generate_row,
                 metadata, summarize, preflight)
from worlds import load, dump, compact


def learnable_memory(model, tok, world, seed_memory, book, free_values):
    if free_values is not None:
        return Memory(seed_memory.keys, seed_memory.addresses, free_values)
    memory = model.initial()
    for episode in world['episodes'][:world['checks'][0]['after']]:
        memory = model.write(memory, source_ids(tok, episode), book.specifications(tok, episode))
    return memory


def train(args):
    torch.manual_seed(args.seed)
    rows, manifest = load(args.data, 'train')
    if not 0 <= args.world < len(rows):
        raise ValueError('world index out of range')
    world = rows[args.world]
    questions = [q for q in world['checks'][0]['questions'] if q['kind'].startswith('direct_')]
    if not questions:
        raise ValueError('no direct questions')
    cfg = Config(layers=tuple(args.layers), reader_key='address', reader_value='concat_mlp')
    tok = tokenizer()
    report = preflight(tok, [world], args.max_length, direct_only=True)
    if report['target'] > args.max_new_tokens:
        raise ValueError('generation token limit is too small')
    args.output.mkdir(parents=True, exist_ok=False)
    meta = metadata(args, manifest, cfg)
    dump(args.output/'run.json', meta)
    dump(args.output/'preflight.json', report)
    dump(args.output/'questions.json', questions)
    model = load_system(args.device, cfg)
    try:
        with torch.no_grad():
            states, book = unroll(model, tok, world['episodes'][:world['checks'][0]['after']])
            initial = states[-1].detach()
        del states
        free = torch.nn.Parameter(initial.values.clone()) if args.values == 'free' else None
        if free is not None:
            model.writer.requires_grad_(False)
        params = [p for p in model.parameters() if p.requires_grad] + ([free] if free is not None else [])
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0)
        with (args.output/'metrics.jsonl').open('w', buffering=1) as log:
            for step in range(args.steps+1):
                if step:
                    model.train()
                    optimizer.zero_grad(set_to_none=True)
                    memory = learnable_memory(model, tok, world, initial, book, free)
                    loss = torch.stack([model.loss(oracle_record(memory, book, q),
                        prompt(tok, ANSWER_PROMPT+q['question']), encoded_target(tok, q['answer']))
                        for q in questions]).mean()
                    if not torch.isfinite(loss):
                        raise ValueError('nonfinite loss')
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                    optimizer.step()
                    row = dict(step=step, answer_ce=float(loss.detach()), grad_norm=float(norm))
                    log.write(compact(row)+'\n')
                    print(compact(row), flush=True)
                if step % args.eval_every == 0 or step == args.steps:
                    model.eval()
                    predictions, diagnostics = [], []
                    with torch.no_grad():
                        memory = learnable_memory(model, tok, world, initial, book, free)
                        for q in questions:
                            for condition in ('oracle', 'oracle_null', 'oracle_shuffled'):
                                active = read_condition(memory, book, q, condition, args.seed)
                                predictions.append(dict(kind=q['kind'], condition=condition,
                                    **generate_row(model, tok, active, q, args.max_new_tokens, args.max_length)))
                                diagnostics.append(dict(question=q['question'], condition=condition,
                                    **model.diagnose(active, prompt(tok, ANSWER_PROMPT+q['question']),
                                                     encoded_target(tok, q['answer']), active.keys[0])))
                        dump(args.output/f'evaluation-{step}.json', dict(step=step, in_sample=True,
                            summary=summarize(predictions), predictions=predictions, diagnostics=diagnostics))
                    print(compact(dict(step=step, in_sample=True, summary=summarize(predictions))), flush=True)
            # Separate diagnostic format: never accepted as a Stage-A model checkpoint.
            torch.save(dict(format='stage-a-capacity-diagnostic-1', metadata=meta,
                            weights=model.weights(), memory_keys=memory.keys,
                            addresses=memory.addresses.cpu(), values=memory.values.detach().cpu()),
                       args.output/'last.pt')
            dump(args.output/'completed.json', dict(steps=args.steps, questions=len(questions),
                in_sample=True, values=args.values, config=asdict(cfg)))
    finally:
        model.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--values', choices=['free', 'writer'], required=True)
    p.add_argument('--layers', type=int, nargs='+', default=[0, 1, 2, 3])
    p.add_argument('--world', type=int, default=0)
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--eval-every', type=int, default=50)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda')
    p.add_argument('--max-length', type=int, default=4096)
    p.add_argument('--max-new-tokens', type=int, default=64)
    args = p.parse_args()
    if min(args.steps, args.eval_every, args.max_length, args.max_new_tokens) < 1 or args.lr <= 0:
        p.error('steps, eval-every, token limits and lr must be positive')
    train(args)
