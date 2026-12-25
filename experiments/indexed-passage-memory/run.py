"""Train indexed passage memory on multiple questions per QuAIL passage."""
import argparse
import json
from pathlib import Path
import random
import subprocess

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from model import PassageMemory, answer_loss, retrieval_loss
from prepare import digest, read_split
from paths import DEFAULT_DATA
from progress import review
from scoring import SCORING_VERSION
from early_stopping import DEFAULTS as EARLY_STOP_DEFAULTS, decide


def load_model(config, device):
    options = {'use_kernels': False} if hasattr(transformers.PreTrainedModel, 'set_use_kernels') else {}
    dtype_key = 'dtype' if int(transformers.__version__.split('.')[0]) >= 5 else 'torch_dtype'
    dtype = torch.float32 if device == 'cpu' else getattr(torch, config['dtype'])
    qwen = AutoModelForCausalLM.from_pretrained(config['model'], revision=config['revision'],
        local_files_only=True, attn_implementation='sdpa', **options, **{dtype_key:dtype}).to(device)
    tokenizer = AutoTokenizer.from_pretrained(config['model'], revision=config['revision'], local_files_only=True)
    return PassageMemory(qwen, config), tokenizer


def save(path, payload):
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def validate(config):
    for key in ['content_vectors', 'content_width', 'key_width', 'reader_heads',
                'block_tokens', 'top_k', 'steps', 'validation_every', 'validation_questions',
                'max_new_tokens', 'questions_per_step', 'retrieval_temperature', 'learning_rate',
                'hnsw_m', 'ef_construction', 'ef_search', 'index_threads',
                'progress_every', 'progress_questions']:
        if config[key] <= 0:
            raise ValueError(f'{key} must be positive')
    if config.get('early_stopping_patience', 3) < 1:
        raise ValueError('early_stopping_patience must be positive')
    for key in ('early_stopping_loss_relative_delta', 'early_stopping_score_delta'):
        if not 0 <= config.get(key, 0.01) < 1:
            raise ValueError(f'{key} must be in [0, 1)')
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
    return dict(config=config, scoring_version=SCORING_VERSION, manifest_sha256=digest(args.data_dir / 'manifest.json'), git_commit=commit,
        torch_version=str(torch.__version__), source_hashes={name: digest(Path(__file__).with_name(name))
        for name in ['run.py', 'model.py', 'prepare.py', 'index.py', 'bank.py', 'paths.py', 'progress.py', 'scoring.py', 'early_stopping.py']})


def progress_decision(output, step, config):
    state = decide(output, step, config)
    event = ('completed' if step >= config['steps'] else
             'early_stopped' if state['stop'] else 'continuing')
    status = dict(event=event, step=step, budget=config['steps'], early_stopping=state)
    temporary = output/'training-status.tmp'
    temporary.write_text(json.dumps(status, indent=2)+'\n')
    temporary.replace(output/'training-status.json')
    print(json.dumps(status), flush=True)
    return event != 'continuing'


def train(args):
    checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False) if args.resume else None
    config = checkpoint['config'] if checkpoint else json.loads(args.config.read_text())
    config.setdefault('progress_every', 1000)
    config.setdefault('progress_questions', 128)
    for key, value in EARLY_STOP_DEFAULTS.items():
        config.setdefault(key, value)
    validate(config)
    if checkpoint:
        if checkpoint.get('format') != 'indexed-passage-memory-3':
            raise ValueError('Incompatible checkpoint')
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
    meta['format'] = 'indexed-passage-memory-3'
    meta['validation_pairs'] = [[heldout[i]['id'], heldout[i]['questions'][j]['id']] for i, j in validation_pairs]
    meta['trainable_parameters'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    name = f'resume-{step}.json' if checkpoint else 'run.json'
    (args.output / name).write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps(dict(event='initialized', training_questions=len(pairs), **meta)), flush=True)
    model.train()
    # Rebuild the stopping decision from saved reviews, including legacy paused
    # runs. Retry an interrupted review before performing another optimizer step.
    if checkpoint:
        try:
            if checkpoint.get('review_due') and not (args.output / f'progress-{step:06d}.json').exists():
                review(model, tokenizer, heldout, args.output, step)
            if progress_decision(args.output, step, config):
                model.close()
                return
        except BaseException:
            model.close()
            raise
    with (args.output / 'train.jsonl').open('a') as log:
        for step in range(step + 1, config['steps'] + 1):
            i, j = random.choice(pairs)
            group, question = data[i], data[i]['questions'][j]
            same_passage = [q for q in group['questions'] if q['paragraph'] == question['paragraph']]
            questions = random.sample(same_passage, min(config['questions_per_step'], len(same_passage)))
            optimizer.zero_grad(set_to_none=True)
            # One question-blind write is shared by several independent questions.
            content, keys, owners, _ = model.write(tokenizer, group['paragraphs'])
            reading_losses, search_losses, scopes = [], [], []
            for question in questions:
                scores = model.scores(model.query(tokenizer, question['question']), keys)
                positive = positives(owners, question, model.device)
                use_oracle = step <= config['oracle_warmup_steps'] or random.random() < config['oracle_training_probability']
                if use_oracle:
                    # Include target paragraph and hard distractors. Never mix values before attention.
                    candidates = selected_indices(scores.detach(), config['top_k']).tolist()
                    chosen = sorted(set(positive.tolist()+candidates))
                else:
                    chosen = selected_indices(scores, config['top_k'])
                reading_losses.append(answer_loss(model, tokenizer, question['question'],
                    question['answers'][0], model.memory(content, chosen)))
                search_losses.append(retrieval_loss(scores, positive))
                scopes.append(use_oracle)
            reading_loss = torch.stack(reading_losses).mean()
            search_loss = torch.stack(search_losses).mean()
            loss = reading_loss + config['retrieval_weight'] * search_loss
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1., error_if_nonfinite=True)
            optimizer.step()
            row = dict(step=step, answer_loss=reading_loss.item(), retrieval_loss=search_loss.item(),
                       oracle_fraction=sum(scopes)/len(scopes), questions=len(questions), gradient_norm=float(norm))
            review_due = step % config['progress_every'] == 0 or step == config['steps']
            if step % config['validation_every'] == 0 or review_due:
                metrics = validation(model, tokenizer, heldout, validation_pairs)
                if not all(torch.isfinite(torch.tensor(v)) for v in metrics.values()):
                    raise FloatingPointError('Non-finite validation metrics')
                row['validation'] = metrics
                improved = metrics['selection_loss'] < best
                best = min(best, metrics['selection_loss'])
                payload = dict(meta, step=step, review_due=review_due, best_validation_loss=best, output=str(args.output.resolve()),
                    model_state=model.trainable_state_dict(), optimizer_state=optimizer.state_dict(),
                    python_rng=random.getstate(), torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if args.device.startswith('cuda') else None)
                if review_due:
                    milestone = args.output / f'step-{step:06d}.pt'
                    if milestone.exists():
                        raise FileExistsError(f'Preserving existing checkpoint: {milestone}')
                    save(milestone, payload)
                save(args.output / 'last.pt', payload)
                if improved:
                    save(args.output / 'best.pt', payload)
            log.write(json.dumps(row) + '\n')
            log.flush()
            print(json.dumps(row), flush=True)
            if review_due:
                try:
                    review(model, tokenizer, heldout, args.output, step)
                    if progress_decision(args.output, step, config):
                        model.close()
                        return
                except BaseException:
                    model.close()
                    raise

    model.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('qwen3-1.7b.json'))
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        parser.error('CUDA unavailable')
    train(args)


if __name__ == '__main__':
    main()
