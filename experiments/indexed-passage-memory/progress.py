"""Fixed validation questions and full-split exact retrieval at review checkpoints."""
import json
from pathlib import Path
import random

import torch

from model import answer_loss, generate, retrieval_loss
from scoring import SCORING_VERSION, score_answer, empty_counts, count_answer


@torch.no_grad()
def review(model, tokenizer, data, output, step):
    settings = model.settings
    # Global source IDs: search all validation passages, not one training group.
    paragraphs, questions = [], []
    for group in data:
        offset = len(paragraphs)
        paragraphs.extend(group['paragraphs'])
        questions.extend(dict(q, owner=offset+q['paragraph']) for q in group['questions'])
    questions = sorted(questions, key=lambda q:q['id'])
    sample = random.Random(settings['seed']).sample(
        questions, min(settings['progress_questions'], len(questions)))
    if not sample:
        raise ValueError('No validation questions for progress review')
    conditions = ('retrieved', 'oracle', 'null', 'foreign', 'oracle_text')
    totals = {name:empty_counts() for name in conditions}
    retrieval = dict(hit_at_1=0, hit_at_k=0, loss=0.)
    rows = []
    oracle_ce = 0.
    was_training = model.training
    model.eval()
    try:
        content, keys, owners, _ = model.write(tokenizer, paragraphs)
        for q in sample:
            scores = model.scores(model.query(tokenizer, q['question']), keys)
            ranked = scores.topk(min(settings['top_k'], len(owners))).indices.tolist()
            positive = [i for i,o in enumerate(owners) if o == q['owner']]
            foreign = [i for i,o in enumerate(owners) if o != q['owner']]
            if len(foreign) < len(ranked):
                raise ValueError('Review requires enough foreign blocks for matched control')
            foreign = random.Random(f"{settings['seed']}:{q['id']}").sample(foreign, len(ranked))
            retrieval['hit_at_1'] += owners[ranked[0]] == q['owner']
            retrieval['hit_at_k'] += any(owners[i] == q['owner'] for i in ranked)
            retrieval['loss'] += float(retrieval_loss(scores, torch.tensor(positive, device=scores.device)))
            selections = dict(retrieved=ranked, oracle=positive, null=[], foreign=foreign, oracle_text=[])
            for name in conditions:
                indices = selections[name]
                memory = model.memory(content, sorted(indices)) if indices else None
                source = paragraphs[q['owner']] if name == 'oracle_text' else None
                if name == 'oracle':
                    oracle_ce += float(answer_loss(model, tokenizer, q['question'], q['answers'][0], memory))
                prediction = generate(model, tokenizer, q['question'], memory, source)
                result = score_answer(prediction, q['answers'][0])
                count_answer(totals[name], result)
                rows.append(dict(question_id=q['id'], condition=name, **result,
                    target=q['answers'][0], selected_records=indices,
                    read_vectors=len(indices)*settings['content_vectors']))
        report = dict(step=step, scoring_version=SCORING_VERSION, split='validation', scope='exact search over all validation passages',
            passages=len(paragraphs), records=len(owners), questions=len(sample),
            question_ids=[q['id'] for q in sample], metrics=totals, oracle_answer_ce=oracle_ce/len(sample),
            retrieval={key:value/len(sample) for key,value in retrieval.items()},
            retrieved_minus_null=(totals['retrieved']['correct']-totals['null']['correct'])/len(sample),
            retrieved_minus_foreign=(totals['retrieved']['correct']-totals['foreign']['correct'])/len(sample),
            complete=True)
        output = Path(output)
        previous_paths = sorted(p for p in output.glob('progress-*.json')
                                if int(p.stem.split('-')[1]) < step)
        if previous_paths:
            previous = json.loads(previous_paths[-1].read_text())
            if previous['question_ids'] != report['question_ids']:
                raise ValueError('Progress question sample changed; comparisons would be invalid')
            report['change_since_previous'] = dict(
                previous_step=previous['step'],
                oracle_answer_ce=report['oracle_answer_ce']-previous['oracle_answer_ce'],
                retrieval={k:report['retrieval'][k]-previous['retrieval'][k] for k in retrieval},
                correct_answers=({k:totals[k]['correct']-previous['metrics'][k]['correct'] for k in conditions}
                                 if previous.get('scoring_version') == SCORING_VERSION else None))
            if previous.get('scoring_version') != SCORING_VERSION:
                report['change_since_previous']['accuracy_comparison_note'] = (
                    'Scoring rules changed; do not compare answer counts until the older predictions are rescored.')
        predictions = output/f'progress-{step:06d}-predictions.jsonl'
        with predictions.open('w') as stream:
            for row in rows:
                stream.write(json.dumps(row)+'\n')
        # Publish the report last; its absence means review must be retried.
        temporary = output/f'progress-{step:06d}.tmp'
        temporary.write_text(json.dumps(report,indent=2)+'\n')
        temporary.replace(output/f'progress-{step:06d}.json')
        print(json.dumps(dict(event='progress_review', **report)),flush=True)
        return report
    finally:
        model.train(was_training)
