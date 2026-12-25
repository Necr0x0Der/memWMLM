"""Conservative plateau detection from saved, comparable validation reviews."""
import json
import math
from pathlib import Path

DEFAULTS = dict(early_stopping_patience=3, early_stopping_loss_relative_delta=0.01,
                early_stopping_score_delta=0.01)


def decide(directory, step, config):
    best, bad, improved, signature = {}, 0, [], None
    baseline_step = last_step = None
    for path in sorted(Path(directory).glob('progress-*.json')):
        report_step = int(path.stem.split('-')[1])
        if report_step > step:
            continue
        r = json.loads(path.read_text())
        if not r.get('complete') or r['step'] != report_step:
            raise ValueError(f'Incomplete/inconsistent review: {path}')
        current_signature = (r.get('scoring_version'), tuple(r['question_ids']))
        if signature != current_signature:
            # Never mistake a new sample or scoring rule for learning progress.
            best, bad = {}, 0
            baseline_step = report_step
            signature = current_signature
        n = r['questions']
        values = dict(retrieval_loss=r['retrieval']['loss'], oracle_answer_ce=r['oracle_answer_ce'],
            hit_at_1=r['retrieval']['hit_at_1'], hit_at_k=r['retrieval']['hit_at_k'],
            oracle_accuracy=r['metrics']['oracle']['correct']/n,
            retrieved_accuracy=r['metrics']['retrieved']['correct']/n,
            retrieved_minus_null=r['retrieved_minus_null'],
            retrieved_minus_foreign=r['retrieved_minus_foreign'])
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError(f'Non-finite review metrics: {path}')
        improved = []
        for name, value in values.items():
            if name not in best:
                improved.append(name)
            elif name in ('retrieval_loss', 'oracle_answer_ce'):
                threshold = max(abs(best[name]), 1e-12)*config['early_stopping_loss_relative_delta']
                if best[name]-value > 0 and best[name]-value >= threshold:
                    improved.append(name)
            elif value-best[name] > 0 and value-best[name] >= config['early_stopping_score_delta']:
                improved.append(name)
        for name in improved:
            best[name] = values[name]
        bad = 0 if improved else bad+1
        last_step = report_step
    return dict(stop=bad >= config['early_stopping_patience'], reviews_without_improvement=bad,
        patience=config['early_stopping_patience'], baseline_step=baseline_step,
        last_review_step=last_step, improved_metrics=improved, best_metrics=best,
        loss_relative_delta=config['early_stopping_loss_relative_delta'],
        score_delta=config['early_stopping_score_delta'])
