"""Score the leading option separately from compliance with letter-only output."""
import re

SCORING_VERSION = 'leading-option-v1'
_LEADING_OPTION = re.compile(r'^([ABCD])(?=$|[\s.)])')


def score_answer(prediction, target):
    if target not in ('A', 'B', 'C', 'D'):
        raise ValueError('Expected a single target option A-D')
    normalized = prediction.strip().upper()
    match = _LEADING_OPTION.match(normalized)
    choice = match.group(1) if match else None
    return dict(prediction=prediction, choice=choice, correct=choice == target,
                strict_correct=normalized == target, valid=normalized in ('A','B','C','D'))


def empty_counts():
    return dict(count=0, correct=0, strict_correct=0, invalid=0, unparsed=0)


def count_answer(totals, result):
    totals['count'] += 1
    totals['correct'] += result['correct']
    totals['strict_correct'] += result['strict_correct']
    totals['invalid'] += not result['valid']
    totals['unparsed'] += result['choice'] is None
