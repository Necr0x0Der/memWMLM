"""Prepare QuAIL into passage-disjoint groups; keep several questions per passage."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from statistics import mean
from fetch_data import REVISION
from paths import DEFAULT_RAW, DEFAULT_DATA

FORMAT = 'indexed-passage-quail-1'

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')

def read_source(path, minimum):
    docs, removed = {}, Counter()
    seen = set()
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if r['id'] in seen:
            raise ValueError('Duplicate question ID')
        seen.add(r['id'])
        cid = str(r['context_id'])
        doc = docs.setdefault(cid, dict(id=cid, text=r['context'], domain=r['domain'], questions=[]))
        if doc['text'] != r['context']:
            raise ValueError('Inconsistent context')
        # Exclude questions with no answer in the passage for this initial experiment.
        correct = int(r['correct_answer_id'])
        if len(r['answers']) != 4 or not 0 <= correct < 4:
            raise ValueError('Expected four choices')
        if r['question_type'].lower() == 'unanswerable' or r['answers'][correct].strip().lower() == 'not enough information':
            removed['unanswerable'] += 1
            continue
        if not r['question'].strip():
            raise ValueError('Empty question')
        question = r['question']+'\nOptions:\n'+'\n'.join(f'{chr(65+i)}. {s}' for i,s in enumerate(r['answers']))
        doc['questions'].append(dict(id=str(r['id']), question=question,
            question_text=r['question'], options=r['answers'], answers=[chr(65+correct)],
            answer_text=r['answers'][correct], question_type=r['question_type']))
    # Some source IDs refer to the same passage. Merge before splitting so
    # their different questions cannot leak across train and validation.
    unique = {}
    for d in docs.values():
        normalized = ' '.join(d['text'].split())
        if normalized in unique:
            unique[normalized]['questions'].extend(d['questions'])
            removed['merged_duplicate_passages'] += 1
        else:
            unique[normalized] = d
    keep = [d for d in unique.values() if len(d['questions']) >= minimum]
    removed['passages_below_minimum'] = len(unique)-len(keep)
    return keep, dict(removed)

def grouped(docs, split, size, seed, holdout):
    rng = random.Random(seed)
    docs = sorted(docs, key=lambda x:x['id'])
    rng.shuffle(docs)
    out = []
    for start in range(0,len(docs),size):
        batch = docs[start:start+size]
        row = dict(id=f'{split}-{start//size:05d}', passage_ids=[d['id'] for d in batch],
                   paragraphs=[d['text'] for d in batch], questions=[], probe_questions=[])
        for i,d in enumerate(batch):
            qs = list(d['questions'])
            rng.shuffle(qs)
            # Held-out questions on known train passages; excluded from all training losses.
            n = max(1, round(len(qs)*holdout)) if split == 'train' and holdout else 0
            for j,q in enumerate(qs):
                dest = 'probe_questions' if j<n else 'questions'
                row[dest].append(dict(q, paragraph=i))
        out.append(row)
    return out

def prepare(raw, output, size=8, seed=42, minimum=5, validation_fraction=.1, holdout=.2):
    if output.exists():
        raise FileExistsError(output)
    if size < 2 or minimum < 2 or not 0 < validation_fraction < 1 or not 0 <= holdout < .5:
        raise ValueError('Invalid data settings')
    train, train_removed = read_source(raw/'train.jsonl',minimum)
    test, test_removed = read_source(raw/'dev.jsonl',minimum)
    random.Random(seed).shuffle(train)
    n = max(1,round(len(train)*validation_fraction))
    splits = dict(train=train[n:],validation=train[:n],test=test)
    seen_text, seen_ids = set(),set()
    for docs in splits.values():
        for d in docs:
            normalized = ' '.join(d['text'].split())
            if normalized in seen_text or d['id'] in seen_ids:
                raise ValueError('Duplicate or overlapping passage')
            seen_text.add(normalized);seen_ids.add(d['id'])
    output.mkdir(parents=True)
    manifest = dict(format=FORMAT,seed=seed,source='QuAIL v1.3',source_revision=REVISION,
        sources={s:digest(raw/s) for s in ('train.jsonl','dev.jsonl')},
        splits='Official train split by passage into train/validation; official dev is local test.',
        paragraphs_per_group=size,question_holdout_fraction=holdout,outputs={},
        removed=dict(official_train=train_removed,official_dev=test_removed))
    for split,docs in splits.items():
        if not docs:
            raise ValueError('Empty split')
        rows = grouped(docs,split,size,seed,holdout)
        path=output/(split+'.jsonl')
        path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
        counts=[len(d['questions']) for d in docs]
        questions=Counter(q['question_text'].strip().lower() for d in docs for q in d['questions'])
        manifest['outputs'][split]=dict(sha256=digest(path),groups=len(rows),passages=len(docs),
            questions=sum(len(r['questions']) for r in rows),
            probe_questions=sum(len(r['probe_questions']) for r in rows),
            questions_per_passage=dict(min=min(counts),mean=mean(counts),max=max(counts)),
            repeated_question_texts=sum(v>1 for v in questions.values()),
            question_types=dict(Counter(q['question_type'] for d in docs for q in d['questions'])))
    dump(output/'manifest.json',manifest)
    return manifest

def read_split(directory, split):
    directory=Path(directory)
    manifest=json.loads((directory/'manifest.json').read_text())
    path=directory/(split+'.jsonl')
    if manifest['format'] != FORMAT or digest(path)!=manifest['outputs'][split]['sha256']:
        raise ValueError('Incompatible/corrupt dataset')
    return [json.loads(l) for l in path.read_text().splitlines()]

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=DEFAULT_RAW)
    p.add_argument('--output',type=Path,default=DEFAULT_DATA)
    p.add_argument('--paragraphs-per-group',type=int,default=8)
    p.add_argument('--min-questions',type=int,default=5)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    print(json.dumps(prepare(a.raw,a.output,a.paragraphs_per_group,a.seed,a.min_questions),indent=2))
