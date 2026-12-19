"""Deterministic bounded-world streams, state labels and multi-entity questions.

This is generated supervision, not a natural-language benchmark. Gold state,
operations and support IDs are never writer inputs.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import random

SCHEMA = 'recurrent-worlds-1'
RELATIONS = ['works_for', 'lives_in', 'headquarters', 'director']
PEOPLE = {
    'train': ['Anna', 'Boris', 'Clara', 'David', 'Emma', 'Farid', 'Grace', 'Hugo'],
    'validation': ['Iris', 'Jonas', 'Kira', 'Leon', 'Maya', 'Noah', 'Olga', 'Pavel'],
    'test': ['Quinn', 'Rosa', 'Samir', 'Tara', 'Uma', 'Vera', 'Wendy', 'Yuri'],
}
COMPANIES = {'train': ['Aster', 'Birch', 'Cedar'],
             'validation': ['Dahlia', 'Elm', 'Fir'], 'test': ['Grove', 'Hazel', 'Ivy']}
CITIES = {'train': ['Paris', 'Rome', 'Oslo'], 'validation': ['Lima', 'Kyoto', 'Riga'],
          'test': ['Bern', 'Perth', 'Dakar']}


def compact(x):
    return json.dumps(x, ensure_ascii=False, separators=(',', ':'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def clauses(subject, relation, value, variant):
    choices = {
        'works_for': [f'{subject} now works for {value}.', f'{value} is now the employer of {subject}.'],
        'lives_in': [f'{subject} now lives in {value}.', f'{subject} currently resides in {value}.'],
        'headquarters': [f'{subject} now has its headquarters in {value}.', f'The headquarters of {subject} are now in {value}.'],
        'director': [f'{subject} now has {value} as its director.', f'{value} is now the director of {subject}.'],
    }
    return choices[relation][variant]


def facts(state):
    return [[s, r, value, episode] for (s, r), (value, episode) in sorted(state.items())]


def questions(state, people, companies, cities, rng, previous=None):
    """Questions are independent of answers; empty result lists are legitimate."""
    out = []
    value = lambda s, r: state[s, r][0]
    def add(kind, text, answer, keys, **extra):
        out.append(dict(kind=kind, question=text, answer=answer,
                        support=sorted({state[k][1] for k in keys}), **extra))
    group = sorted(rng.sample(people, rng.randint(2, len(people))))
    firms = sorted(rng.sample(companies, rng.randint(2, len(companies))))
    city = rng.choice(cities)
    add('group_employers', f'Which of {", ".join(group)} currently work for any of {", ".join(firms)}?',
        [p for p in group if value(p, 'works_for') in firms], [(p, 'works_for') for p in group])
    add('group_intersection', f'Which of {", ".join(group)} both live in {city} and work for any of {", ".join(firms)}?',
        [p for p in group if value(p, 'works_for') in firms and value(p, 'lives_in') == city],
        [(p, r) for p in group for r in ['works_for', 'lives_in']])
    add('company_city_chain', f'Which of {", ".join(group)} live in the city where their current employer has its headquarters?',
        [p for p in group if value(p, 'lives_in') == value(value(p, 'works_for'), 'headquarters')],
        [(p, r) for p in group for r in ['works_for', 'lives_in']] + [(c, 'headquarters') for c in companies])
    add('company_directors', f'Who are the current directors of {", ".join(firms)}? Return distinct names.',
        sorted({value(c, 'director') for c in firms}), [(c, 'director') for c in firms])
    add('count', f'How many of {", ".join(group)} work for any of {", ".join(firms)}?',
        sum(value(p, 'works_for') in firms for p in group), [(p, 'works_for') for p in group])
    add('same_employer', f'Do all of {", ".join(group)} currently have the same employer?',
        len({value(p, 'works_for') for p in group}) == 1, [(p, 'works_for') for p in group])
    if previous:
        subject, old, episode = previous
        out.append(dict(kind='previous_employer', question=f'Who employed {subject} immediately before the most recent employer change?',
                        answer=old, support=[episode]))
    return out


def make_world(split, index, seed):
    rng = random.Random(seed)
    people = sorted(rng.sample(PEOPLE[split], rng.randint(4, 6 if split != 'test' else 8)))
    companies, cities = COMPANIES[split], CITIES[split]
    world = {'id': f'{split}-{index:05d}', 'episodes': [], 'checks': []}
    state = {}
    def commit(operations, kind, repeat=False):
        eid = f'e{len(world["episodes"])}'
        text = ' '.join(clauses(s, r, v, rng.randrange(2)) for s, r, v in operations)
        world['episodes'].append({'id': eid, 'text': text, 'kind': kind,
                                  'operations': [list(op) for op in operations]})
        for s, r, v in operations:
            # Repeated confirmation preserves the original establishing source.
            if (s, r) not in state or state[s, r][0] != v:
                state[s, r] = (v, eid)
        return eid
    def check(label, previous=None, probes=None):
        world['checks'].append({'after': len(world['episodes']), 'label': label,
                                'facts': facts(state),
                                'questions': questions(state, people, companies, cities, rng, previous),
                                'probes': probes or []})
    for c in companies:
        commit([(c, 'headquarters', rng.choice(cities)), (c, 'director', rng.choice(people))], 'initial')
    for start in range(0, len(people), 2):
        commit([(p, r, rng.choice(companies if r == 'works_for' else cities))
                for p in people[start:start+2] for r in ['works_for', 'lives_in']], 'initial')
    check('initial')
    initial = copy.deepcopy(state)
    for _ in range(3):
        keys = rng.sample(sorted(state), 3)
        commit([(s, r, state[s, r][0]) for s, r in keys], 'repeat', repeat=True)
    check('repeated')
    world['checks'][1]['questions'] = copy.deepcopy(world['checks'][0]['questions'])
    person = rng.choice(people)
    old, old_episode = state[person, 'works_for']
    new = rng.choice([c for c in companies if c != old])
    update_episode = commit([(person, 'works_for', new)], 'update')
    probes = [{'kind': 'changed', 'question': f'Who currently employs {person}?', 'answer': new, 'support': [update_episode]},
              {'kind': 'untouched', 'question': f'Where does {person} currently live?',
               'answer': state[person, 'lives_in'][0], 'support': [state[person, 'lives_in'][1]]}]
    check('updated', (person, old, old_episode), probes)
    before_probe = {**probes[0], 'kind': 'update_target_before', 'answer': old, 'support': [old_episode]}
    for earlier in world['checks'][:2]:
        earlier['probes'] = [copy.deepcopy(before_probe), copy.deepcopy(probes[1])]
    c = rng.choice(companies)
    director = rng.choice([p for p in people if p != state[c, 'director'][0]])
    commit([(c, 'director', director)], 'update')
    check('final', (person, old, old_episode), copy.deepcopy(probes))
    # Counterfactual pair: identical prefix and question, different last fact.
    fork = copy.deepcopy(world['episodes'][:world['checks'][2]['after']])
    alternative = next(c for c in companies if c not in [old, new])
    fork[-1]['text'] = clauses(person, 'works_for', alternative, 0)
    fork[-1]['operations'] = [[person, 'works_for', alternative]]
    world['counterfactual'] = {'episodes': fork, 'question': probes[0]['question'], 'answer': alternative}
    assert facts(initial) == world['checks'][1]['facts']
    return world


def verify_world(world):
    state, snapshots = {}, {}
    for episode in world['episodes']:
        for s, r, v in episode['operations']:
            if (s, r) not in state or state[s, r][0] != v:
                state[s, r] = (v, episode['id'])
        snapshots[len(snapshots)+1] = facts(state)
    for check in world['checks']:
        assert check['facts'] == snapshots[check['after']]
        visible = {e['id'] for e in world['episodes'][:check['after']]}
        assert all(set(q['support']) <= visible for q in check['questions'] + check['probes'])


def prepare(output, train=128, validation=24, test=24, seed=42):
    if min(train, validation, test) < 1:
        raise ValueError('all split sizes must be positive')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {'schema': SCHEMA, 'seed': seed, 'files': {}, 'generator_sha256': digest(__file__),
                'limitations': 'Synthetic closed ontology; explicit single-valued updates; no ambiguity, negation or natural-data quality claim.'}
    for offset, (split, size) in enumerate([('train', train), ('validation', validation), ('test', test)]):
        rows = [make_world(split, i, seed + offset*1000000+i) for i in range(size)]
        for row in rows:
            verify_world(row)
        path = output / f'{split}.jsonl'
        path.write_text(''.join(compact(row)+'\n' for row in rows))
        manifest['files'][split] = {'worlds': size, 'sha256': digest(path)}
    dump(output / 'manifest.json', manifest)
    return manifest


def load(data, split):
    data = Path(data)
    manifest = json.loads((data/'manifest.json').read_text())
    if manifest['schema'] != SCHEMA:
        raise ValueError('incompatible data')
    path = data/f'{split}.jsonl'
    if digest(path) != manifest['files'][split]['sha256']:
        raise ValueError('data hash mismatch')
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != manifest['files'][split]['worlds']:
        raise ValueError('world count mismatch')
    return rows, manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    for name, default in [('train', 128), ('validation', 24), ('test', 24), ('seed', 42)]:
        p.add_argument('--'+name, type=int, default=default)
    print(json.dumps(prepare(**vars(p.parse_args())), indent=2))
