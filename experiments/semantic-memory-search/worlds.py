"""Bounded-world streams with audited state, history and multi-entity QA labels.

Synthetic supervision, not a natural-language benchmark. The writer receives
only episode ID/text; query specifications and state labels are audit metadata.
"""
import argparse
from collections import Counter
import copy
import hashlib
from itertools import permutations
import json
from pathlib import Path
import random
import tempfile

SCHEMA = 'recurrent-worlds-2'
RELATIONS = ['works_for', 'lives_in', 'headquarters', 'director']
PEOPLE = {
    'train': 'Anna Boris Clara David Emma Farid Grace Hugo Alice Ben Chloe Daniel Eva Felix George Henry Ada Bruno Carmen Diego Elena Frank Greta Hector'.split(),
    'validation': 'Iris Jonas Kira Leon Maya Noah Olga Pavel Irene James Kelly Louis Maria Nathan Oscar Peter Ingrid Jacob Karen Liam Monica Neil Owen Philip'.split(),
    'test': 'Quinn Rosa Samir Tara Uma Vera Wendy Yuri Quentin Rachel Simon Teresa Usha Victor William Yara Quincy Ruby Stefan Tina Ursula Vincent Walter Yasmin'.split(),
}
COMPANIES = {'train': 'Aster Birch Cedar Acorn Ash Aspen Alder Beech'.split(),
             'validation': 'Dahlia Elm Fir Daisy Fern Flax Dune Drift'.split(),
             'test': 'Grove Hazel Ivy Holly Iriswood Juniper Jasmine Laurel'.split()}
CITIES = {'train': 'Paris Rome Oslo Boston Leeds Lyon Milan York'.split(),
          'validation': 'Lima Kyoto Riga Berlin Dublin Prague Seoul Tokyo'.split(),
          'test': 'Bern Perth Dakar Madrid Lisbon Cairo Delhi Nairobi'.split()}
HELD_OUT_ORDERS = {('works_for', 'headquarters', 'lives_in', 'director'),
                   ('director', 'lives_in', 'headquarters', 'works_for')}
PROFILES = ('standard', 'new_order', 'long_history', 'new_wording')
CLAUSES = {
    'works_for': ['{s} now works for {v}.', '{v} is now the employer of {s}.',
                  'The current employer of {s} is {v}.', '{s} is currently employed by {v}.',
                  'As of this report, {s} has a job at {v}.'],
    'lives_in': ['{s} now lives in {v}.', '{s} currently resides in {v}.',
                'The current home city of {s} is {v}.', '{s} has their home in {v}.',
                'As of this report, {s} is a resident of {v}.'],
    'headquarters': ['{s} now has its headquarters in {v}.', 'The headquarters of {s} are now in {v}.',
                     '{s} currently has its main office in {v}.', 'The current headquarters city of {s} is {v}.',
                     'As of this report, {s} is headquartered in {v}.'],
    'director': ['{s} now has {v} as its director.', '{v} is now the director of {s}.',
                 'The current director of {s} is {v}.', '{s} is currently directed by {v}.',
                 'As of this report, {v} holds the director position at {s}.'],
}
QUESTION_TEMPLATES = {
    'group_employers': ['Which of {people} currently work for any of {companies}?',
                       'List the people among {people} whose current employer is one of {companies}.',
                       'Considering {people}, who has a job at one of these companies: {companies}?'],
    'group_intersection': ['Which of {people} both live in {city} and work for any of {companies}?',
                          'List the people among {people} whose home is in {city} and whose employer is one of {companies}.',
                          'Among {people}, identify residents of {city} employed by any of {companies}.'],
    'company_city_chain': ['Which of {people} live in the city where their current employer has its headquarters?',
                          'List the people among {people} whose home city equals their employer headquarters city.',
                          'Among {people}, who resides where the main office of their employer is located?'],
    'company_directors': ['Who are the current directors of {companies}? Return distinct names.',
                         'List the distinct people currently directing these companies: {companies}.',
                         'Who holds the director positions at {companies}? Give each person once.'],
    'count': ['How many of {people} work for any of {companies}?',
              'Count the people among {people} whose employer is one of {companies}.',
              'What is the number of people in {people} employed by any of {companies}?'],
    'same_employer': ['Do all of {people} currently have the same employer?',
                      'Is the current employer identical for everyone in this group: {people}?',
                      'Are {people} all employed by one and the same company?'],
    'director_city_chain': ['Which of {companies} have a director who lives in {city}?',
                            'List the companies among {companies} whose current director resides in {city}.',
                            'Among {companies}, which are directed by a resident of {city}?'],
    'coworker_pairs': ['Which pairs among {people} currently share an employer? Return a sorted list of sorted name pairs.',
                       'List every pair of coworkers among {people}. Sort names inside each pair and sort the pairs.',
                       'Among {people}, find all two-person combinations employed by the same company; sort each pair and the list.'],
}
CURRENT_QUESTIONS = {'works_for': 'Who currently employs {s}?', 'lives_in': 'Where does {s} currently live?',
                     'headquarters': 'Where are the current headquarters of {s}?', 'director': 'Who currently directs {s}?'}


def compact(x):
    return json.dumps(x, ensure_ascii=False, separators=(',', ':'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def clauses(subject, relation, value, variant):
    return CLAUSES[relation][variant].format(s=subject, v=value)


def facts(state):
    return [[s, r, value, episode] for (s, r), (value, episode) in sorted(state.items())]


def answer_query(state, previous, query):
    """Symbolic label oracle. Never called by the neural writer or reader."""
    kind = query['kind']
    people, companies = query.get('people', []), query.get('companies', [])
    value = lambda s, r: state[s, r][0]
    keys = []
    if kind in ('current', 'previous'):
        key = (query['subject'], query['relation'])
        table = previous if kind == 'previous' else state
        v, episode = table[key]
        # The current establishment also identifies which change 'previous' refers to.
        support = {episode, state[key][1]} if kind == 'previous' else {episode}
        return v, sorted(support)
    if kind in ('group_employers', 'count', 'group_intersection', 'same_employer', 'coworker_pairs'):
        keys += [(p, 'works_for') for p in people]
        chosen = [p for p in people if value(p, 'works_for') in companies]
        if kind == 'group_employers':
            answer = chosen
        elif kind == 'count':
            answer = len(chosen)
        elif kind == 'group_intersection':
            keys += [(p, 'lives_in') for p in people]
            answer = [p for p in chosen if value(p, 'lives_in') == query['city']]
        elif kind == 'same_employer':
            answer = len({value(p, 'works_for') for p in people}) == 1
        else:
            answer = [[a, b] for i, a in enumerate(people) for b in people[i+1:]
                      if value(a, 'works_for') == value(b, 'works_for')]
    elif kind == 'company_city_chain':
        keys += [(p, r) for p in people for r in ['works_for', 'lives_in']]
        keys += [(value(p, 'works_for'), 'headquarters') for p in people]
        answer = [p for p in people if value(p, 'lives_in') == value(value(p, 'works_for'), 'headquarters')]
    elif kind == 'company_directors':
        keys += [(c, 'director') for c in companies]
        answer = sorted({value(c, 'director') for c in companies})
    elif kind == 'director_city_chain':
        keys += [(c, 'director') for c in companies]
        keys += [(value(c, 'director'), 'lives_in') for c in companies]
        answer = [c for c in companies if value(value(c, 'director'), 'lives_in') == query['city']]
    else:
        raise ValueError(f'unknown query: {kind}')
    return answer, sorted({state[k][1] for k in keys})


def question(state, previous, query, text, kind=None):
    answer, support = answer_query(state, previous, query)
    return dict(kind=kind or query['kind'], question=text, answer=answer, support=support, query=query)


def questions(state, previous, people, companies, cities, rng, wording=False):
    out = []
    # Each type gets its own group/filter rather than reusing one easy subset.
    for kind in QUESTION_TEMPLATES:
        group = sorted(rng.sample(people, rng.randint(2, len(people))))
        if kind == 'same_employer':
            buckets = {}
            for p in people:
                buckets.setdefault(state[p, 'works_for'][0], []).append(p)
            positive = [b for b in buckets.values() if len(b) >= 2]
            if positive and (rng.random() < .5 or len(buckets) == 1):
                pool = rng.choice(positive)
                group = sorted(rng.sample(pool, rng.randint(2, len(pool))))
            elif len(buckets) > 1:
                a, b = rng.sample(list(buckets), 2)
                group = [rng.choice(buckets[a]), rng.choice(buckets[b])]
                extra = [p for p in people if p not in group]
                group = sorted(group+rng.sample(extra, rng.randint(0, len(extra))))
        firms = sorted(rng.sample(companies, rng.randint(2, len(companies))))
        city = rng.choice(cities)
        query = {'kind': kind, 'people': group, 'companies': firms, 'city': city}
        variant = 2 if wording else rng.randrange(2)
        text = QUESTION_TEMPLATES[kind][variant].format(people=', '.join(group), companies=', '.join(firms), city=city)
        out.append(question(state, previous, query, text))
    if previous:
        s, r = rng.choice(sorted(previous))
        text = {'works_for': f'Who employed {s} immediately before the most recent employer change?',
                'lives_in': f'Where did {s} live immediately before their most recent home-city change?',
                'headquarters': f'Where were the headquarters of {s} immediately before their most recent move?',
                'director': f'Who directed {s} immediately before the most recent director change?'}[r]
        out.append(question(state, previous, {'kind': 'previous', 'subject': s, 'relation': r}, text,
                            'previous_'+r))
    return out


def update_orders(relations):
    return {tuple(relations[i:i+4]) for i in range(len(relations)-3)}


def make_world(split, index, seed):
    rng = random.Random(seed)
    profile = PROFILES[index % len(PROFILES)] if split == 'test' else 'standard'
    long = profile == 'long_history'
    people = sorted(rng.sample(PEOPLE[split], rng.randint(10, 16) if long else rng.randint(4, 12)))
    companies = sorted(rng.sample(COMPANIES[split], rng.randint(5, 8) if long else rng.randint(3, 6)))
    cities = sorted(rng.sample(CITIES[split], rng.randint(3, 8 if long else 6)))
    newcomers = rng.randint(1, min(3, len(people)-3))
    active_people = people[:-newcomers]
    active_companies = companies[:-1] if len(companies) > 3 and rng.random() < .5 else companies[:]
    # Keep at least three employers available for counterfactual alternatives.
    world = {'id': f'{split}-{index:05d}', 'profile': profile, 'episodes': [], 'checks': []}
    state, previous = {}, {}
    def commit(operations, kind):
        if len({(s, r) for s, r, _ in operations}) != len(operations):
            raise ValueError('conflicting operations inside one message')
        eid = f'e{len(world["episodes"])}'
        variant = lambda: 4 if profile == 'new_wording' else rng.randrange(4)
        text = ' '.join(clauses(s, r, v, variant()) for s, r, v in operations)
        world['episodes'].append({'id': eid, 'text': text, 'kind': kind,
                                  'operations': [list(op) for op in operations]})
        for s, r, v in operations:
            if (s, r) not in state or state[s, r][0] != v:
                if (s, r) in state:
                    previous[s, r] = state[s, r]
                state[s, r] = (v, eid)
        return eid
    def initialize(new_people, new_companies, kind):
        ops = [(p, r, rng.choice(companies if r == 'works_for' else cities))
               for p in new_people for r in ['works_for', 'lives_in']]
        # Until the addition phase, employment only refers to existing companies.
        if kind == 'initial':
            ops = [(p, r, rng.choice(active_companies) if r == 'works_for' else v) for p, r, v in ops]
        ops += [(c, 'headquarters', rng.choice(cities)) for c in new_companies]
        ops += [(c, 'director', rng.choice(active_people if kind == 'initial' else people)) for c in new_companies]
        rng.shuffle(ops)
        while ops:
            n = rng.randint(1, min(4, len(ops)))
            commit(ops[:n], kind)
            ops = ops[n:]
    def check(label, probes=None):
        world['checks'].append({'after': len(world['episodes']), 'label': label, 'facts': facts(state),
            'questions': questions(state, previous, active_people, active_companies, cities, rng, profile == 'new_wording'),
            'probes': probes or []})
    initialize(active_people, active_companies, 'initial')
    check('initial')
    for _ in range(rng.randint(2, 8)):
        keys = rng.sample(sorted(state), rng.randint(1, min(4, len(state))))
        commit([(s, r, state[s, r][0]) for s, r in keys], 'repeat')
    check('repeated')
    world['checks'][1]['questions'] = copy.deepcopy(world['checks'][0]['questions'])
    # Add new entities instead of assuming all entities are present initially.
    initialize(people[-newcomers:], [c for c in companies if c not in active_companies], 'addition')
    person = rng.choice(active_people)
    active_people, active_companies = people, companies
    old, old_episode = state[person, 'works_for']
    new = rng.choice([c for c in companies if c != old])
    update_episode = commit([(person, 'works_for', new)], 'update')
    def probes(before=False):
        return [question(state, previous, {'kind': 'current', 'subject': person, 'relation': r},
                         CURRENT_QUESTIONS[r].format(s=person),
                         'untouched' if r == 'lives_in' else ('update_target_before' if before else 'changed'))
                for r in ['works_for', 'lives_in']]
    check('updated', probes())
    for earlier in world['checks'][:2]:
        earlier_state = {(s, r): (v, e) for s, r, v, e in earlier['facts']}
        earlier['probes'] = [question(earlier_state, {}, {'kind': 'current', 'subject': person, 'relation': r},
                            CURRENT_QUESTIONS[r].format(s=person), 'untouched' if r == 'lives_in' else 'update_target_before')
                            for r in ['works_for', 'lives_in']]
    fork = copy.deepcopy(world['episodes'])
    alternative = rng.choice([c for c in companies if c not in [old, new]])
    fork[-1]['text'] = clauses(person, 'works_for', alternative, 4 if profile == 'new_wording' else 0)
    fork[-1]['operations'] = [[person, 'works_for', alternative]]
    world['counterfactual'] = {'episodes': fork, 'question': CURRENT_QUESTIONS['works_for'].format(s=person),
                              'answer': alternative}
    # Explicitly hold out two four-update relation orders, even across boundaries.
    sequence = ['works_for']
    candidates = sorted(HELD_OUT_ORDERS) if profile == 'new_order' else [
        p for p in permutations(RELATIONS) if not update_orders(sequence+list(p)) & HELD_OUT_ORDERS]
    sequence.extend(rng.choice(candidates))
    target_updates = rng.randint(25, 40) if long else rng.randint(6, 16)
    while len(sequence) < target_updates:
        allowed = [r for r in RELATIONS if profile == 'new_order' or
                   not update_orders(sequence+[r]) & HELD_OUT_ORDERS]
        sequence.append(rng.choice(allowed))
    for relation in sequence[1:]:
        subjects = people if relation in ['works_for', 'lives_in'] else companies
        subjects = [s for s in subjects if (s, relation) != (person, 'lives_in')]
        subject = rng.choice(subjects)
        values = companies if relation == 'works_for' else (people if relation == 'director' else cities)
        value = rng.choice([v for v in values if v != state[subject, relation][0]])
        commit([(subject, relation, value)], 'update')
        if rng.random() < .45:
            keys = rng.sample(sorted(state), rng.randint(1, 3))
            commit([(s, r, state[s, r][0]) for s, r in keys], 'repeat')
    if long:
        target_length = rng.randint(80, 96)
        while len(world['episodes']) < target_length:
            keys = rng.sample(sorted(state), rng.randint(1, 3))
            commit([(s, r, state[s, r][0]) for s, r in keys], 'repeat')
    check('final', probes())
    world['update_relations'] = sequence
    return world


def verify_world(world):
    state, previous, snapshots = {}, {}, {}
    for i, episode in enumerate(world['episodes'], 1):
        if episode['id'] != f'e{i-1}':
            raise ValueError('episode order mismatch')
        for s, r, v in episode['operations']:
            if (s, r) not in state or state[s, r][0] != v:
                if (s, r) in state:
                    previous[s, r] = state[s, r]
                state[s, r] = (v, episode['id'])
        snapshots[i] = (state.copy(), previous.copy())
    for check in world['checks']:
        current, history = snapshots[check['after']]
        if check['facts'] != facts(current):
            raise ValueError('state labels disagree with replay')
        for q in check['questions'] + check['probes']:
            answer, support = answer_query(current, history, q['query'])
            if compact(answer) != compact(q['answer']) or support != q['support']:
                raise ValueError('question labels disagree with replay')
    if world['checks'][0]['facts'] != world['checks'][1]['facts']:
        raise ValueError('repeat changed state')
    orders = update_orders(world['update_relations']) & HELD_OUT_ORDERS
    if bool(orders) != (world['profile'] == 'new_order'):
        raise ValueError('held-out order contamination')
    updated = world['checks'][2]
    fork = world['counterfactual']
    if fork['episodes'][:-1] != world['episodes'][:updated['after']-1]:
        raise ValueError('counterfactual prefix mismatch')
    if fork['answer'] == updated['probes'][0]['answer'] or fork['episodes'][-1]['operations'][0][2] != fork['answer']:
        raise ValueError('invalid counterfactual')


def prepare(output, train=10000, validation=500, test=500, seed=42, replace=False):
    if min(train, validation, test) < 1:
        raise ValueError('all split sizes must be positive')
    output = Path(output)
    expected_files = {'train.jsonl', 'validation.jsonl', 'test.jsonl', 'manifest.json'}
    if output.exists():
        if not replace:
            raise FileExistsError('data directory exists; --replace replaces only the four generated dataset files')
        if not output.is_dir() or any(p.is_dir() for p in output.iterdir()) or {p.name for p in output.iterdir()} != expected_files:
            raise ValueError('refusing replacement: directory is not exactly a generated dataset')
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {'schema': SCHEMA, 'seed': seed, 'files': {}, 'generator_sha256': digest(__file__),
        'held_out_orders': [list(p) for p in sorted(HELD_OUT_ORDERS)], 'test_profiles': list(PROFILES),
        'limitations': 'Synthetic closed ontology; explicit single-valued updates; shared templates except new_wording; no natural-data quality claim.'}
    with tempfile.TemporaryDirectory(prefix='.worlds-', dir=output.parent) as temp:
        temp = Path(temp)
        for offset, (split, size) in enumerate([('train', train), ('validation', validation), ('test', test)]):
            stats = Counter()
            questions_by_kind, answers_by_kind = Counter(), {}
            lengths, fingerprints = [], set()
            path = temp/f'{split}.jsonl'
            with path.open('w') as stream:
                for i in range(size):
                    row = make_world(split, i, seed+offset*1000000+i)
                    verify_world(row)
                    fingerprint = hashlib.sha256(compact([e['text'] for e in row['episodes']]).encode()).hexdigest()
                    if fingerprint in fingerprints:
                        raise ValueError('duplicate episode stream')
                    fingerprints.add(fingerprint)
                    stream.write(compact(row)+'\n')
                    stats[row['profile']] += 1
                    lengths.append(len(row['episodes']))
                    for check in row['checks']:
                        for q in check['questions']+check['probes']:
                            questions_by_kind[q['kind']] += 1
                            answers_by_kind.setdefault(q['kind'], Counter())[compact(q['answer'])] += 1
            manifest['files'][split] = {'worlds': size, 'sha256': digest(path), 'bytes': path.stat().st_size,
                'profiles': dict(stats), 'episodes': sum(lengths), 'episode_min': min(lengths), 'episode_max': max(lengths),
                'questions': sum(questions_by_kind.values()), 'questions_by_kind': dict(questions_by_kind),
                'most_frequent_answer_fraction': {k: max(v.values())/sum(v.values()) for k, v in answers_by_kind.items()}}
        dump(temp/'manifest.json', manifest)
        output.mkdir(exist_ok=True)
        # Publish manifest last; an interrupted replacement fails hash validation.
        for name in ['train.jsonl', 'validation.jsonl', 'test.jsonl', 'manifest.json']:
            (temp/name).replace(output/name)
    return manifest


def load(data, split):
    data = Path(data)
    manifest = json.loads((data/'manifest.json').read_text())
    if manifest['schema'] != SCHEMA:
        raise ValueError('incompatible data; regenerate with the current worlds.py')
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
    p.add_argument('--replace', action='store_true')
    for name, default in [('train', 10000), ('validation', 500), ('test', 500), ('seed', 42)]:
        p.add_argument('--'+name, type=int, default=default)
    print(json.dumps(prepare(**vars(p.parse_args())), indent=2))
