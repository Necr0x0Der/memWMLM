"""CPU correctness/gradient tests only; no optimizer step or model-quality claim."""
import copy
import json
import re

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from memory_model import Config, System, source_ids
from run import answer_equal, fact_counts, selected_questions, summarize, training_schedule
from worlds import make_world, verify_world, prepare, load, HELD_OUT_ORDERS, update_orders, QUESTION_TEMPLATES


def tiny(organization='recurrent'):
    torch.manual_seed(7)
    qwen = Qwen3ForCausalLM(Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=48,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        bos_token_id=1, eos_token_id=2, pad_token_id=0))
    return System(qwen, Config(slots=6, width=16, heads=2, layers=(0, 1), organization=organization))


def test_data_repeat_update_counterfactual_and_split_integrity(tmp_path):
    manifest = prepare(tmp_path/'data', train=8, validation=4, test=4)
    names = []
    for split in manifest['files']:
        rows, _ = load(tmp_path/'data', split)
        names.append({f[0] for w in rows for c in w['checks'] for f in c['facts']})
        for w in rows:
            verify_world(w)
            before, repeated, updated, final = w['checks']
            assert before['facts'] == repeated['facts']
            assert selected_questions(w, before, 2, 42) == selected_questions(w, repeated, 2, 42)
            previous = {(s, r): (v, e) for s, r, v, e in repeated['facts']}
            current = {(s, r): (v, e) for s, r, v, e in updated['facts']}
            assert sum(previous[k] != current[k] for k in previous) == 1
            assert w['counterfactual']['question'] == updated['probes'][0]['question']
            assert w['counterfactual']['answer'] != updated['probes'][0]['answer']
            assert w['counterfactual']['episodes'][:-1] == w['episodes'][:updated['after']-1]
            assert all(len(q['support']) > 0 for c in w['checks'] for q in c['questions'])
    assert all(not names[i] & names[j] for i in range(3) for j in range(i+1, 3))
    with (tmp_path/'data/train.jsonl').open('a') as f:
        f.write('\n')
    with pytest.raises(ValueError, match='hash'):
        load(tmp_path/'data', 'train')


def parse_clause(text):
    patterns = [
        (r'(\w+) now works for (\w+)', 'works_for', False),
        (r'(\w+) is now the employer of (\w+)', 'works_for', True),
        (r'(\w+) now lives in (\w+)', 'lives_in', False),
        (r'(\w+) currently resides in (\w+)', 'lives_in', False),
        (r'(\w+) now has its headquarters in (\w+)', 'headquarters', False),
        (r'The headquarters of (\w+) are now in (\w+)', 'headquarters', False),
        (r'(\w+) now has (\w+) as its director', 'director', False),
        (r'(\w+) is now the director of (\w+)', 'director', True),
        (r'The current employer of (\w+) is (\w+)', 'works_for', False),
        (r'(\w+) is currently employed by (\w+)', 'works_for', False),
        (r'As of this report, (\w+) has a job at (\w+)', 'works_for', False),
        (r'The current home city of (\w+) is (\w+)', 'lives_in', False),
        (r'(\w+) has their home in (\w+)', 'lives_in', False),
        (r'As of this report, (\w+) is a resident of (\w+)', 'lives_in', False),
        (r'(\w+) currently has its main office in (\w+)', 'headquarters', False),
        (r'The current headquarters city of (\w+) is (\w+)', 'headquarters', False),
        (r'As of this report, (\w+) is headquartered in (\w+)', 'headquarters', False),
        (r'The current director of (\w+) is (\w+)', 'director', False),
        (r'(\w+) is currently directed by (\w+)', 'director', False),
        (r'As of this report, (\w+) holds the director position at (\w+)', 'director', True),
    ]
    for pattern, relation, reverse in patterns:
        m = re.fullmatch(pattern, text.strip())
        if m:
            a, b = m.groups()
            return [b, relation, a] if reverse else [a, relation, b]
    raise AssertionError(text)


def test_rendered_messages_and_group_answers_match_oracle():
    # Replay actual rendered text, not annotation operations, with a separate
    # parser. Independently calculate all answer types from this replay.
    for seed in range(60):
        world = make_world('test' if seed % 2 else 'train', seed // 2, seed)
        state, history = {}, {}
        checkpoints = {c['after']: c for c in world['checks']}
        for i, episode in enumerate(world['episodes'], 1):
            ops = [parse_clause(c) for c in episode['text'].split('.') if c.strip()]
            assert ops == episode['operations']
            for s, r, v in ops:
                if (s, r) in state and state[s, r] != v:
                    history[s, r] = state[s, r]
                state[s, r] = v
            if i not in checkpoints:
                continue
            for q in checkpoints[i]['questions'] + checkpoints[i]['probes']:
                spec = q['query']
                kind = spec['kind']
                people, firms = spec.get('people', []), spec.get('companies', [])
                if kind in QUESTION_TEMPLATES:
                    variants = QUESTION_TEMPLATES[kind]
                    rendered = [v.format(people=', '.join(people), companies=', '.join(firms), city=spec['city']) for v in variants]
                    assert q['question'] in rendered
                    assert (q['question'] == rendered[2]) == (world['profile'] == 'new_wording')
                if kind in ['current', 'previous']:
                    expected = (history if kind == 'previous' else state)[spec['subject'], spec['relation']]
                elif kind == 'same_employer':
                    expected = len({state[p, 'works_for'] for p in people}) == 1
                elif kind == 'company_city_chain':
                    expected = [p for p in people if state[p, 'lives_in'] == state[state[p, 'works_for'], 'headquarters']]
                elif kind == 'director_city_chain':
                    expected = [c for c in firms if state[state[c, 'director'], 'lives_in'] == spec['city']]
                elif kind == 'company_directors':
                    expected = sorted({state[c, 'director'] for c in firms})
                elif kind == 'coworker_pairs':
                    expected = sorted([[a, b] for a in people for b in people if a < b and state[a, 'works_for'] == state[b, 'works_for']])
                else:
                    expected = [p for p in people if state[p, 'works_for'] in firms]
                    if kind == 'group_intersection':
                        expected = [p for p in expected if state[p, 'lives_in'] == spec['city']]
                    if kind == 'count':
                        expected = len(expected)
                assert answer_equal(q['answer'], expected)


def test_generalization_profiles_and_new_entities():
    for i in range(100):
        for split in ['train', 'validation', 'test']:
            w = make_world(split, i, 100+i)
            verify_world(w)
            heldout = update_orders(w['update_relations']) & HELD_OUT_ORDERS
            assert bool(heldout) == (w['profile'] == 'new_order')
            if w['profile'] == 'long_history':
                assert len(w['episodes']) >= 80
            else:
                assert len(w['episodes']) < 80
            initial = {f[0] for f in w['checks'][0]['facts']}
            final = {f[0] for f in w['checks'][-1]['facts']}
            assert final > initial


def test_schedule_covers_all_worlds_and_states_before_repeating():
    rows = [make_world('train', i, i) for i in range(7)]
    schedule = list(training_schedule(rows, epochs=4, steps=None, seed=42))
    assert len(schedule) == 28
    assert schedule == list(training_schedule(rows, 4, None, 42))
    for epoch in range(4):
        assert sorted(i for e, i, _ in schedule if e == epoch) == list(range(7))
    for world in range(7):
        assert sorted(c for _, i, c in schedule if i == world) == [0, 1, 2, 3]
    assert len(list(training_schedule(rows, 4, 2, 42))) == 2


def test_replace_only_known_generated_files(tmp_path):
    root = tmp_path/'data'
    prepare(root, train=2, validation=2, test=4)
    prepare(root, train=3, validation=2, test=4, replace=True)
    assert len(load(root, 'train')[0]) == 3
    (root/'keep.pt').write_text('user checkpoint')
    with pytest.raises(ValueError, match='refusing replacement'):
        prepare(root, train=3, validation=2, test=4, replace=True)
    assert (root/'keep.pt').read_text() == 'user checkpoint'


def test_writer_input_whitelist():
    class Tokenizer:
        def __call__(self, value, **kw):
            return {'input_ids': list(value.encode())}
    ep = {'id': 'e0', 'text': 'Anna lives in Rome.'}
    modified = {**ep, 'operations': ['SECRET'], 'question': 'SECRET', 'state': 'SECRET', 'answer': 'SECRET'}
    assert source_ids(Tokenizer(), ep) == source_ids(Tokenizer(), modified)


@pytest.mark.parametrize('kind', ['answer', 'facts'])
def test_gradient_through_reader_memory_update_and_earlier_write(kind):
    model = tiny().train()
    first = model.write(model.initial(), torch.tensor([[3, 4, 5]]))
    first.retain_grad()
    second = model.write(first, torch.tensor([[6, 7, 8]]))
    second.retain_grad()
    loss = model.loss(second, [10, 11], [12, 13, 2], kind)
    loss.backward()
    assert first.grad is not None and first.grad.abs().sum() > 0
    assert second.grad is not None and second.grad.abs().sum() > 0
    assert model.writer.source.weight.grad.abs().sum() > 0
    assert model.writer.update.weight_hh.grad.abs().sum() > 0
    active = model.readers if kind == 'answer' else model.decoders
    inactive = model.decoders if kind == 'answer' else model.readers
    assert sum(p.grad.abs().sum() for p in active.parameters() if p.grad is not None) > 0
    assert all(p.grad is None for p in inactive.parameters())
    assert all(p.grad is None for p in model.base.parameters())
    assert model._active is None
    model.close()


def test_same_memory_multiple_questions_and_checkpoint_recomputation():
    model = tiny()
    memory = model.write(model.initial(), torch.tensor([[3, 4, 5]]))
    first = model.loss(memory, [10, 11], [12, 2])
    second = model.loss(memory, [20, 21], [22, 23, 2])
    third = model.loss(memory, [30, 31], [32, 2], 'facts')
    (first+second+third).backward()
    assert model.writer.source.weight.grad.abs().sum() > 0
    assert model.readers['0'].output.weight.grad.abs().sum() > 0
    assert model.decoders['0'].output.weight.grad.abs().sum() > 0
    assert model._active is None
    model.close()


def test_memory_content_changes_logits_and_checkpoint_roundtrip(tmp_path):
    model = tiny().eval()
    with torch.no_grad():
        memory = model.write(model.initial(), torch.tensor([[3, 4, 5]]))
        a = model.loss(memory, [10, 11], [12, 2])
        b = model.loss(torch.zeros_like(memory), [10, 11], [12, 2])
        assert abs(float(a-b)) > 1e-8
        torch.save(model.weights(), tmp_path/'weights.pt')
        second = tiny()
        second.restore(torch.load(tmp_path/'weights.pt', weights_only=True))
        new_memory = second.write(second.initial(), torch.tensor([[3, 4, 5]]))
        assert torch.equal(memory, new_memory)
        assert torch.equal(a, second.loss(new_memory, [10, 11], [12, 2]))
    model.close()
    second.close()


def test_independent_record_does_not_read_old_content_and_budget_matches():
    model = tiny('independent')
    source = torch.tensor([[3, 4, 5]])
    a = model.write(model.initial(), source)
    b = model.write(torch.randn_like(a), source)
    assert torch.equal(a[:, -1], b[:, -1])
    assert a.numel()*a.element_size() == 6*16*4
    model.close()


def test_metrics_reject_bool_integer_alias_and_duplicate_fact_credit():
    assert not answer_equal(True, 1)
    assert not answer_equal(['Anna'], 'Anna')
    gold = [['Anna', 'works_for', 'Aster', 'e0']]
    counts = fact_counts(gold*2, gold)
    assert counts == {'tp': 1, 'predicted': 2, 'gold': 1, 'valid': True}
    report = summarize([{'condition': 'memory', 'kind': 'facts', 'counts': counts, 'error': None}])
    assert report['memory/facts']['precision'] == .5
    assert not fact_counts('bad', gold)['valid']


def test_evaluation_archives_latents_and_episodes_without_gold_inputs(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import run
    from memory_model import FORMAT, MODEL, REVISION
    data = tmp_path/'data'
    manifest = prepare(data, train=2, validation=2, test=2)
    model = tiny()
    class Tokenizer:
        eos_token_id = 2
        def __call__(self, value, **kw):
            return {'input_ids': [3+ord(c)%50 for c in value]}
        def apply_chat_template(self, messages, **kw):
            assert len(messages) == 1
            return self(messages[0]['content'])['input_ids']
        def decode(self, tokens, **kw):
            return '[]'
    calls = []
    def generate(memory, prefix, maximum, eos, kind='answer'):
        calls.append((memory is None, kind))
        return [8, 2], True
    monkeypatch.setattr(model, 'generate', generate)
    monkeypatch.setattr(run, 'tokenizer', lambda: Tokenizer())
    monkeypatch.setattr(run, 'load_system', lambda *args: model)
    cp = tmp_path/'model.pt'
    from dataclasses import asdict
    torch.save({'format': FORMAT, 'metadata': {'model': MODEL, 'revision': REVISION,
                'config': asdict(model.cfg), 'data': manifest}, 'weights': model.weights()}, cp)
    out = tmp_path/'evaluation'
    args = SimpleNamespace(limit=2, max_new_tokens=1024, questions_per_state=1, data=data,
        split='validation', checkpoint=cp, max_length=16384, output=out, device='cpu',
        seed=42, fact_max_new_tokens=4096, decode_facts=True,
        conditions='memory,null,shuffled,full_context,no_source')
    run.evaluate(args)
    assert (out/'completed.json').exists()
    latent = torch.load(out/'memory.pt', weights_only=True)
    assert latent['states'][0][0].shape == (1, 6, 16)
    episodes = [json.loads(line) for line in (out/'episodes.jsonl').read_text().splitlines()]
    assert all(set(e) == {'world', 'id', 'text', 'tokens'} for e in episodes)
    assert any(no_memory for no_memory, _ in calls)
    assert any(kind == 'facts' for _, kind in calls)
    report = json.loads((out/'summary.json').read_text())
    assert report['memory/facts']['recall'] == 0
    assert report['memory/changed']['exact_match'] == 0


def test_real_tiny_qwen_generation_with_cache_and_memory_scope():
    model = tiny().eval()
    memory = model.write(model.initial(), torch.tensor([[3, 4, 5]]))
    for kind in ['answer', 'facts']:
        tokens, ended = model.generate(memory, [10, 11], 3, 2, kind)
        assert 1 <= len(tokens) <= 3
        assert ended == (tokens[-1] == 2)
        assert model._active is None
    tokens, ended = model.generate(None, [10, 11], 3, 2)
    assert 1 <= len(tokens) <= 3
    model.close()
