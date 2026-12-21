"""CPU software/gradient checks; these do not demonstrate learned memory quality."""
import copy
import json
from pathlib import Path
import random

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from memory_model import AddressBook, Config, Memory, System, source_ids
from run import answer_equal, curriculum, objective, selected_questions, unroll
from worlds import RELATIONS, EXTRA, CLAUSES, make_world, verify_world, prepare, load, answer_query, clauses


class Tokenizer:
    eos_token_id = 2

    def __call__(self, text, **kwargs):
        return {'input_ids': [3+ord(c) % 60 for c in text]}

    def apply_chat_template(self, messages, **kwargs):
        return [1]+self(messages[0]['content'])['input_ids']+[3]


def tiny(reader_key='address'):
    torch.manual_seed(7)
    base = Qwen3ForCausalLM(Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=48,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        bos_token_id=1, eos_token_id=2, pad_token_id=0))
    return System(base, Config(heads=4, layers=(0, 1), reader_key=reader_key))


def test_selective_replace_and_snapshot_gradients():
    model = tiny()
    try:
        initial = model.initial()
        first = model.write(initial, [5, 6, 7], [((0, 0), [8, 9]), ((1, 0), [10, 11])])
        first.values.retain_grad()
        updated = model.write(first, [12, 13, 14], [((0, 0), [8, 9])])
        assert len(updated.keys) == 2
        assert first.keys == updated.keys
        assert torch.equal(first.values[:, 1], updated.values[:, 1])
        assert not torch.equal(first.values[:, 0], updated.values[:, 0])
        assert torch.equal(first.addresses, updated.addresses)
        assert initial.values.shape == (1, 0, 32)
        assert updated.values.shape == (1, 2, 32)
        loss = model.loss(first, [1, 7], [12, 2]) + model.loss(updated, [1, 8], [13, 2])
        loss.backward()
        assert first.values.grad is not None and first.values.grad.abs().sum() > 0
        assert model.writer.attention.in_proj_weight.grad.abs().sum() > 0
        assert model.readers['0'].key_address.weight.grad.abs().sum() > 0
        assert model.readers['0'].value_content.weight.grad.abs().sum() > 0
        assert model.readers['0'].key_content.weight.grad is None
        assert model.readers['0'].value_address.weight.grad.abs().sum() > 0
        assert all(p.grad is None for p in model.base.parameters())
        assert model._active is None
    finally:
        model.close()


def test_no_gold_value_or_question_enters_writer():
    tok, book = Tokenizer(), AddressBook()
    episode = {'text': 'Anna lives in Rome.', 'operations': [['Anna', 'lives_in', 'Rome']]}
    specs = book.specifications(tok, episode)
    corrupted = {**episode, 'operations': [['Anna', 'lives_in', 'WRONG']], 'answer': 'WRONG', 'question': 'secret'}
    assert source_ids(tok, episode) == source_ids(tok, corrupted)
    assert specs == book.specifications(tok, corrupted)
    model = tiny()
    try:
        a = model.write(model.initial(), source_ids(tok, episode), specs)
        b = model.write(model.initial(), source_ids(tok, corrupted), book.specifications(tok, corrupted))
        torch.testing.assert_close(a.values, b.values, rtol=0, atol=0)
        # Runtime contents have no value strings or source text.
        assert set(vars(a)) == {'keys', 'addresses', 'values'}
        assert all(isinstance(i, int) for key in a.keys for i in key)
    finally:
        model.close()


def test_reader_content_sensitive_and_order_invariant():
    model = tiny()
    try:
        memory = model.write(model.initial(), [4, 8, 12], [((0, 0), [5]), ((1, 0), [6]), ((2, 1), [7])])
        h = torch.randn(1, 3, 32)
        reader = model.readers['0']
        read = reader(h, memory)
        perm = [2, 0, 1]
        reordered = Memory(tuple(memory.keys[i] for i in perm), memory.addresses[:, perm], memory.values[:, perm])
        torch.testing.assert_close(read, reader(h, reordered), rtol=1e-5, atol=1e-6)
        modified = Memory(memory.keys, memory.addresses, memory.values+torch.randn_like(memory.values))
        assert not torch.allclose(read, reader(h, modified))
        assert torch.equal(reader(h, model.initial()), torch.zeros_like(h))
        # Actual generation uses the same hooked reader, without write address inputs.
        generated, ended = model.generate(memory, [1, 5], 2, 2)
        assert 1 <= len(generated) <= 2 and isinstance(ended, bool)
    finally:
        model.close()


def test_controls_preserve_addresses_and_relation_value_multisets():
    a = torch.randn(1, 5, 8)
    v = torch.arange(40.).reshape(1, 5, 8)
    m = Memory(((0, 0), (1, 0), (2, 0), (0, 1), (1, 1)), a, v)
    shuffled = m.control('shuffled', 17)
    assert torch.equal(shuffled.addresses, a)
    assert shuffled.keys == m.keys
    for indices in ([0, 1, 2], [3, 4]):
        assert sorted(shuffled.values[0, indices, 0].tolist()) == sorted(v[0, indices, 0].tolist())
        assert all(not torch.equal(shuffled.values[:, i], v[:, i]) for i in indices)
    assert torch.equal(m.control('null').values, torch.zeros_like(v))
    with pytest.raises(ValueError):
        m.control('bad')
    with pytest.raises(ValueError):
        m.replace([(0, 0), (0, 0)], a[:, :2], v[:, :2])


def test_small_world_objective_backward_and_optimizer():
    model, tok = tiny(), Tokenizer()
    world = {'id': 'tiny', 'episodes': [
        {'text': 'A lives in X.', 'operations': [['A', 'lives_in', 'X']]},
        {'text': 'A lives in Y.', 'operations': [['A', 'lives_in', 'Y']]}],
        'checks': [{'label': 'initial', 'after': 1, 'questions': [
            {'kind': 'direct_lives_in', 'question': 'Where is A?', 'answer': 'X'}], 'probes': []}]}
    # Direct stage does not need a counterfactual; minimal worlds still have the checkpoint field.
    world['checks'] *= 3
    try:
        before = model.writer.output[1].weight.detach().clone()
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.001)
        loss = objective(model, tok, world, 0, 1, 42, 'direct')
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        assert not torch.equal(before, model.writer.output[1].weight)
        weights = model.weights()
        model.restore(weights)
        with pytest.raises(ValueError):
            model.restore({})
    finally:
        model.close()


def parse_message(text, operations):
    """Independently match clauses against known subject/value pairs and all templates."""
    import re
    result = []
    for sentence in text.split('. '):
        sentence = sentence.rstrip('.')+'.'
        matches = []
        for relation, templates in CLAUSES.items():
            for template in templates:
                pattern = re.escape(template).replace(r'\{s\}', r'(?P<s>\S+)').replace(r'\{v\}', r'(?P<v>\S+)')
                match = re.fullmatch(pattern, sentence)
                if match:
                    matches.append([match['s'], relation, match['v']])
        assert len(matches) == 1, (sentence, matches)
        result.append(matches[0])
    assert result == operations
    return result


def test_generator_replay_inverse_groups_updates_and_new_relations(tmp_path):
    assert len(RELATIONS) == 10
    for i in range(12):
        world = make_world('test', i, 100+i)
        verify_world(world)
        current = {}
        checks = {c['after']: c for c in world['checks']}
        for n, episode in enumerate(world['episodes'], 1):
            for s, r, value in parse_message(episode['text'], episode['operations']):
                current[s, r] = value
            if n not in checks:
                continue
            check = checks[n]
            assert all(not q['kind'].startswith('previous') for q in check['questions'])
            for q in check['questions']+check['probes']:
                spec = q['query']
                if spec['kind'] == 'current':
                    assert q['answer'] == current[spec['subject'], spec['relation']]
                elif spec['kind'] == 'inverse':
                    expected = sorted(s for (s, r), v in current.items() if r == spec['relation'] and v == spec['value'])
                    assert q['answer'] == expected
                elif spec['kind'] == 'same_employer':
                    assert q['answer'] == (len({current[p, 'works_for'] for p in spec['people']}) == 1)
                elif spec['kind'] == 'coworker_pairs':
                    expected = [[a, b] for a in spec['people'] for b in spec['people']
                                if a < b and current[a, 'works_for'] == current[b, 'works_for']]
                    assert q['answer'] == expected
        assert {r for _, r in current} == set(RELATIONS)
        check = world['checks'][2]
        kinds = [q['kind'] for q in selected_questions(world, check, 3, 42)]
        assert any(k.startswith('direct_') for k in kinds)
        assert any(k.startswith('inverse_') for k in kinds)
        assert any(k in ('changed', 'untouched') for k in kinds)
    prepare(tmp_path/'data', train=3, validation=2, test=4)
    names = []
    for split in ('train', 'validation', 'test'):
        rows, _ = load(tmp_path/'data', split)
        names.append({f[0] for w in rows for c in w['checks'] for f in c['facts']})
    assert all(not names[i] & names[j] for i in range(3) for j in range(i+1, 3))
    with pytest.raises(FileExistsError):
        prepare(tmp_path/'data', train=3, validation=2, test=4)
    with (tmp_path/'data/train.jsonl').open('a') as f:
        f.write('\n')
    with pytest.raises(ValueError, match='hash'):
        load(tmp_path/'data', 'train')


def test_types_and_curriculum():
    assert not answer_equal(True, 1)
    assert not answer_equal(1, '1')
    assert answer_equal(['A', 'B'], ['A', 'B'])
    assert [curriculum(i, 100) for i in (0, 19, 20, 39, 40, 99)] == ['direct', 'direct', 'updates', 'updates', 'all', 'all']


def test_overwrite_disconnects_old_value_only():
    model = tiny()
    try:
        first = model.write(model.initial(), [5, 6, 7], [((0, 0), [8]), ((1, 0), [9])])
        first.values.retain_grad()
        updated = model.write(first, [10, 11], [((0, 0), [8])])
        model.loss(updated, [1, 7], [12, 2]).backward()
        assert torch.equal(first.values.grad[:, 0], torch.zeros_like(first.values.grad[:, 0]))
        assert first.values.grad[:, 1].abs().sum() > 0
    finally:
        model.close()


def test_train_evaluate_pipeline_and_checkpoint_format(tmp_path, monkeypatch):
    """Real tiny-model optimizer/checkpoint cycle; mocked decoding tests plumbing only."""
    import run
    from types import SimpleNamespace

    def qs(value):
        return [dict(kind='direct_lives_in', question='Where is A?', answer=value),
                dict(kind='inverse_lives_in', question=f'Who lives in {value}?', answer=['A']),
                dict(kind='same_employer', question='Do A and B share a city?', answer=False)]

    episodes = [dict(text='A lives in X. B lives in Z.', operations=[['A', 'lives_in', 'X'], ['B', 'lives_in', 'Z']]),
                dict(text='A lives in X.', operations=[['A', 'lives_in', 'X']]),
                dict(text='A lives in Y.', operations=[['A', 'lives_in', 'Y']])]
    world = dict(id='w', profile='standard', episodes=episodes,
                 checks=[dict(label=label, after=after, questions=qs(value), probes=[])
                         for label, after, value in [('initial', 1, 'X'), ('repeated', 2, 'X'), ('updated', 3, 'Y'), ('final', 3, 'Y')]],
                 counterfactual=dict(episodes=episodes[:2]+[dict(text='A lives in W.', operations=[['A', 'lives_in', 'W']])],
                                     question='Where is A?', answer='W'))
    tok = Tokenizer()
    tok.decode = lambda tokens, **kwargs: '"X"'
    monkeypatch.setattr(run, 'tokenizer', lambda: tok)
    monkeypatch.setattr(run, 'load', lambda *args: ([copy.deepcopy(world)], {'schema': 'software-test'}))
    def factory(device, cfg):
        model = tiny(cfg.reader_key)
        model.generate = lambda memory, prefix, maximum, eos: ([12, 2], True)
        return model
    monkeypatch.setattr(run, 'load_system', factory)
    args = SimpleNamespace(data=tmp_path/'data', output=tmp_path/'train', device='cpu', seed=42,
        val_worlds=1, max_length=4096, max_new_tokens=32, generation_worlds=1, dry_run=False,
        steps=2, epochs=1, lr=.001, questions_per_state=3, val_every=2, reader_key='address')
    run.train(args)
    assert (args.output/'completed.json').exists()
    cp = torch.load(args.output/'last.pt', weights_only=True)
    assert cp['step'] == 2
    assert cp['weights']
    ev = SimpleNamespace(data=args.data, output=tmp_path/'eval', device='cpu', seed=42,
        checkpoint=args.output/'last.pt', split='validation', limit=1, max_length=4096,
        max_new_tokens=32, questions_per_state=0, conditions='memory,null,shuffled,no_source,full_context')
    run.evaluate(ev)
    assert (ev.output/'completed.json').exists()
    rows = [json.loads(s) for s in (ev.output/'predictions.jsonl').read_text().splitlines()]
    assert {r['condition'] for r in rows} == set(ev.conditions.split(','))
    assert any(r['kind'] == 'counterfactual' for r in rows)
    assert 'list_recall' in json.loads((ev.output/'summary.json').read_text())['memory/inverse_lives_in']
    legacy = tiny('address_content')
    try:
        legacy_cp = copy.deepcopy(cp)
        legacy_cp['metadata']['config'].pop('reader_key')
        legacy_cp['weights'] = legacy.weights()
        torch.save(legacy_cp, tmp_path/'legacy-stage-a.pt')
    finally:
        legacy.close()
    ev.checkpoint = tmp_path/'legacy-stage-a.pt'
    ev.output = tmp_path/'legacy-eval'
    run.evaluate(ev)
    assert json.loads((ev.output/'run.json').read_text())['config']['reader_key'] == 'address_content'
    cp['format'] = 'recurrent-semantic-memory-1'
    torch.save(cp, tmp_path/'old.pt')
    ev.checkpoint = tmp_path/'old.pt'
    with pytest.raises(ValueError, match='incompatible checkpoint'):
        run.evaluate(ev)


@pytest.mark.parametrize('mode', ['address', 'address_content'])
def test_key_mode_separates_selection_from_read_payload(mode):
    model = tiny(mode)
    try:
        reader = model.readers['0']
        addresses = torch.randn(1, 3, 32)
        contents = torch.randn(1, 3, 32)
        memory = Memory(((0, 0), (1, 0), (2, 0)), addresses, contents)
        changed = Memory(memory.keys, addresses, torch.randn_like(contents))
        hidden = torch.randn(1, 2, 32)
        seen = []
        hook = reader.attention.register_forward_pre_hook(
            lambda module, args: seen.append((args[1].detach().clone(), args[2].detach().clone())))
        try:
            first = reader(hidden, memory)
            second = reader(hidden, changed)
        finally:
            hook.remove()
        assert torch.equal(seen[0][0], seen[1][0]) == (mode == 'address')
        assert not torch.equal(seen[0][1], seen[1][1])
        assert not torch.allclose(first, second)
        (first.square().sum() + second.square().sum()).backward()
        assert reader.value_content.weight.grad.abs().sum() > 0
        if mode == 'address_content':
            assert reader.key_content.weight.grad.abs().sum() > 0
        else:
            assert reader.key_content.weight.grad is None
        assert ('readers.0.key_content.weight' in model.weights()) == (mode == 'address_content')
    finally:
        model.close()
