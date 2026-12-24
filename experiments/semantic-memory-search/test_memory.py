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
        return [dict(kind='direct_lives_in', question='Where is A?', answer=value,
                     query=dict(kind='current', subject='A', relation='lives_in')),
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
    # Same checkpoint, direct questions, paired full-bank vs oracle diagnostics on train.
    oracle_eval = copy.copy(ev)
    oracle_eval.output = tmp_path/'oracle-eval'
    oracle_eval.split = 'train'
    oracle_eval.question_set = 'direct'
    oracle_eval.diagnostics = True
    oracle_eval.conditions = 'memory,oracle,oracle_null,oracle_shuffled,no_source'
    run.evaluate(oracle_eval)
    diagnostic = [json.loads(s) for s in (oracle_eval.output/'predictions.jsonl').read_text().splitlines()]
    attention_rows = [json.loads(s) for s in (oracle_eval.output/'diagnostics.jsonl').read_text().splitlines()]
    assert attention_rows and all(r['teacher_forced'] for r in attention_rows)
    assert all(r['kind'] in ('direct_lives_in', 'counterfactual') for r in diagnostic)
    assert all(r['read_records'] == 1 for r in diagnostic if r['condition'].startswith('oracle'))
    assert all(r['read_records'] == 2 for r in diagnostic if r['condition'] == 'memory')
    assert {r['condition'] for r in diagnostic if r['kind'] == 'counterfactual'} == {
        'memory', 'oracle', 'oracle_null', 'oracle_shuffled', 'no_source'}
    oracle_eval.question_set = 'all'
    with pytest.raises(ValueError, match='question-set direct'):
        run.evaluate(oracle_eval)
    # Separate oracle training starts fresh and uses only direct questions throughout.
    oracle_args = copy.copy(args)
    oracle_args.read_scope = 'oracle'
    oracle_args.output = tmp_path/'oracle-train'
    run.train(oracle_args)
    oracle_cp = torch.load(oracle_args.output/'last.pt', weights_only=True)
    assert oracle_cp['metadata']['args']['read_scope'] == 'oracle'
    logs = [json.loads(s) for s in (oracle_args.output/'metrics.jsonl').read_text().splitlines()]
    assert all(r['stage'] == 'oracle' for r in logs if 'answer_ce' in r)
    generated = json.loads((oracle_args.output/'validation-2.json').read_text())['predictions']
    assert all(r['read_records'] == 1 and r['condition'].startswith('oracle') for r in generated)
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
    import capacity
    monkeypatch.setattr(capacity, 'tokenizer', lambda: tok)
    monkeypatch.setattr(capacity, 'load', lambda *args: ([copy.deepcopy(world)], {'schema': 'software-test'}))
    monkeypatch.setattr(capacity, 'load_system', factory)
    for mode in ('free', 'writer'):
        ca = SimpleNamespace(data=args.data, output=tmp_path/('capacity-'+mode), device='cpu',
            seed=42, world=0, layers=[0, 1], values=mode, steps=1, eval_every=1, lr=.001,
            max_length=4096, max_new_tokens=32)
        capacity.train(ca)
        assert json.loads((ca.output/'completed.json').read_text())['in_sample'] is True
        assert json.loads((ca.output/'evaluation-1.json').read_text())['diagnostics']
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


def test_oracle_selects_by_address_not_answer_and_shuffles_before_selection():
    from run import oracle_record, read_condition
    book = AddressBook()
    book.entities = {'A': 7, 'B': 3}
    book.relations = {'lives_in': 9, 'works_for': 2}
    addresses = torch.randn(1, 3, 8)
    values = torch.randn(1, 3, 8, requires_grad=True)
    bank = Memory(((3, 9), (7, 2), (7, 9)), addresses, values)
    q = dict(query=dict(kind='current', subject='A', relation='lives_in'), answer='never passed')
    selected = oracle_record(bank, book, q)
    assert selected.keys == ((7, 9),)
    torch.testing.assert_close(selected.values, values[:, 2:3])
    selected.values.sum().backward()
    assert values.grad[:, :2].abs().sum() == 0
    assert values.grad[:, 2:].abs().sum() > 0
    corrupted = {**q, 'answer': 'WRONG', 'support': ['WRONG']}
    torch.testing.assert_close(oracle_record(bank, book, corrupted).values, selected.values)
    shuffled = read_condition(bank, book, q, 'oracle_shuffled', 42)
    assert shuffled.keys == selected.keys
    torch.testing.assert_close(shuffled.addresses, selected.addresses)
    torch.testing.assert_close(shuffled.values, values[:, :1])
    assert read_condition(bank, book, q, 'oracle_null', 42).values.abs().sum() == 0
    with pytest.raises(ValueError, match='direct current-fact'):
        oracle_record(bank, book, dict(query=dict(kind='inverse')))


def test_oracle_ignores_keys_but_trains_writer_through_value():
    model = tiny('address_content')
    try:
        memory = model.write(model.initial(), [5, 6, 7], [((0, 0), [8]), ((1, 0), [9])])
        selected = memory.select((0, 0))
        reader = model.readers['0']
        hidden = torch.randn(1, 2, 32)
        before = reader(hidden, selected)
        with torch.no_grad():
            reader.key_address.weight.add_(100 * torch.randn_like(reader.key_address.weight))
            reader.key_content.weight.add_(100 * torch.randn_like(reader.key_content.weight))
        torch.testing.assert_close(before, reader(hidden, selected))
        model.loss(selected, [1, 7], [12, 2]).backward()
        assert model.writer.attention.in_proj_weight.grad.abs().sum() > 0
        assert reader.value_content.weight.grad.abs().sum() > 0
        # Fused attention backward may leave floating-point residuals for softmax([x]).
        torch.testing.assert_close(reader.key_content.weight.grad,
                                   torch.zeros_like(reader.key_content.weight), atol=1e-8, rtol=0)
    finally:
        model.close()


def test_training_modes_never_toggle_frozen_backbone(monkeypatch):
    model = tiny()
    try:
        def forbidden(*args, **kwargs):
            raise AssertionError('frozen backbone mode switch would trigger Hub kernels')
        monkeypatch.setattr(model.base, 'train', forbidden)
        for mode in (False, True, True, False, True):
            assert model.train(mode) is model
            assert model.training is mode
            assert all(m.training is mode for m in model.writer.modules())
            assert all(m.training is mode for m in model.readers.modules())
            assert all(not m.training for m in model.base.modules())
        model.eval()
        assert not model.training
        with pytest.raises(ValueError, match='boolean'):
            model.train('train')
        model.train()
        memory = model.write(model.initial(), [5, 6, 7], [((0, 0), [8])])
        model.loss(memory, [1, 7], [12, 2]).backward()
        assert model.writer.attention.in_proj_weight.grad.abs().sum() > 0
        assert all(p.grad is None for p in model.base.parameters())
    finally:
        model.close()


def test_loader_disables_optional_hub_kernels(monkeypatch):
    import transformers
    from memory_model import load_system, MODEL, REVISION
    fixture = tiny()
    base = fixture.base
    fixture.close()
    observed = {}
    def fake_load(name, **kwargs):
        observed.update(name=name, **kwargs)
        return base
    monkeypatch.setattr(transformers.AutoModelForCausalLM, 'from_pretrained', fake_load)
    model = load_system('cpu', Config(heads=4, layers=(0, 1)))
    try:
        assert observed['name'] == MODEL
        assert observed['revision'] == REVISION
        assert observed['local_files_only'] is True
        assert observed['attn_implementation'] == 'sdpa'
        if hasattr(transformers.PreTrainedModel, 'set_use_kernels'):
            assert observed['use_kernels'] is False
        else:
            assert 'use_kernels' not in observed
    finally:
        model.close()


def test_concat_value_and_address_supervision_gradients():
    template = tiny()
    template.close()
    model = System(copy.deepcopy(template.base), Config(heads=4, layers=(0, 1),
                   reader_value='concat_mlp', address_loss_weight=0.1))
    template.close()
    try:
        memory = model.write(model.initial(), [5, 6, 7],
                             [((0, 0), [8, 9]), ((1, 0), [10, 11])])
        ce, ace = model.loss(memory, [1, 7], [12, 2], address_key=(1, 0), return_parts=True)
        assert torch.isfinite(ce) and torch.isfinite(ace) and ace > 0
        (ce + 0.1*ace).backward()
        for reader in model.readers.values():
            assert reader.value_mlp[0].weight.grad.abs().sum() > 0
            assert reader.key_address.weight.grad.abs().sum() > 0
            assert reader.attention.in_proj_weight.grad.abs().sum() > 0
            assert reader.value_address.weight.grad is None
        assert model.writer.attention.in_proj_weight.grad.abs().sum() > 0
        assert all(p.grad is None for p in model.base.parameters())
        assert model._active is None and model._address_supervision is None
        # Stored interface weights round-trip for the new configuration.
        weights = model.weights()
        model.restore(weights)
        with torch.no_grad():
            # Gold answer tokens cannot influence the supervised prompt position.
            _, other = model.loss(memory.detach(), [1, 7], [30, 31, 2],
                                  address_key=(1, 0), return_parts=True)
            torch.testing.assert_close(ace.detach(), other, atol=1e-6, rtol=1e-5)
    finally:
        model.close()


def test_address_loss_targets_actual_attention_and_has_gradient():
    model = tiny()
    try:
        memory = model.write(model.initial(), [4, 5],
                             [((0, 0), [8]), ((1, 0), [9]), ((2, 0), [10])]).detach()
        reader = model.readers['0']
        hidden = torch.randn(1, 1, 32)
        a = reader.norm(memory.addresses)
        keys = reader.key_address(a)
        values = reader.value_address(a) + reader.value_content(reader.norm(memory.values))
        _, weights = reader.attention(reader.norm(hidden), keys, values, need_weights=True)
        loss = reader.address_loss(hidden, memory, 1)
        torch.testing.assert_close(loss, -weights[0, 0, 1].log())
        loss.backward()
        assert reader.key_address.weight.grad.abs().sum() > 0
        assert reader.attention.in_proj_weight.grad.abs().sum() > 0
        assert reader.value_content.weight.grad is None
    finally:
        model.close()


def test_objective_address_supervision_does_not_change_validation_ce():
    model = tiny()
    model.cfg.address_loss_weight = 0.1
    tok = Tokenizer()
    world = make_world('train', 0, 42)
    try:
        ce, ace, count = objective(model, tok, world, 0, 1, 42, stage='direct', return_parts=True)
        assert count > 0 and ace > 0
        with torch.no_grad():
            validation = objective(model, tok, world, 0, 1, 42, stage='direct')
        torch.testing.assert_close(ce, validation)
    finally:
        model.close()


def test_diagnostics_are_observational_and_causally_aligned():
    model = tiny()
    try:
        with torch.no_grad():
            memory = model.write(model.initial(), [5, 6], [((0, 0), [7]), ((1, 0), [8])])
            before = model.loss(memory, [1, 9], [10, 11, 2])
            result = model.diagnose(memory, [1, 9], [10, 11, 2], (1, 0))
            after = model.loss(memory, [1, 9], [10, 11, 2])
            other = model.diagnose(memory, [1, 9], [25, 26, 2], (1, 0))
        torch.testing.assert_close(before, after)
        assert result['answer_ce'] == float(before)
        assert result['prediction_positions'] == [1, 2]
        assert result['target_token_ids'] == [10, 11]
        assert len(result['readers']) == 2
        for r, s in zip(result['readers'], other['readers']):
            mass = torch.tensor(r['gold_mass'])
            assert mass.shape == (4, 2)
            assert ((mass >= 0) & (mass <= 1)).all()
            # First prediction cannot depend on any teacher-forced answer token.
            torch.testing.assert_close(mass[:, 0], torch.tensor(s['gold_mass'])[:, 0])
            assert 0 < r['gate'] < 1 and len(r['update_to_residual']) == 2
        assert model._diagnostics is None and model._active is None
    finally:
        model.close()


def test_capacity_arms_start_equal_and_free_values_bypass_writer():
    from capacity import learnable_memory
    model, tok = tiny(), Tokenizer()
    world = dict(episodes=[dict(text='A lives in X. B lives in Y.',
                 operations=[['A', 'lives_in', 'X'], ['B', 'lives_in', 'Y']])], checks=[dict(after=1)])
    try:
        with torch.no_grad():
            states, book = unroll(model, tok, world['episodes'])
            initial = states[-1].detach()
        free = torch.nn.Parameter(initial.values.clone())
        a = learnable_memory(model, tok, world, initial, book, free)
        b = learnable_memory(model, tok, world, initial, book, None)
        torch.testing.assert_close(a.values, b.values)
        model.loss(a.select((0, 0)), [1, 7], [12, 2]).backward()
        assert free.grad.abs().sum() > 0
        assert all(p.grad is None for p in model.writer.parameters())
    finally:
        model.close()
