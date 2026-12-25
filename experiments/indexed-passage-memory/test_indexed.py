"""CPU software checks, not evidence that learned memory answers correctly."""
from argparse import Namespace
import json
from pathlib import Path

import faiss
import numpy as np
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

import bank
import run
from index import SearchIndex
from model import PassageMemory, answer_loss, retrieval_loss, generate
from prepare import prepare, read_split


class Tokenizer:
    eos_token_id = 1
    chat_template = None

    def encode(self, text, **kwargs):
        return [2 + b for b in text.encode()]

    def decode(self, tokens, **kwargs):
        return bytes(max(0, min(255, t-2)) for t in tokens if t > 1).decode(errors='replace')


def config():
    cfg = json.loads(Path(__file__).with_name('qwen3-1.7b.json').read_text())
    cfg.update(content_width=16, content_vectors=2, key_width=8, reader_heads=2,
               injection_indices=[0, 1], block_tokens=64, steps=2, validation_every=1,
               validation_questions=2, questions_per_step=3, max_new_tokens=1, progress_questions=2, top_k=2)
    return cfg


def tiny(cfg=None, device='cpu'):
    torch.set_num_threads(1)
    with torch.random.fork_rng():
        torch.manual_seed(19)
        qwen = Qwen3ForCausalLM(Qwen3Config(vocab_size=258, hidden_size=32,
            intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, head_dim=8, eos_token_id=1, pad_token_id=0))
    return PassageMemory(qwen, cfg or config()), Tokenizer()


def test_gradients_and_multicell_reading():
    cfg=config()
    model,tok=tiny(cfg)
    try:
        content, keys, owners, _=model.write(tok,['Anna carried mushrooms.', 'Boris carried nuts.'])
        assert content.shape == (2,2,16)
        assert keys.shape == (2,8)
        memory=model.memory(content,[0,1])
        assert memory.values.shape==(1,4,16)
        scores=model.scores(model.query(tok,'What did Anna carry?'),keys)
        loss=retrieval_loss(scores,torch.tensor([0]))+answer_loss(model,tok,'What did Anna carry?','A',memory)
        loss.backward()
        for module in [model.writer,model.key_encoder,model.question,model.readers]:
            assert any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters())
        assert all(p.grad is None for p in model.qwen.parameters())
        assert model._active_memory is None
        h=torch.randn(1,3,32)
        r=model.readers['0']
        torch.testing.assert_close(r(h,memory),r(h,model.memory(content,[1,0])),atol=1e-6,rtol=1e-5)
        assert not torch.allclose(r(h,memory),r(h,model.memory(content+torch.randn_like(content),[0,1])))
        generate(model,tok,'Question?',memory)
        assert model._active_memory is None
    finally:
        model.close()


def test_search_loss_trains_keys_and_queries_independently_of_content():
    model,tok=tiny()
    try:
        _,keys,_,_=model.write(tok,['Anna carried mushrooms.', 'Boris carried nuts.'])
        scores=model.scores(model.query(tok,'What did Anna carry?'),keys)
        retrieval_loss(scores,torch.tensor([0])).backward()
        for module in (model.key_encoder,model.question):
            assert any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters())
        assert all(p.grad is None for p in model.writer.parameters())
        assert all(p.grad is None for p in model.readers.parameters())
        assert all(p.grad is None for p in model.qwen.parameters())
    finally:
        model.close()


def test_index_exact_hnsw_persistence_and_validation(tmp_path):
    faiss.omp_set_num_threads(1)
    keys=np.random.default_rng(42).normal(size=(200,16)).astype('float32')
    exact=SearchIndex(keys,'exact')
    ann=SearchIndex(keys,'hnsw',ef_search=200)
    ei,ed,_=exact.search(keys[:12],4)
    hi,hd,_=ann.search(keys[:12],4)
    np.testing.assert_array_equal(ei,hi)
    np.testing.assert_allclose(ed,hd,atol=1e-6)
    assert np.array_equal(ei[:,0],np.arange(12))
    ann.save(tmp_path/'index.faiss')
    restored=SearchIndex.load(tmp_path/'index.faiss')
    np.testing.assert_array_equal(restored.search(keys[:12],4)[0],hi)
    assert exact.search(keys[:1],300)[0].shape==(1,200)
    with pytest.raises(ValueError):
        exact.search(np.zeros((1,16)),1)
    with pytest.raises(ValueError):
        SearchIndex([[float('nan'),1]])


def fixture_data(tmp_path):
    raw=tmp_path/'raw';raw.mkdir()
    for split,n in [('train',12),('dev',3)]:
        rows=[]
        for i in range(n):
            for j in range(6):
                rows.append(dict(id=f'{split}-{i}-{j}',context_id=f'{split}-{i}',
                    context=f'{split} passage {i}: Anna carried mushrooms and Boris carried nuts.',
                    domain='fiction',question=f'Question {j} about passage {i}?',
                    answers=['mushrooms','nuts','berries','Not enough information'],
                    correct_answer_id=0 if j<5 else 3,
                    question_type='Factual' if j<5 else 'Unanswerable'))
        # Distinct ID for an identical passage: must be merged before splitting.
        if split=='train':
            rows.append(dict(rows[0],id='duplicate-question',context_id='duplicate-passage'))
        (raw/(split+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows))
    output=tmp_path/'data'
    manifest=prepare(raw,output,size=4,validation_fraction=.25)
    return output,manifest


def test_passage_split_question_holdout_and_integrity(tmp_path):
    data,meta=fixture_data(tmp_path)
    assert meta['removed']['official_train']['merged_duplicate_passages']==1
    texts=[]
    for split in ['train','validation','test']:
        rows=read_split(data,split)
        texts.append({p for r in rows for p in r['paragraphs']})
        regular={q['id'] for r in rows for q in r['questions']}
        probe={q['id'] for r in rows for q in r['probe_questions']}
        assert not regular&probe
        if split=='train':
            assert probe
        assert all(q['answer_text']!='Not enough information' for r in rows for q in r['questions'])
    assert not texts[0]&texts[1] and not texts[0]&texts[2]
    with pytest.raises(FileExistsError):
        prepare(tmp_path/'raw',data)
    with (data/'train.jsonl').open('a') as f:
        f.write('\n')
    with pytest.raises(ValueError,match='corrupt'):
        read_split(data,'train')


def test_train_bank_evaluate_and_stale_index(tmp_path,monkeypatch):
    data,_=fixture_data(tmp_path)
    cfg=config()
    config_path=tmp_path/'config.json';config_path.write_text(json.dumps(cfg))
    monkeypatch.setattr(run,'load_model',tiny)
    monkeypatch.setattr(bank,'load_model',tiny)
    train_dir=tmp_path/'train'
    args=Namespace(data_dir=data,output=train_dir,config=config_path,device='cpu',resume=None)
    run.train(args)
    cp=train_dir/'best.pt'
    assert cp.exists()
    rows=[json.loads(l) for l in (train_dir/'train.jsonl').read_text().splitlines()]
    assert len(rows)==2 and all(r['questions']==3 for r in rows)
    loaded=torch.load(cp,weights_only=True)
    assert any(k.startswith('key_encoder.') for k in loaded['model_state'])
    build_args=Namespace(data_dir=data,output=tmp_path/'bank',checkpoint=cp,device='cpu',split='test',question_set='regular')
    bank.build(build_args)
    stored,meta=bank.load_bank(build_args.output,cp,data)
    assert meta['search_width']==8
    assert len(set(stored['owners']))==3
    eval_args=Namespace(data_dir=data,checkpoint=cp,bank=build_args.output,output=tmp_path/'eval',
        device='cpu',conditions='hnsw,exact,oracle,null,shuffled,oracle_text',ef_search=100,top_k=2,limit_questions=2)
    bank.evaluate(eval_args)
    report=json.loads((eval_args.output/'report.json').read_text())
    assert report['complete'] and len(report['metrics'])==6
    assert all(v['count']==2 for v in report['metrics'].values())
    assert report['retrieval']['ann_overlap_with_exact_at_k']==1
    baseline_args=Namespace(data_dir=data,output=tmp_path/'baseline',config=config_path,device='cpu',
        split='validation',question_set='regular',limit_questions=1)
    bank.baseline(baseline_args)
    assert json.loads((baseline_args.output/'report.json').read_text())['metrics']['no_source']['count']==1
    with cp.open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError,match='Stale'):
        bank.load_bank(build_args.output,cp,data)


def test_progress_continues_automatically_and_preserves_training_sequence(tmp_path,monkeypatch):
    import progress
    monkeypatch.setattr(progress,'generate',lambda *args:'A. explanation')
    data,_=fixture_data(tmp_path)
    monkeypatch.setattr(run,'load_model',tiny)
    cfg=config();cfg.update(steps=4,progress_every=2,validation_every=1)
    cfg_path=tmp_path/'config.json';cfg_path.write_text(json.dumps(cfg))
    out=tmp_path/'reviewed'
    args=Namespace(data_dir=data,output=out,config=cfg_path,device='cpu',resume=None)
    run.train(args)
    assert torch.load(out/'last.pt',weights_only=True)['step']==4
    assert (out/'step-000004.pt').exists()
    assert json.loads((out/'training-status.json').read_text())['event']=='completed'
    snapshot=(out/'step-000002.pt').read_bytes()
    report2=json.loads((out/'progress-000002.json').read_text())
    assert report2['passages']==3
    assert report2['questions']==2
    assert all(v['count']==2 and v['correct']==2 and v['strict_correct']==0 and v['invalid']==2
               for v in report2['metrics'].values())
    assert set(report2['metrics'])=={'retrieved','oracle','null','foreign','oracle_text'}
    assert report2['scope']=='exact search over all validation passages'
    args.resume=out/'last.pt'
    run.train(args)
    assert torch.load(out/'last.pt',weights_only=True)['step']==4
    assert (out/'step-000002.pt').read_bytes()==snapshot
    report4=json.loads((out/'progress-000004.json').read_text())
    assert report2['question_ids']==report4['question_ids']
    assert report4['scoring_version']=='leading-option-v1'
    assert report4['change_since_previous']['previous_step']==2
    assert 'oracle_answer_ce' in report4
    rows=[json.loads(l) for l in (out/'train.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows]==[1,2,3,4]
    # Reviews/resume must not change the training RNG sequence or final weights.
    cfg['progress_every']=4;cfg_path.write_text(json.dumps(cfg))
    other=tmp_path/'continuous'
    run.train(Namespace(data_dir=data,output=other,config=cfg_path,device='cpu',resume=None))
    paused=torch.load(out/'last.pt',weights_only=True)['model_state']
    continuous=torch.load(other/'last.pt',weights_only=True)['model_state']
    for key in paused:
        torch.testing.assert_close(paused[key],continuous[key],rtol=0,atol=0)


def test_interrupted_review_retried_before_training(tmp_path,monkeypatch):
    data,_=fixture_data(tmp_path)
    monkeypatch.setattr(run,'load_model',tiny)
    cfg=config();cfg.update(steps=4,progress_every=2)
    cfg_path=tmp_path/'config.json';cfg_path.write_text(json.dumps(cfg))
    out=tmp_path/'train'
    args=Namespace(data_dir=data,output=out,config=cfg_path,device='cpu',resume=None)
    real_review=run.review
    def fail_review(*args):
        raise RuntimeError('interrupted diagnostic')
    monkeypatch.setattr(run,'review',fail_review)
    with pytest.raises(RuntimeError,match='interrupted diagnostic'):
        run.train(args)
    assert torch.load(out/'last.pt',weights_only=True)['step']==2
    def review_with_legacy_first_report(*review_args):
        report=real_review(*review_args)
        if review_args[-1]==2:
            path=out/'progress-000002.json'
            legacy=json.loads(path.read_text());legacy.pop('scoring_version')
            path.write_text(json.dumps(legacy))
        return report
    monkeypatch.setattr(run,'review',review_with_legacy_first_report)
    args.resume=out/'last.pt'
    run.train(args)
    assert (out/'progress-000002.json').exists()
    assert torch.load(out/'last.pt',weights_only=True)['step']==4
    assert (out/'step-000004.pt').exists()
    new_report=json.loads((out/'progress-000004.json').read_text())
    assert new_report['change_since_previous']['correct_answers'] is None
    assert 'Scoring rules changed' in new_report['change_since_previous']['accuracy_comparison_note']


@pytest.mark.parametrize('prediction,choice,correct,strict,valid', [
    ('A','A',True,True,True),
    (' a \n','A',True,True,True),
    ('A. one hour','A',True,False,False),
    ('A.','A',True,False,False),
    ('A) mushrooms','A',True,False,False),
    ('A\n\n</think>\n\nA','A',True,False,False),
    ('B. one hour','B',False,False,False),
    ('AB',None,False,False,False),
    ('Apple',None,False,False,False),
    ('The answer is A',None,False,False,False),
    ('',None,False,False,False),
])
def test_leading_option_scoring(prediction,choice,correct,strict,valid):
    from scoring import score_answer,empty_counts,count_answer
    result=score_answer(prediction,'A')
    assert result==dict(prediction=prediction,choice=choice,correct=correct,strict_correct=strict,valid=valid)
    totals=empty_counts();count_answer(totals,result)
    assert totals['correct']==int(correct)
    assert totals['invalid']==int(not valid)
    assert totals['unparsed']==int(choice is None)


def test_bank_uses_shared_option_scoring(monkeypatch):
    monkeypatch.setattr(bank,'generate',lambda *args:'A. one hour')
    result=bank.answer_record(None,None,{'question':'When?', 'answers':['A']},None)
    assert result['correct'] and not result['valid'] and not result['strict_correct']



def plateau_report(step,loss=2.,hit=.25,correct=20,version='leading-option-v1'):
    return dict(step=step,complete=True,scoring_version=version,question_ids=['fixed-sample'],questions=100,
        retrieval=dict(loss=loss,hit_at_1=hit,hit_at_k=hit),oracle_answer_ce=2.,
        metrics=dict(oracle=dict(correct=correct),retrieved=dict(correct=correct)),
        retrieved_minus_null=0.,retrieved_minus_foreign=0.)


def test_early_stopping_thresholds_and_scoring_reset(tmp_path):
    from early_stopping import DEFAULTS,decide
    for step,loss in enumerate([2.,1.999,1.998,1.997],1):
        (tmp_path/f'progress-{step:06d}.json').write_text(json.dumps(plateau_report(step,loss)))
    assert not decide(tmp_path,3,DEFAULTS)['stop']
    state=decide(tmp_path,4,DEFAULTS)
    assert state['stop'] and state['reviews_without_improvement']==3
    # A meaningful search improvement is enough even with flat answer accuracy.
    (tmp_path/'progress-000004.json').write_text(json.dumps(plateau_report(4,1.95)))
    state=decide(tmp_path,4,DEFAULTS)
    assert not state['stop'] and state['improved_metrics']==['retrieval_loss']
    # Improvements are compared to best, not rebounds from a worse prior review.
    (tmp_path/'progress-000005.json').write_text(json.dumps(plateau_report(5,2.1)))
    (tmp_path/'progress-000006.json').write_text(json.dumps(plateau_report(6,2.)))
    assert decide(tmp_path,6,DEFAULTS)['reviews_without_improvement']==2
    (tmp_path/'progress-000007.json').write_text(json.dumps(plateau_report(7,version='new-rule')))
    state=decide(tmp_path,7,DEFAULTS)
    assert not state['stop'] and state['baseline_step']==7


def test_automatic_early_stop_and_resume_does_not_reset_patience(tmp_path,monkeypatch):
    data,_=fixture_data(tmp_path)
    monkeypatch.setattr(run,'load_model',tiny)
    def fixed_review(model,tok,data,out,step):
        report=plateau_report(step)
        (out/f'progress-{step:06d}.json').write_text(json.dumps(report))
        return report
    monkeypatch.setattr(run,'review',fixed_review)
    cfg=config();cfg.update(steps=6,progress_every=1,early_stopping_patience=2)
    cfg_path=tmp_path/'config.json';cfg_path.write_text(json.dumps(cfg))
    out=tmp_path/'train'
    args=Namespace(data_dir=data,output=out,config=cfg_path,device='cpu',resume=None)
    run.train(args)
    assert torch.load(out/'last.pt',weights_only=True)['step']==3
    status=json.loads((out/'training-status.json').read_text())
    assert status['event']=='early_stopped'
    assert status['early_stopping']['reviews_without_improvement']==2
    assert not (out/'step-000004.pt').exists()
    old_log=(out/'train.jsonl').read_text()
    args.resume=out/'last.pt'
    run.train(args)
    assert (out/'train.jsonl').read_text()==old_log
    assert torch.load(out/'last.pt',weights_only=True)['step']==3
