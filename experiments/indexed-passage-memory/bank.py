"""Build a checkpoint-specific memory/index, compare retrieval and internal reading."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
import faiss

from index import SearchIndex
from model import generate
from prepare import read_split, digest, dump
from run import load_model, validate, provenance
from paths import DEFAULT_DATA

FORMAT = 'indexed-passage-bank-3'


def flatten(data, question_set='questions'):
    passages, questions = [], []
    for group in data:
        offset = len(passages)
        passages.extend(group['paragraphs'])
        questions.extend(dict(q, owner=offset+q['paragraph'], group_id=group['id'])
                         for q in group[question_set])
    return passages, questions


def checkpoint_model(args):
    cp = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if cp.get('format') != 'indexed-passage-memory-3':
        raise ValueError('Expected new indexed-passage checkpoint')
    if cp['manifest_sha256'] != digest(args.data_dir/'manifest.json'):
        raise ValueError('Checkpoint/data mismatch')
    model,tok = load_model(cp['config'],args.device)
    model.load_trainable_state_dict(cp['model_state'])
    return model.eval(),tok


@torch.no_grad()
def build(args):
    data=read_split(args.data_dir,args.split)
    passages,questions=flatten(data)
    if args.question_set == 'probe':
        _,questions=flatten(data,'probe_questions')
    if not questions:
        raise ValueError('No questions for requested split/set')
    args.output.mkdir(parents=True,exist_ok=False)
    model,tok=checkpoint_model(args)
    cfg=model.settings
    faiss.omp_set_num_threads(cfg['index_threads'])
    try:
        started=time.perf_counter()
        contents,keys,owners=[],[],[]
        for owner,p in enumerate(passages):
            c,k,_,_=model.write(tok,[p])
            contents.append(c.cpu());keys.append(k.cpu())
            owners.extend([owner]*len(c))
            if (owner+1)%20==0:
                print(json.dumps(dict(encoded_passages=owner+1)),flush=True)
        content=torch.cat(contents)
        search_keys=torch.cat(keys).float()
        encode_seconds=time.perf_counter()-started
        payload=dict(format=FORMAT,checkpoint_sha256=digest(args.checkpoint),
            manifest_sha256=digest(args.data_dir/'manifest.json'),split=args.split,
            question_set=args.question_set,content=content,keys=search_keys,
            owners=owners,passages=passages,questions=questions)
        torch.save(payload,args.output/'bank.pt')
        hnsw=SearchIndex(search_keys.numpy(),'hnsw',cfg['hnsw_m'],cfg['ef_construction'],cfg['ef_search'])
        exact=SearchIndex(search_keys.numpy(),'exact')
        hnsw.save(args.output/'hnsw.faiss');exact.save(args.output/'exact.faiss')
        meta=dict(format=FORMAT,**provenance(args,cfg),checkpoint_sha256=payload['checkpoint_sha256'],
            split=args.split,question_set=args.question_set,passages=len(passages),questions=len(questions),
            records=len(content),search_width=search_keys.shape[1],encode_seconds=encode_seconds,
            hnsw_build_seconds=hnsw.build_seconds,exact_build_seconds=exact.build_seconds,
            content_bytes=content.numel()*content.element_size(),key_bytes=search_keys.numel()*search_keys.element_size(),
            source_text_bytes=sum(len(p.encode()) for p in passages),
            files={name:dict(bytes=(args.output/name).stat().st_size,sha256=digest(args.output/name))
                   for name in ['bank.pt','hnsw.faiss','exact.faiss']})
        dump(args.output/'manifest.json',meta)
        print(json.dumps(meta,indent=2))
    finally:
        model.close()


def load_bank(directory,checkpoint,data_dir):
    meta=json.loads((directory/'manifest.json').read_text())
    if meta['checkpoint_sha256']!=digest(checkpoint) or meta['manifest_sha256']!=digest(data_dir/'manifest.json'):
        raise ValueError('Stale bank/index: checkpoint or dataset changed; rebuild')
    for name,value in meta['files'].items():
        if digest(directory/name)!=value['sha256']:
            raise ValueError('Bank/index integrity mismatch')
    bank=torch.load(directory/'bank.pt',map_location='cpu',weights_only=True)
    if bank['format']!=FORMAT:
        raise ValueError('Wrong bank format')
    return bank,meta


def answer_record(model,tok,q,memory,source=None):
    text=generate(model,tok,q['question'],memory,source)
    normalized=text.strip().upper()
    return dict(prediction=text,correct=normalized==q['answers'][0],
                valid=normalized in ('A','B','C','D'))


@torch.no_grad()
def baseline(args):
    data=read_split(args.data_dir,args.split)
    passages,qs=flatten(data,'probe_questions' if args.question_set=='probe' else 'questions')
    if not qs:
        raise ValueError('No questions')
    cfg=json.loads(args.config.read_text());validate(cfg)
    torch.manual_seed(cfg['seed'])
    args.output.mkdir(parents=True,exist_ok=False)
    model,tok=load_model(cfg,args.device)
    model.eval()
    totals=defaultdict(lambda:dict(count=0,correct=0,invalid=0))
    try:
        with (args.output/'predictions.jsonl').open('w',buffering=1) as stream:
            for q in qs[:args.limit_questions or None]:
                for condition,source in [('oracle_text',passages[q['owner']]),('no_source',None)]:
                    result=answer_record(model,tok,q,None,source)
                    row=dict(question_id=q['id'],condition=condition,**result)
                    stream.write(json.dumps(row)+'\n')
                    stat=totals[condition];stat['count']+=1;stat['correct']+=result['correct'];stat['invalid']+=not result['valid']
        dump(args.output/'report.json',dict(**provenance(args,cfg),split=args.split,
            question_set=args.question_set,metrics=dict(totals),complete=True))
    finally:
        model.close()


@torch.no_grad()
def evaluate(args):
    bank,meta=load_bank(args.bank,args.checkpoint,args.data_dir)
    conditions=args.conditions.split(',')
    if len(set(conditions))!=len(conditions) or not set(conditions)<=set(['hnsw','exact','oracle','null','shuffled','oracle_text']):
        raise ValueError('Invalid conditions')
    args.output.mkdir(parents=True,exist_ok=False)
    model,tok=checkpoint_model(args)
    faiss.omp_set_num_threads(model.settings['index_threads'])
    ann=SearchIndex.load(args.bank/'hnsw.faiss')
    exact=SearchIndex.load(args.bank/'exact.faiss')
    ann.index.hnsw.efSearch=args.ef_search or model.settings['ef_search']
    k=args.top_k or model.settings['top_k']
    qs=bank['questions'][:args.limit_questions or None]
    if not qs:
        raise ValueError('Empty evaluation')
    totals=defaultdict(lambda:dict(count=0,correct=0,invalid=0))
    hits=defaultdict(float);timings=defaultdict(list)
    try:
        with (args.output/'predictions.jsonl').open('w',buffering=1) as stream, (args.output/'retrieval.jsonl').open('w',buffering=1) as search_log:
            for q in qs:
                start=time.perf_counter()
                query=model.query(tok,q['question']).float().cpu().numpy()[None,:]
                timings['query_encode_seconds'].append(time.perf_counter()-start)
                hi,_,ht=ann.search(query,k);ei,_,et=exact.search(query,k)
                hi,ei=hi[0].tolist(),ei[0].tolist()
                timings['hnsw_search_seconds'].append(ht);timings['exact_search_seconds'].append(et)
                overlap=len(set(hi)&set(ei))/len(ei)
                hits['ann_overlap_with_exact_at_k']+=overlap
                for name,ids in [('hnsw',hi),('exact',ei)]:
                    hits[name+'_source_hit_at_1']+=bank['owners'][ids[0]]==q['owner']
                    hits[name+'_source_hit_at_k']+=any(bank['owners'][i]==q['owner'] for i in ids)
                positive=[i for i,o in enumerate(bank['owners']) if o==q['owner']]
                # Foreign contents only. Preserve count, with deterministic sampling.
                foreign=[i for i,o in enumerate(bank['owners']) if o!=q['owner']]
                if 'shuffled' in conditions and len(foreign)<len(hi):
                    raise ValueError('Not enough foreign records for length-matched control')
                shuffled=random.Random(str(model.settings['seed'])+q['id']).sample(foreign,len(hi)) if len(foreign)>=len(hi) else []
                selected=dict(hnsw=hi,exact=ei,oracle=positive,null=[],shuffled=shuffled,oracle_text=[])
                search_log.write(json.dumps(dict(question_id=q['id'],owner=q['owner'],hnsw=hi,exact=ei,
                    overlap=overlap,hnsw_seconds=ht,exact_seconds=et))+'\n')
                for condition in conditions:
                    ids=selected[condition]
                    source=bank['passages'][q['owner']] if condition=='oracle_text' else None
                    memory=model.memory(bank['content'],sorted(ids)) if ids else None
                    start=time.perf_counter()
                    result=answer_record(model,tok,q,memory,source)
                    if args.device.startswith('cuda'):
                        torch.cuda.synchronize()
                    elapsed=time.perf_counter()-start
                    timings[condition+'_answer_seconds'].append(elapsed)
                    stat=totals[condition];stat['count']+=1;stat['correct']+=result['correct'];stat['invalid']+=not result['valid']
                    stream.write(json.dumps(dict(question_id=q['id'],condition=condition,selected_records=ids,
                        target=q['answers'][0],read_vectors=len(ids)*model.settings['content_vectors'],
                        **result))+'\n')
        report=dict(**provenance(args,model.settings),bank_manifest_sha256=digest(args.bank/'manifest.json'),
            checkpoint_sha256=digest(args.checkpoint),split=bank['split'],question_set=bank['question_set'],
            questions=len(qs),records=meta['records'],top_k=k,ef_search=ann.index.hnsw.efSearch,
            metrics=dict(totals),retrieval={n:v/len(qs) for n,v in hits.items()},
            timing={n:dict(mean=float(np.mean(v)),p50=float(np.median(v)),p95=float(np.percentile(v,95))) for n,v in timings.items()},
            complete=True)
        dump(args.output/'report.json',report)
        print(json.dumps(report,indent=2))
    finally:
        model.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    for name in ('baseline','build','evaluate'):
        s=sub.add_parser(name)
        s.add_argument('--data-dir',type=Path,default=DEFAULT_DATA)
        s.add_argument('--output',type=Path,required=True)
        s.add_argument('--device',default='cuda')
        if name in ('baseline','build'):
            s.add_argument('--split',choices=['train','validation','test'],default='validation')
            s.add_argument('--question-set',choices=['regular','probe'],default='regular')
        if name!='baseline':
            s.add_argument('--checkpoint',type=Path,required=True)
        else:
            s.add_argument('--config',type=Path,default=Path(__file__).with_name('qwen3-1.7b.json'))
        if name!='build':
            s.add_argument('--limit-questions',type=int,default=0)
        if name=='evaluate':
            s.add_argument('--bank',type=Path,required=True)
            s.add_argument('--top-k',type=int,default=0)
            s.add_argument('--ef-search',type=int,default=0)
            s.add_argument('--conditions',default='hnsw,exact,oracle,null,shuffled,oracle_text')
    a=p.parse_args()
    if any(getattr(a,n,0)<0 for n in ('limit_questions','top_k','ef_search')):
        p.error('Limits and overrides must be nonnegative')
    if a.device.startswith('cuda') and not torch.cuda.is_available():
        p.error('CUDA unavailable')
    dict(baseline=baseline,build=build,evaluate=evaluate)[a.command](a)

if __name__=='__main__':
    main()
