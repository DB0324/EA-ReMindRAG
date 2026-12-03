#!/usr/bin/env python3
"""Stage 2 exploratory memory reranking; run from ReMindRAG project root.
No graph training, no original checkpoint writes. Default: rank only, no LLM calls.
--evaluate: same answer prompt and judge as stage 1, count all new successful calls.
"""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
import ea_remindrag_stage1 as s1
import phase4_pipeline as p4

ARMS={'dense3':(3,0.),'dense5':(5,0.),'memory_rank3':(3,.15),'memory_rank5':(5,.15)}

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def rank(titles,dense,mem,k,beta):
    return sorted(titles,key=lambda t: (-(dense[t]+beta*mem.get(t,0.)),titles.index(t)))[:k]

def alignment(q,v):
    v=np.asarray(v,dtype=np.float64)
    require(v.shape==q.shape and np.isfinite(v).all(),'Invalid edge vector')
    return float(np.clip(np.dot(q,v),0.,1.))

def memory_scores(q, relations, connections, chunks):
    """Maximum query-aligned edge memory on a chunk connection or relation
    incident on its connected entity. No LLM, DFS threshold or gold labels.
    This is a new soft reranking heuristic, not official ReMindRAG replay.
    """
    incident={}; scores={str(k):0. for k in chunks}; active={'relation':0,'connection':0}
    for meta,v in relations:
        a=alignment(q,v); active['relation']+=int(a>1e-8)
        for field in ('subject_entity_id','object_entity_id'):
            entity=str(meta[field]); incident[entity]=max(incident.get(entity,0.),a)
    for meta,v in connections:
        a=alignment(q,v); active['connection']+=int(a>1e-8)
        cid=str(meta['chunk_id']); entity=str(meta['entity_id'])
        require(cid in scores,'Connection points to missing chunk '+cid)
        scores[cid]=max(scores[cid],a,incident.get(entity,0.))
    return scores,active

def worker(src):
    import chromadb
    from chromadb.config import Settings
    q=np.asarray(json.load(sys.stdin),dtype=np.float64)
    require(q.ndim==1 and np.isfinite(q).all() and np.linalg.norm(q)>0,'Invalid query')
    q=q/np.linalg.norm(q)
    with tempfile.TemporaryDirectory(prefix='ea_stage2_') as td:
        dst=Path(td)/'db'; shutil.copytree(src,dst)
        c=chromadb.PersistentClient(path=str(dst),settings=Settings(anonymized_telemetry=False))
        ch=c.get_collection('chunk').get(include=['documents'])
        chunks=dict(zip(ch['ids'],ch['documents']))
        def fetch(name):
            d=c.get_collection(name).get(include=['metadatas','embeddings'])
            if not d['ids']: return []
            require(d['embeddings'] is not None and len(d['embeddings'])==len(d['ids']),'Missing '+name+' embeddings')
            return list(zip(d['metadatas'],d['embeddings']))
        scores,active=memory_scores(q,fetch('relation'),fetch('connection'),chunks)
        return {'chunks':chunks,'scores':scores,'active':active}

def tests():
    q=np.array([1.,0.]); zero=np.zeros(2)
    rel=[({'subject_entity_id':'a','object_entity_id':'b'},np.array([.6,.2]))]
    conn=[({'entity_id':'a','chunk_id':'1'},zero),({'entity_id':'c','chunk_id':'2'},np.array([.2,.1])),({'entity_id':'d','chunk_id':'3'},np.array([-.3,.1]))]
    scores,active=memory_scores(q,rel,conn,{'1':'A','2':'B','3':'C'})
    assert np.allclose([scores['1'],scores['2'],scores['3']],[.6,.2,0.])
    assert active=={'relation':1,'connection':1}
    titles=['A','B','C']; d={'A':.7,'B':.65,'C':.4}; m={'B':.8}
    assert rank(titles,d,m,1,0.)==['A']
    assert rank(titles,d,m,1,.15)==['B']
    assert rank(titles,d,{},2,.15)==rank(titles,d,{},2,0.)
    assert rank(titles,dict.fromkeys(titles,.5),{},3,.15)==titles
    print('6 stage 2 unit checks PASS',flush=True)

def dbhash(folder):
    return s1.digest({str(p.relative_to(folder)):s1.sha(p) for p in sorted(folder.rglob('*')) if p.is_file()})

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--limit',type=int,default=20); ap.add_argument('--verify-only',action='store_true'); ap.add_argument('--evaluate',action='store_true'); ap.add_argument('--worker',help=argparse.SUPPRESS); args=ap.parse_args()
    if args.worker: print(json.dumps(worker(Path(args.worker)),ensure_ascii=False)); return
    tests(); root=Path.cwd().resolve(); data=root/'artifacts/data/prepared/main_independent.json'; cfg=root/'repro/configs/hotpot.yaml'; base=root/'artifacts/official_experiments_v1/main_independent'; prior=root/'artifacts/ea_remindrag/stage1_dev_v1'; out=root/'artifacts/ea_remindrag/stage2_soft_rank_v1'
    rows=s1.read(data); order=s1.read(prior/'manifest.json')['order']; require(len(rows)==len({r['_id'] for r in rows})==100 and sorted(order)==list(range(100)),'Invalid dataset or sample order'); require(1<=args.limit<=100,'Limit must be 1..100')
    for i in order[:args.limit]:
        folder=base/rows[i]['_id']/'R1'; marker=s1.read(folder/'training_record.json'); require(marker['status']=='complete' and marker['id']==rows[i]['_id'] and (folder/'chroma_data/chroma.sqlite3').is_file(),'Bad R1 checkpoint')
    if args.verify_only: print('Dataset, sample order and selected R1 checkpoints verified. No model calls.'); return
    import fcntl
    from repro.core.experiment_engine import ExperimentEngine
    from repro.scripts.compare import exact_match,f1_score
    out.mkdir(parents=True,exist_ok=True); lock=(out/'.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sources=[data,cfg,Path(__file__),Path(s1.__file__),Path(p4.__file__),root/'repro/core/embeddings.py',root/'repro/adapter.py',prior/'manifest.json']; signature=s1.digest({str(p):s1.sha(p) for p in sources})
    manifest={'signature':signature,'arms':{k:list(v) for k,v in ARMS.items()},'order':order}
    if (out/'manifest.json').exists(): require(s1.read(out/'manifest.json')==manifest,'Source/config changed: use new output directory')
    else: s1.save(out/'manifest.json',manifest)
    engine=ExperimentEngine(str(cfg),'main_independent'); require(engine.emb.backend=='nomic','Real Nomic embeddings required')
    cachepath=out/'judge_cache.json'; cache=s1.read(cachepath) if cachepath.exists() else {}; oldcache=s1.read(prior/'judge_cache.json') if (prior/'judge_cache.json').exists() else {}
    rankings=[]; predictions=[]; audits=[]
    for pos,i in enumerate(order[:args.limit],1):
        row=rows[i]; ident=row['_id']; docs=s1.docs_for(row); titles=list(docs); question=row['question']; source=base/ident/'R1/chroma_data'; folder=out/'records'/ident; featurepath=folder/'features.json'; checkpoint=dbhash(source)
        if featurepath.exists():
            f=s1.read(featurepath); require(f['checkpoint']==checkpoint and f['id']==ident,'Stale features'); print(f'{pos}/{args.limit} Q{i}: cached scores',flush=True)
        else:
            print(f'{pos}/{args.limit} Q{i}: compute scores',flush=True); start=time.monotonic(); q=engine.emb.query(question); vectors=engine.emb.encode(['search_document: '+docs[t] for t in titles]); dense=dict(zip(titles,map(float,vectors@q))); dense_ms=(time.monotonic()-start)*1000
            start=time.monotonic(); raw=engine.emb.encode(question); result=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',str(source)],input=json.dumps(raw.tolist()),text=True,capture_output=True,cwd=root); require(result.returncode==0,'Memory worker failed: '+result.stderr[-4000:]+result.stdout[-1000:]); m=json.loads(result.stdout.splitlines()[-1]); memory=dict.fromkeys(titles,0.); unmapped=0
            for cid,text in m['chunks'].items():
                title=s1.map_chunk(text,docs)
                if title is None: unmapped+=1; continue
                memory[title]=max(memory[title],m['scores'][cid])
            mem_ms=(time.monotonic()-start)*1000
            require(dbhash(source)==checkpoint,'Source checkpoint changed during scan')
            f={'id':ident,'checkpoint':checkpoint,'dense':dense,'memory':memory,'active':m['active'],'unmapped_chunks':unmapped,'dense_ms':dense_ms,'memory_ms_instrumented':mem_ms}; s1.save(featurepath,f)
        selected={}
        for arm,(k,beta) in ARMS.items():
            picked=rank(titles,f['dense'],f['memory'],k,beta); evidence,included=s1.pack(picked,docs); selected[arm]=included
            # Only evaluation uses the gold support labels.
            gold_docs={t for t,_ in row['supporting_facts']}; require(bool(gold_docs),'Missing supporting facts')
            rec={'id':ident,'index':i,'arm':arm,'titles':included,'recall':len(gold_docs&set(included))/len(gold_docs),'complete':int(gold_docs<=set(included)),'context_chars':len(evidence),'retrieval_ms_instrumented':f['dense_ms']+(f['memory_ms_instrumented'] if beta else 0.)}; rankings.append(rec)
            if not args.evaluate: continue
            path=folder/(arm+'.json'); gold=row['answer']; prompt='Question: '+question+'\n\nEvidence:\n'+(evidence or '(none)')+'\n\nAnswer:'
            if path.exists():
                prediction=s1.read(path); require(prediction['checkpoint']==checkpoint and prediction['titles']==included and prediction['question']==question,'Stale prediction'); predictions.append(prediction); continue
            # Reuse only exact stage-1 dense5 input under unchanged stage-1 source/config.
            # Simpler and safer: execute a fresh matched answer call for every new arm.
            start=time.monotonic(); ans=engine.adapter.complete([{'role':'system','content':s1.SYSTEM},{'role':'user','content':prompt}],stage='ea_stage2_answer',max_tokens=256); answer_ms=(time.monotonic()-start)*1000; tokens=(ans.usage or {}).get('total_tokens'); require(isinstance(tokens,int) and tokens>0,'Missing inference token count')
            key=p4.digest(p4.triple(question,ans.text,gold)); ev_tokens=0
            judgement=cache.get(key,oldcache.get(key));
            if judgement is None:
                ex=engine.adapter.complete([{'role':'user','content':s1.EXTRACT.format(question=question,prediction=ans.text)}],stage='ea_stage2_extract',max_tokens=256)
                judge=engine.adapter.complete([{'role':'user','content':s1.JUDGE.format(question=question,gold=gold,extracted=ex.text)}],stage='ea_stage2_judge',max_tokens=256)
                sem=p4.binary(judge.text); require(sem is not None,'Invalid judge output'); judgement={'extracted':ex.text,'semantic':sem}; ev_tokens=sum((x.usage or {}).get('total_tokens',0) for x in (ex,judge))
            require(p4.binary(judgement['semantic']) is not None,'Invalid cached semantic label'); cache[key]=judgement; s1.save(cachepath,cache)
            prediction={**rec,'checkpoint':checkpoint,'question':question,'answer':ans.text,'gold':gold,'extracted':judgement['extracted'],'semantic':p4.binary(judgement['semantic']),'extracted_em':float(exact_match(judgement['extracted'],gold)),'extracted_f1':float(f1_score(judgement['extracted'],gold)),'tokens':tokens,'evaluation_tokens_new':ev_tokens,'answer_ms':answer_ms}; s1.save(path,prediction); predictions.append(prediction)
        audits.append({'index':i,'id':ident,'positive_memory_docs':sum(v>1e-8 for v in f['memory'].values()),'positive_relation_edges':f['active']['relation'],'positive_connection_edges':f['active']['connection'],'unmapped_chunks':f['unmapped_chunks'],'top3_changed':int(set(selected['dense3'])!=set(selected['memory_rank3'])),'top5_changed':int(set(selected['dense5'])!=set(selected['memory_rank5']))})
    def summarize(records,evaluate=False):
        summary=[]
        for arm in ARMS:
            ds=[d for d in records if d['arm']==arm]; require(len(ds)==args.limit,'Incomplete '+arm); mean=lambda k:float(np.mean([d[k] for d in ds])); record={'arm':arm,'n':len(ds),'support_recall_pct':100*mean('recall'),'complete_support_pct':100*mean('complete'),'avg_docs':float(np.mean([len(d['titles']) for d in ds])),'avg_context_chars':mean('context_chars'),'avg_retrieval_ms_instrumented':mean('retrieval_ms_instrumented')}
            if evaluate: record.update(semantic_pct=100*mean('semantic'),extracted_em_pct=100*mean('extracted_em'),extracted_f1_pct=100*mean('extracted_f1'),avg_inference_tokens=mean('tokens'),avg_answer_ms=mean('answer_ms'),new_evaluation_tokens=sum(d['evaluation_tokens_new'] for d in ds))
            summary.append(record)
        return summary
    p4.write_csv(out/'ranking_summary.csv',summarize(rankings)); p4.write_csv(out/'memory_audit.csv',audits); s1.save(out/'rankings.json',rankings)
    print('\n===== STAGE 2 RETRIEVAL ====='); print((out/'ranking_summary.csv').read_text()); print('Questions with positive document memory:',sum(a['positive_memory_docs']>0 for a in audits)); print('Top3 membership changed:',sum(a['top3_changed'] for a in audits)); print('Top5 membership changed:',sum(a['top5_changed'] for a in audits))
    if args.evaluate:
        p4.write_csv(out/'evaluation_summary.csv',summarize(predictions,True)); s1.save(out/'predictions.json',predictions); print('\n===== STAGE 2 ANSWER EVALUATION ====='); print((out/'evaluation_summary.csv').read_text()); pairs=[]
        by={(d['id'],d['arm']):d for d in predictions}
        for k in (3,5):
            a=[by[rows[i]['_id'],f'dense{k}'] for i in order[:args.limit]]; b=[by[rows[i]['_id'],f'memory_rank{k}'] for i in order[:args.limit]]; up=sum(x['semantic']==0 and y['semantic']==1 for x,y in zip(a,b)); down=sum(x['semantic']==1 and y['semantic']==0 for x,y in zip(a,b)); pairs.append({'k':k,'improved':up,'worsened':down,'semantic_delta_pp':100*(up-down)/len(a),'token_reduction_pct':100*(1-sum(y['tokens'] for y in b)/sum(x['tokens'] for x in a))})
        p4.write_csv(out/'paired_comparison.csv',pairs); print((out/'paired_comparison.csv').read_text())
    print('STAGE 2 COMPLETE — development only; same-query learned memory; historical training costs excluded; retrieval times include instrumentation; no original checkpoint modified.')
if __name__=='__main__': main()
