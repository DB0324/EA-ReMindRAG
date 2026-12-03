#!/usr/bin/env python3
"""Frozen single-pass EA-ReMindRAG: fresh 30-question evaluation.
Run in project root with prior stage scripts and official integration available.
No edits to previous code/checkpoints. Only the selected k=3 questions need a new KG/R1.
This evaluates same-query memory reuse on a development-independent sample, not transfer.
"""
from __future__ import annotations
import argparse, fcntl, json, math, os, random, subprocess, sys, time
from pathlib import Path
from statistics import mean
import numpy as np
import ea_remindrag_stage1 as s1
import ea_remindrag_stage2 as s2
import ea_remindrag_stage3 as s3
import ea_remindrag_stage4 as s4
import phase4_pipeline as p4

SPLIT='ea_holdout30'; N=30; SEED=20261201; BETA=.15; GAP=.03
ARMS=('dense3','dense5','full_context','routed_dense','routed_memory')

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def sample(root):
    data=root/'artifacts/data/prepared'; raw=root/'artifacts/data/raw/hotpot_dev_distractor_v1.json'
    old=set()
    for name in ('pilot','main','main_independent'):
        old.update(r['_id'] for r in s1.read(data/(name+'.json')))
    rows=s1.read(raw); require(isinstance(rows,list),'Expected original HotpotQA JSON list')
    pool=[r for r in rows if r['_id'] not in old]
    require(len(pool)>=N and len({r['_id'] for r in pool})==len(pool),'Invalid raw dataset IDs')
    # Sample only by ID; do not select based on gold labels, question type or outcomes.
    chosen=random.Random(SEED).sample(sorted(pool,key=lambda r:r['_id']),N)
    require(len({r['_id'] for r in chosen})==N and not (old&{r['_id'] for r in chosen}),'Overlap')
    for r in chosen:
        require(len(s1.docs_for(r))>=5 and isinstance(r['question'],str) and isinstance(r['answer'],str) and bool(r['supporting_facts']),'Invalid selected row')
    path=data/(SPLIT+'.json')
    if path.exists(): require(s1.read(path)==chosen,'Existing fresh split differs; do not overwrite')
    else: s1.save(path,chosen)
    return chosen,path,raw,len(old)

def worker(root,out,idx,mode):
    # Extend the CLI choice only inside this child process; leave source files intact.
    from repro.scripts import official_experiment as runner
    require(hasattr(runner,'BASE') and callable(runner.main),'Official runner interface changed')
    runner.BASE=out/'official'
    original=argparse.ArgumentParser.add_argument
    def extended(self,*args,**kwargs):
        if '--split' in args and kwargs.get('choices') is not None:
            kwargs['choices']=list(dict.fromkeys([*kwargs['choices'],SPLIT]))
        return original(self,*args,**kwargs)
    argparse.ArgumentParser.add_argument=extended
    try:
        sys.argv=[str(runner.__file__),'--mode',mode,'--split',SPLIT,'--index',str(idx),'--round',str(0 if mode=='build' else 1)]
        runner.main()
    finally: argparse.ArgumentParser.add_argument=original

def verify_marker(path,ident,mode):
    if not path.is_file(): return False
    try:
        d=s1.read(path)
        return (d['status']=='complete' and d['id']==ident and d['mode']==mode and d['round']==(0 if mode=='build' else 1) and (mode!='train' or d['parent_unchanged'] is True) and isinstance(d['statistics']['total_tokens'],int) and (path.parent/'chroma_data/chroma.sqlite3').is_file())
    except (KeyError,ValueError,OSError,TypeError): return False

def get_checkpoint(root,out,idx,ident):
    folder=out/'official'/SPLIT/ident
    for rnd,mode,marker in [(0,'build','build_record.json'),(1,'train','training_record.json')]:
        ck=folder/f'R{rnd}'; path=ck/marker
        if verify_marker(path,ident,mode): continue
        if rnd==0 and (folder/'R1').exists():
            raise RuntimeError('R0 incomplete while R1 exists; inspect isolated checkpoints before recovery: '+str(folder))
        if ck.exists():
            # A malformed completed marker must be inspected instead of silently replaced.
            if path.exists(): raise RuntimeError('Invalid existing marker: '+str(path))
            ck.rename(ck.with_name(ck.name+'_incomplete_'+str(time.time_ns())))
        log=out/'logs'/f'q{idx:03d}_{mode}.log'; log.parent.mkdir(parents=True,exist_ok=True)
        print(f'Q{idx}: {mode} R{rnd}; log {log}',flush=True)
        with log.open('a') as f:
            proc=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',mode,'--index',str(idx)],cwd=root,stdout=f,stderr=subprocess.STDOUT)
        require(proc.returncode==0 and verify_marker(path,ident,mode),'Official operation failed: '+str(log))
    return folder

def plans(titles,dense,memory):
    k,gap=s4.route(titles,dense,GAP)
    d3=s2.rank(titles,dense,memory,3,0.); d5=s2.rank(titles,dense,memory,5,0.)
    return k,gap,{'dense3':d3,'dense5':d5,'full_context':titles,'routed_dense':d3 if k==3 else d5,'routed_memory':s2.rank(titles,dense,memory,3,BETA) if k==3 else d5}

def tests():
    require(s4.GAP==GAP and s3.BETA==BETA and s1.CHAR_BUDGET==12000,'Unexpected frozen configuration')
    t=list('ABCDE'); d=dict(zip(t,[.9,.8,.7,.65,.6])); m=dict.fromkeys(t,0.); m['D']=.9
    k,_,p=plans(t,d,m); assert k==3 and p['routed_dense']==list('ABC') and set(p['routed_memory'])==set('ABD')
    k,_,p=plans(t,{**d,'D':.69},m); assert k==5 and p['routed_dense']==p['routed_memory']==p['dense5']
    s3.tests(); print('Frozen routing checks PASS',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--prepare-only',action='store_true'); ap.add_argument('--limit',type=int,default=N); ap.add_argument('--worker',choices=['build','train'],help=argparse.SUPPRESS); ap.add_argument('--index',type=int,help=argparse.SUPPRESS); a=ap.parse_args()
    root=Path.cwd().resolve(); out=root/'artifacts/ea_remindrag/stage5_holdout_v1'; out.mkdir(parents=True,exist_ok=True)
    if a.worker: worker(root,out,a.index,a.worker); return
    tests(); require(1<=a.limit<=N,'Invalid limit'); lock=(out/'.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows,data,raw,excluded=sample(root); cfgpath=root/'repro/configs/hotpot.yaml'
    sources=[Path(__file__),Path(s1.__file__),Path(s2.__file__),Path(s3.__file__),Path(s4.__file__),Path(p4.__file__),data,raw,cfgpath,root/'repro/core/embeddings.py',root/'repro/adapter.py',root/'repro/scripts/official_experiment.py']
    sources+=sorted((root/'references/ReMindRAG_local/ReMindRag').rglob('*.py'))
    manifest={'split':SPLIT,'n':N,'seed':SEED,'gap':GAP,'beta':BETA,'arms':list(ARMS),'character_budget':s1.CHAR_BUDGET,'excluded_development_ids':excluded,'hashes':{str(p.resolve()):s1.sha(p) for p in sources},'note':'Same-query R1 memory reuse on development-independent questions. Original punishment and enhancement remain unchanged. Graph construction/training only for k=3; no graph for k=5. No claim of held-out related-query transfer.'}
    mf=out/'manifest.json'
    if mf.exists(): require(s1.read(mf)==manifest,'Frozen inputs or source changed; do not mix versions')
    else: s1.save(mf,manifest)
    print(f'Prepared {N} fresh questions; zero overlap with {excluded} previous dataset IDs; threshold={GAP}, beta={BETA}',flush=True)
    if a.prepare_only: print('PREPARE COMPLETE: no model calls'); return
    from repro.config import load_config
    from repro.core.embeddings import EmbeddingModel
    from repro.adapter import OpenAIAdapter
    from repro.scripts.compare import exact_match,f1_score
    cfg=load_config(str(cfgpath)); emb=EmbeddingModel(cfg['embedding']['name'],cfg['embedding']['device']); require(emb.backend=='nomic','Real Nomic embeddings required'); adapter=OpenAIAdapter(cfg['model'],cfg['experiment']['retries'])
    all_records=[]; routes=[]; new_calls=0; new_tokens=0; judge_calls=0; judge_tokens=0
    for idx,row in enumerate(rows[:a.limit]):
        ident=row['_id']; qtext=row['question']; docs=s1.docs_for(row); titles=list(docs); folder=out/'records'/ident; folder.mkdir(parents=True,exist_ok=True); fpath=folder/'features.json'
        if fpath.exists():
            f=s1.read(fpath); require(f['id']==ident and set(f['dense'])==set(titles) and set(f['memory'])==set(titles),'Invalid cached features')
            if f['k']==3:
                ck=get_checkpoint(root,out,idx,ident); require(s2.dbhash(ck/'R1/chroma_data')==f['checkpoint'],'Checkpoint changed')
        else:
            start=time.monotonic(); q=emb.query(qtext); vectors=emb.encode(['search_document: '+docs[t] for t in titles]); dense=dict(zip(titles,map(float,vectors@q))); dense_ms=(time.monotonic()-start)*1000
            k,gap=s4.route(titles,dense,GAP); memory=dict.fromkeys(titles,0.); build_tokens=train_tokens=0; mem_ms=0.; checkpoint=None; active=0; unmapped=0
            if k==3:
                ck=get_checkpoint(root,out,idx,ident); source=ck/'R1/chroma_data'; checkpoint=s2.dbhash(source)
                build_tokens=s1.read(ck/'R0/build_record.json')['statistics']['total_tokens']; train_tokens=s1.read(ck/'R1/training_record.json')['statistics']['total_tokens']
                start=time.monotonic(); rawq=emb.encode(qtext); proc=subprocess.run([sys.executable,str(Path(s2.__file__).resolve()),'--worker',str(source)],input=json.dumps(rawq.tolist()),text=True,capture_output=True,cwd=root)
                require(proc.returncode==0,'Memory scan failed: '+proc.stderr[-3000:]); m=json.loads(proc.stdout.splitlines()[-1]); active=sum(m['active'].values())
                for cid,text in m['chunks'].items():
                    title=s1.map_chunk(text,docs)
                    if title is None: unmapped+=1; continue
                    memory[title]=max(memory[title],m['scores'][cid])
                mem_ms=(time.monotonic()-start)*1000; require(s2.dbhash(source)==checkpoint,'Source changed during scan')
            f={'id':ident,'dense':dense,'memory':memory,'k':k,'gap':gap,'checkpoint':checkpoint,'dense_ms':dense_ms,'memory_ms_instrumented':mem_ms,'active_aligned_edges':active,'unmapped_chunks':unmapped,'build_tokens':build_tokens,'train_tokens':train_tokens}; s1.save(fpath,f)
        k,gap,choices=plans(titles,f['dense'],f['memory']); require(k==f['k'],'Route mismatch'); calls={}
        # Choose all evidence and generate answers before using gold labels.
        for arm in ARMS:
            evidence,included=s1.pack(choices[arm],docs); prompt='Question: '+qtext+'\n\nEvidence:\n'+(evidence or '(none)')+'\n\nReturn the JSON object:'; key=s1.digest([s3.SYSTEM,prompt,512]); path=folder/('call_'+key+'.json')
            if path.exists():
                rec=s1.read(path); require(rec['key']==key and rec['titles']==included,'Cached request mismatch')
            else:
                start=time.monotonic(); ans=adapter.complete([{'role':'system','content':s3.SYSTEM},{'role':'user','content':prompt}],stage='ea_stage5_answer',max_tokens=512); elapsed=(time.monotonic()-start)*1000; tokens=(ans.usage or {}).get('total_tokens'); require(isinstance(tokens,int) and tokens>0,'Missing answer token count')
                parsed=s3.parse(ans.text); gate,valid,reason=s3.gate(parsed,docs,included); answer=(parsed['answer'].strip() or 'Unknown') if parsed else 'Unknown'; rec={'key':key,'titles':included,'raw':ans.text,'answer':answer,'tokens':tokens,'answer_ms':elapsed,'gate_pass':int(gate),'invalid_json':int(parsed is None),'verified_titles':valid}; s1.save(path,rec); new_calls+=1; new_tokens+=tokens
            calls[arm]=rec
        gold=row['answer']; support={t for t,_ in row['supporting_facts']}; require(bool(support),'Empty gold support')
        for arm,c in calls.items():
            key=s1.digest([qtext,c['answer'],gold,s1.JUDGE]); path=folder/('judge_'+key+'.json')
            if path.exists(): ev=s1.read(path)
            else:
                ans=adapter.complete([{'role':'user','content':s1.JUDGE.format(question=qtext,gold=gold,extracted=c['answer'])}],stage='ea_stage5_judge',max_tokens=256); sem=p4.binary(ans.text); require(sem is not None,'Invalid judge response '+ans.text); tokens=(ans.usage or {}).get('total_tokens'); require(isinstance(tokens,int),'Missing evaluation token count'); ev={'semantic':sem,'em':float(exact_match(c['answer'],gold)),'f1':float(f1_score(c['answer'],gold)),'judge_tokens':tokens}; s1.save(path,ev); judge_calls+=1; judge_tokens+=tokens
            selected=set(c['titles']); all_records.append({'id':ident,'index':idx,'arm':arm,**c,**ev,'gold':gold,'support_recall':len(support&selected)/len(support),'complete_support':int(support<=selected),'retrieval_ms_instrumented':0. if arm=='full_context' else f['dense_ms']+(f['memory_ms_instrumented'] if arm=='routed_memory' else 0.),'build_tokens':f['build_tokens'] if arm=='routed_memory' else 0,'train_tokens':f['train_tokens'] if arm=='routed_memory' else 0})
        routes.append({'index':idx,'id':ident,'k':k,'gap':gap,'memory_changed_top3':int(k==3 and set(choices['routed_dense'])!=set(choices['routed_memory'])),'active_aligned_edges':f['active_aligned_edges'],'build_tokens':f['build_tokens'],'train_tokens':f['train_tokens'],'unmapped_chunks':f['unmapped_chunks']}); print(f'{idx+1}/{a.limit}: route k={k}',flush=True)
    summary=[]; by={arm:[r for r in all_records if r['arm']==arm] for arm in ARMS}
    for arm,g in by.items():
        require(len(g)==a.limit,'Incomplete arm'); m=lambda key:mean(r[key] for r in g)
        summary.append({'arm':arm,'n':len(g),'semantic_pct':100*m('semantic'),'em_pct':100*m('em'),'f1_pct':100*m('f1'),'avg_inference_tokens':m('tokens'),'support_recall_pct':100*m('support_recall'),'complete_support_pct':100*m('complete_support'),'avg_docs':mean(len(r['titles']) for r in g),'avg_instrumented_retrieval_ms':m('retrieval_ms_instrumented'),'avg_answer_ms_cached':m('answer_ms'),'invalid_json_calls':sum(r['invalid_json'] for r in g),'total_build_tokens':sum(r['build_tokens'] for r in g),'total_training_tokens':sum(r['train_tokens'] for r in g)})
    pairs=[]; rng=np.random.default_rng(123); draw=rng.integers(0,a.limit,(10000,a.limit))
    for ref in ('dense3','dense5','full_context','routed_dense'):
        x=by[ref]; y=by['routed_memory']; u=np.array([r['semantic'] for r in x]); v=np.array([r['semantic'] for r in y]); up,down,p=p4.mcnemar(u,v); lo,hi=np.quantile((v-u)[draw].mean(axis=1)*100,[.025,.975]); saving=sum(r['tokens'] for r in x)-sum(r['tokens'] for r in y); overhead=sum(r['build_tokens']+r['train_tokens'] for r in y)
        pairs.append({'reference':ref,'candidate':'routed_memory','improved':up,'worsened':down,'semantic_delta_pp':100*(up-down)/a.limit,'ci95_low_pp':float(lo),'ci95_high_pp':float(hi),'p_exact':p,'inference_token_reduction_pct':100*saving/sum(r['tokens'] for r in x),'setup_tokens':overhead,'inference_tokens_saved_per_pass':saving,'break_even_passes_including_graph_and_training':math.ceil(overhead/saving) if saving>0 else None})
    p4.holm(pairs); p4.write_csv(out/'summary.csv',summary); p4.write_csv(out/'paired_comparison.csv',pairs); p4.write_csv(out/'routing_audit.csv',routes); s1.save(out/'predictions.json',all_records); s1.save(out/'run_cost.json',{'new_answer_calls':new_calls,'new_answer_tokens':new_tokens,'new_judge_calls':judge_calls,'new_judge_tokens':judge_tokens,'n':a.limit,'complete_frozen_sample':a.limit==N,'note':'Logical per-arm answer tokens exclude graph/training (reported separately), evaluator and failed calls. Instrumented retrieval and cached answer timings are not live pipeline wall-clock comparisons.'})
    print('\n===== FRESH SAMPLE SUMMARY ====='); print((out/'summary.csv').read_text()); print('===== PAIRED COMPARISON ====='); print((out/'paired_comparison.csv').read_text()); print('STAGE 5 '+('FULL SAMPLE COMPLETED' if a.limit==N else 'SMOKE/PARTIAL COMPLETED'))

if __name__=='__main__': main()
