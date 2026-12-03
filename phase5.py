#!/usr/bin/env python3
"""Phase 5 offline diagnostics. No LLM calls; originals never opened by Chroma.
Run from project root: python -u phase5_offline.py [--skip-memory]
"""
import argparse, csv, json, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

ROUNDS = range(4)
EPS = 1e-6

def read(p): return json.loads(Path(p).read_text())
def save(p, d):
    p = Path(p); tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(d, indent=2, ensure_ascii=False, allow_nan=False)+'\n'); os.replace(tmp,p)
def table(p, rows):
    if not rows: return
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); w.writerows(rows)
def mean(x): return float(np.mean(x)) if len(x) else None
def normtext(s): return ' '.join(s.split())
def sig(x): return json.dumps(x,sort_keys=True,ensure_ascii=False)

def memory_worker(folder):
    # Isolated process: release all Chroma clients on exit. Never touch original DBs.
    import chromadb
    from chromadb.config import Settings
    previous = None; result=[]; chunk_maps={}
    for r in ROUNDS:
        src=folder/f'R{r}'/'chroma_data'
        if not (src/'chroma.sqlite3').is_file(): raise RuntimeError(f'Missing DB: {src}')
        with tempfile.TemporaryDirectory(prefix='phase5_db_') as td:
            dst=Path(td)/'db'; shutil.copytree(src,dst)
            c=chromadb.PersistentClient(path=str(dst),settings=Settings(anonymized_telemetry=False))
            vectors={}; counts={}
            for name in ('relation','connection'):
                col=c.get_collection(name); data=col.get(include=['embeddings']); ids=data['ids']; emb=data['embeddings']
                if ids and (emb is None or len(emb)!=len(ids)): raise RuntimeError(f'Missing embeddings {src}/{name}')
                for k,v in zip(ids,emb if emb is not None else []):
                    a=np.asarray(v,dtype=np.float64)
                    if a.shape!=(768,) or not np.isfinite(a).all(): raise RuntimeError(f'Invalid vector {src}/{name}/{k}')
                    vectors[(name,k)]=a
                counts[name]=sum(int(np.linalg.norm(v)>EPS) for (n,_),v in vectors.items() if n==name)
            ch=c.get_collection('chunk').get(include=['documents','metadatas'])
            chunk_maps[str(r)]={str(k):{'title':m.get('title'),'text':d} for k,m,d in zip(ch['ids'],ch['metadatas'],ch['documents'])}
            norms=[float(np.linalg.norm(v)) for v in vectors.values()]
            record={'round':r,'edges':len(vectors),'nonzero_relations':int(counts['relation']),'nonzero_connections':int(counts['connection']),'nonzero_edges':sum(counts.values()),'max_norm':max(norms,default=0.),'norm_gt_one':sum(x>1+EPS for x in norms),'changed_from_previous':None,'added_edges':None,'removed_edges':None}
            if previous is not None:
                common=previous.keys() & vectors.keys()
                record.update(changed_from_previous=sum(int(np.linalg.norm(vectors[k]-previous[k])>EPS) for k in common),added_edges=len(vectors.keys()-previous.keys()),removed_edges=len(previous.keys()-vectors.keys()))
            result.append(record); previous=vectors
    return {'memory':result,'chunk_maps':chunk_maps}

def fresh_log(folder,r):
    child=folder/f'R{r}'/'diagnostic.log'; parent=folder/f'R{r-1}'/'diagnostic.log'
    if not child.exists(): return None,'missing_child_log'
    b=child.read_bytes()
    if not parent.exists(): return None,'missing_parent_log'
    a=parent.read_bytes()
    if not b.startswith(a): return None,'not_parent_prefix'
    text=b[len(a):].decode(errors='replace')
    return text,'parent_prefix_removed'

def log_stats(folder,r):
    text,status=fresh_log(folder,r)
    record={'log_status':status,'jumps':None,'zero_jump_events':None,'skip_update_events':None,'enhance_requested':None,'punish_requested':None}
    if text is None: return record
    jumps=[int(x) for x in re.findall(r'Stop Search\s*---\s*Jumps:\s*(\d+)',text)]
    events=re.findall(r'Enhance (\d+) Edges, Punish (\d+)\.',text)
    record.update(jumps=sum(jumps) if jumps else None,zero_jump_events=sum(x==0 for x in jumps),skip_update_events=len(re.findall(r'Skip Update\.',text)),enhance_requested=sum(int(a) for a,b in events),punish_requested=sum(int(b) for a,b in events))
    return record

def evidence(chunks,row,chunk_map=None):
    """Conservative document-level mapping. No guess from general title mentions."""
    docs={t:normtext(t+'\n'+'\n'.join(s)) for t,s in row['context']}; titles=set(docs)
    gold={x[0] for x in row['supporting_facts']}; found=set(); unmapped=0; n=0; heuristic=0
    cmap=chunk_map or {}
    by_text={}
    for d in cmap.values():
        if isinstance(d.get('text'),str) and d.get('title') in titles: by_text.setdefault(normtext(d['text']),set()).add(d['title'])
    def resolve(item,key=None):
        nonlocal unmapped,n,heuristic
        n+=1; candidates=set(); explicit=None
        if isinstance(key,str) and key.startswith('chunk:'): explicit=key.split(':',1)[1]
        if isinstance(item,dict):
            if 'chunk_id' in item: explicit=str(item['chunk_id'])
            if item.get('title') in titles: candidates.add(item['title'])
            item=next((item[k] for k in ('text','content','summary','document') if isinstance(item.get(k),str)),None)
        if isinstance(item,str) and item.startswith('chunk:') and item[6:] in cmap: explicit=item[6:]
        if explicit in cmap and cmap[explicit].get('title') in titles: candidates.add(cmap[explicit]['title'])
        if not candidates and isinstance(item,str):
            text=normtext(item)
            candidates |= by_text.get(text,set())
            candidates |= {t for t,v in docs.items() if text==v}
            if not candidates:
                first=item.strip().splitlines()[0].strip() if item.strip() else ''
                if first in titles: candidates.add(first); heuristic+=1
        if len(candidates)==1: found.update(candidates)
        else: unmapped+=1
    if isinstance(chunks,list):
        for x in chunks: resolve(x)
    elif isinstance(chunks,dict):
        if any(k in chunks for k in ('title','text','content','summary','chunk_id')): resolve(chunks)
        else:
            for k,v in chunks.items(): resolve(v,k)
    elif chunks is not None: resolve(chunks)
    if not gold: raise RuntimeError('No supporting facts')
    hits=len(found&gold)
    return {'gold_docs':len(gold),'mapped_docs':len(found),'mapped_support_docs':hits,'support_recall_estimate':hits/len(gold),'all_support_mapped':int(hits==len(gold)),'evidence_items':n,'unmapped_items':unmapped,'title_heuristic_items':heuristic,'mapped_titles':sorted(found),'gold_titles':sorted(gold)}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path.cwd()); ap.add_argument('--skip-memory',action='store_true'); ap.add_argument('--worker',type=Path,help=argparse.SUPPRESS); args=ap.parse_args()
    if args.worker:
        print('PHASE5_WORKER_JSON='+json.dumps(memory_worker(args.worker),allow_nan=False)); return
    root=args.root.resolve(); base=root/'artifacts/official_experiments_v1/main_independent'; phase4=root/'artifacts/phase4/main_independent'; out=root/'artifacts/phase5/main_independent'; out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(out/'.lock').open('w'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows=read(root/'artifacts/data/prepared/main_independent.json'); assert len(rows)==len({r['_id'] for r in rows})==100
    preds=read(phase4/'predictions.json'); official=[d for d in preds if d['method'] in [f'R{r}' for r in ROUNDS]]; idx={(d['id'],d['method']):d for d in official}; assert len(official)==len(idx)==400
    expected={(r['_id'],f'R{i}') for r in rows for i in ROUNDS}; assert set(idx)==expected
    records=[]; transitions=[]; failures=[]; cache=out/'memory_cache'; cache.mkdir(exist_ok=True)
    for i,row in enumerate(rows):
        ident=row['_id']; folder=base/ident; mem=None
        if not args.skip_memory:
            # Cache signature based on original database file paths, sizes and modification times.
            files=[p for r in ROUNDS for p in (folder/f'R{r}'/'chroma_data').rglob('*') if p.is_file()]
            fingerprint=[[str(p.relative_to(folder)),p.stat().st_size,p.stat().st_mtime_ns] for p in sorted(files)]
            p=cache/f'{ident}.json'
            if p.exists():
                cached=read(p)
                if cached.get('fingerprint')==fingerprint: mem=cached['data']
            if mem is None:
                proc=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',str(folder)],capture_output=True,text=True)
                lines=[l for l in proc.stdout.splitlines() if l.startswith('PHASE5_WORKER_JSON=')]
                if proc.returncode or len(lines)!=1:
                    failures.append({'index':i,'id':ident,'error':(proc.stderr+'\n'+proc.stdout)[-4000:]})
                    print(f'WARNING memory scan Q{i}: see memory_errors.json',flush=True); save(out/'memory_errors.json',failures)
                else:
                    mem=json.loads(lines[0].split('=',1)[1]); save(p,{'fingerprint':fingerprint,'data':mem})
        prev=None
        for r in ROUNDS:
            m=f'R{r}'; d=read(folder/f'test_{m}.json'); p=idx[ident,m]
            assert d['status']=='complete' and d['checkpoint_unchanged'] is True and d['id']==ident and d['round']==r
            assert d['answer']==p['prediction'] and d['ground_truth']==p['gold']==row['answer'] and d['question']==p['question']==row['question'] and d['statistics']['total_tokens']==p['tokens']
            assert p['semantic'] in (0,1)
            e=evidence(d.get('chunks'),row,mem['chunk_maps'][str(r)] if mem else None)
            rec={'index':i,'id':ident,'round':m,'semantic':p['semantic'],'tokens':p['tokens'],'calls':p['calls'],'answer':p['prediction'],'extracted':p['extracted'],'gold':p['gold'],**e,'memory_scanned':mem is not None}
            if mem: rec.update({k:v for k,v in mem['memory'][r].items() if k!='round'})
            if r: rec.update(log_stats(folder,r))
            records.append(rec)
            if prev:
                prev_rec,prev_test=prev
                transitions.append({'index':i,'id':ident,'from':f'R{r-1}','to':m,'semantic_change':rec['semantic']-prev_rec['semantic'],'token_change':rec['tokens']-prev_rec['tokens'],'answer_changed':d['answer']!=prev_test['answer'],'chunks_changed':sig(d.get('chunks'))!=sig(prev_test.get('chunks')),'edges_changed':sig(d.get('edges'))!=sig(prev_test.get('edges')),'recall_change_estimate':e['support_recall_estimate']-prev_rec['support_recall_estimate'],'changed_memory_edges':rec.get('changed_from_previous'),'nonzero_memory_edges':rec.get('nonzero_edges')})
            prev=(rec,d)
        if (i+1)%10==0 or i==0: print(f'Offline diagnostics {i+1}/100',flush=True)
    summary=[]; ts=[]
    for r in ROUNDS:
        m=f'R{r}'; g=[d for d in records if d['round']==m]; mg=[d for d in g if d['memory_scanned']]; logs=[d for d in g if d.get('log_status')=='parent_prefix_removed']
        s={'round':m,'n':len(g),'semantic_pct':100*mean([d['semantic'] for d in g]),'avg_tokens':mean([d['tokens'] for d in g]),'support_recall_estimate_pct':100*mean([d['support_recall_estimate'] for d in g]),'all_support_mapped':sum(d['all_support_mapped'] for d in g),'questions_with_unmapped_evidence':sum(d['unmapped_items']>0 for d in g),'memory_scan_n':len(mg),'questions_nonzero_memory':sum(d['nonzero_edges']>0 for d in mg) if mg else None,'total_nonzero_edges':sum(d['nonzero_edges'] for d in mg) if mg else None,'questions_changed_memory':sum(d['changed_from_previous']>0 for d in mg) if mg and r else None,'norm_gt_one_edges':sum(d['norm_gt_one'] for d in mg) if mg else None,'fresh_training_logs':len(logs),'enhance_requested':sum(d['enhance_requested'] for d in logs) if logs else None,'punish_requested':sum(d['punish_requested'] for d in logs) if logs else None}
        summary.append(s)
        if r:
            t=[d for d in transitions if d['to']==m]; ts.append({'from':f'R{r-1}','to':m,'wrong_to_right':sum(d['semantic_change']==1 for d in t),'right_to_wrong':sum(d['semantic_change']==-1 for d in t),'answers_changed':sum(d['answer_changed'] for d in t),'chunks_changed':sum(d['chunks_changed'] for d in t),'edges_changed':sum(d['edges_changed'] for d in t),'tokens_reduced':sum(d['token_change']<0 for d in t),'tokens_increased':sum(d['token_change']>0 for d in t),'memory_changed_and_answer_same':sum((d['changed_memory_edges'] or 0)>0 and not d['answer_changed'] for d in t) if not args.skip_memory else None})
    wrong=[dict(d,question=rows[d['index']]['question']) for d in records if not d['semantic']]
    table(out/'round_summary.csv',summary); table(out/'transition_summary.csv',ts); table(out/'per_question.csv',records); table(out/'transitions.csv',transitions); save(out/'incorrect_answers.json',wrong); save(out/'memory_errors.json',failures)
    notes=['No LLM inference or graph updates. Chroma reads only temporary copies.','Recall is a conservative mapping estimate, not verified exact supporting-document recall; title-first-line matches are heuristic and unmapped summaries can lower recall.','Training log counts are requested enhancement/punishment, not verified changes or event-level correctness. Missing/nonmatching inherited logs are excluded.','Identical paths/answers and vector changes are associations, not causal proof of replay or saturation.','Norm changes do not prove either reinforcement equation; direct replay, controlled ablations and held-out transfer remain separate experiments.']
    save(out/'summary.json',{'rounds':summary,'transitions':ts,'memory_skipped':args.skip_memory,'memory_scan_errors':len(failures),'notes':notes})
    print('\n===== PHASE 5 OFFLINE ROUND SUMMARY ====='); print((out/'round_summary.csv').read_text()); print('===== PHASE 5 TRANSITIONS ====='); print((out/'transition_summary.csv').read_text()); print('Output:',out); print('Memory scan errors:',len(failures)); print('PHASE 5 OFFLINE ANALYSIS: COMPLETED' if not failures else 'PHASE 5 OFFLINE ANALYSIS: PARTIAL (memory scan errors)')
if __name__=='__main__': main()
