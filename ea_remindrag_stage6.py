#!/usr/bin/env python3
"""Exploratory complementary graph retrieval on the existing 20 development questions.
Reads cached dense features and disposable R1 database copies; no graph updates.
Default retrieval only. --evaluate runs matched single-call grounded QA.
"""
from __future__ import annotations
import argparse, fcntl, itertools, json, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path
from statistics import mean
import numpy as np
import ea_remindrag_stage1 as s1
import ea_remindrag_stage2 as s2
import ea_remindrag_stage3 as s3
import phase4_pipeline as p4

ARMS=('dense3','dense5','unary_memory3','diverse3','graph3','graph_memory3')
GAMMA=.05; BETA=.15; DIVERSITY=.05

def pair_key(a,b): return tuple(sorted((a,b)))

def bridges(titles, anchor_docs, relations, q):
    """Up to two relation hops connecting document anchors. Memory score =
    maximum positive alignment of any relation on an eligible bridge.
    This is a bridge heuristic, not a learned document-pair vector.
    """
    adj={}
    for m,v in relations:
        a,b=str(m['subject_entity_id']),str(m['object_entity_id'])
        w=s2.alignment(q,v)
        for x,y in [(a,b),(b,a)]:
            d=adj.setdefault(x,{})
            d[y]=max(d.get(y,0.),w)
    result={pair_key(a,b):(0,0.) for a,b in itertools.combinations(titles,2)}
    def mark(a,b,w):
        for da in anchor_docs.get(a,()):
            for db in anchor_docs.get(b,()):
                if da==db: continue
                key=pair_key(da,db)
                result[key]=(1,max(result[key][1],w))
    for a in anchor_docs:
        for b,w in adj.get(a,{}).items():
            if b!=a: mark(a,b,w)
            for c,z in adj.get(b,{}).items():
                if c!=a and c!=b: mark(a,c,max(w,z))
    return result

def words(text): return set(re.findall(r'[a-z0-9]+',text.lower()))
def jaccard(a,b): return len(a&b)/max(1,len(a|b))

def select(titles,dense,unary,pairs,docs,arm):
    if arm=='dense5': return s2.rank(titles,dense,{},5,0.)
    if arm=='dense3': return s2.rank(titles,dense,{},3,0.)
    if arm=='unary_memory3': return s2.rank(titles,dense,unary,3,BETA)
    tokens={t:words(docs[t]) for t in titles}
    picked=[]
    while len(picked)<min(3,len(titles)):
        def score(t):
            if not picked: return dense[t]
            if arm=='diverse3': return dense[t]-DIVERSITY*max(jaccard(tokens[t],tokens[p]) for p in picked)
            bonus=max(GAMMA*pairs[pair_key(t,p)][0]+(BETA*pairs[pair_key(t,p)][1] if arm=='graph_memory3' else 0.) for p in picked)
            return dense[t]+bonus
        picked.append(max((t for t in titles if t not in picked),key=lambda t:(score(t),-titles.index(t))))
    return picked

def worker(source):
    import chromadb
    from chromadb.config import Settings
    payload=json.load(sys.stdin); docs=payload['docs']; q=np.array(payload['q'],dtype=float); q=q/np.linalg.norm(q)
    with tempfile.TemporaryDirectory(prefix='ea_bridge_') as td:
        dst=Path(td)/'db'; shutil.copytree(source,dst)
        client=chromadb.PersistentClient(path=str(dst),settings=Settings(anonymized_telemetry=False))
        ch=client.get_collection('chunk').get(include=['documents']); mapping={str(k):s1.map_chunk(t,docs) for k,t in zip(ch['ids'],ch['documents'])}
        conn=client.get_collection('connection').get(include=['metadatas']); anchors={}
        for m in conn['metadatas']:
            title=mapping[str(m['chunk_id'])]
            if title is not None: anchors.setdefault(str(m['entity_id']),set()).add(title)
        rel=client.get_collection('relation').get(include=['metadatas','embeddings']); relations=list(zip(rel['metadatas'],rel['embeddings'])) if rel['ids'] else []
        pairs=bridges(list(docs),anchors,relations,q)
        return {'pairs':[[a,b,g,w] for (a,b),(g,w) in pairs.items()],'unmapped_chunks':sum(t is None for t in mapping.values()),'anchors':len(anchors)}

def tests():
    q=np.array([1.,0.]); titles=['A','B','C']; docs={t:t for t in titles}; dense={'A':.9,'B':.5,'C':.49}
    rel=[({'subject_entity_id':'a','object_entity_id':'x'},[.8,0.]),({'subject_entity_id':'x','object_entity_id':'c'},[0.,0.])]
    p=bridges(titles,{'a':{'A'},'b':{'B'},'c':{'C'}},rel,q)
    assert p['A','C']==(1,.8) and p['A','B']==(0,0.)
    assert select(titles,dense,{},p,docs,'graph_memory3')==['A','C','B']
    assert select(titles,dense,{},p,docs,'dense3')==['A','B','C']
    z={k:(g,0.) for k,(g,w) in p.items()}
    assert select(titles,dense,{},z,docs,'graph3')==select(titles,dense,{},z,docs,'graph_memory3')
    assert jaccard({'a'},{'b'})==0
    print('5 complementary retrieval checks PASS',flush=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--limit',type=int,default=20); ap.add_argument('--verify-only',action='store_true'); ap.add_argument('--evaluate',action='store_true'); ap.add_argument('--worker',help=argparse.SUPPRESS); a=ap.parse_args()
    if a.worker: print(json.dumps(worker(Path(a.worker)),ensure_ascii=False)); return
    tests(); root=Path.cwd().resolve(); data=root/'artifacts/data/prepared/main_independent.json'; prior=root/'artifacts/ea_remindrag/stage2_soft_rank_v1'; out=root/'artifacts/ea_remindrag/stage6_complementary_v1'; cfg=root/'repro/configs/hotpot.yaml'; base=root/'artifacts/official_experiments_v1/main_independent'
    rows=s1.read(data); order=s1.read(prior/'manifest.json')['order']; s1.require(1<=a.limit<=20 and len(rows)==100 and sorted(order)==list(range(100)),'Invalid development sample')
    inputs={}
    for i in order[:a.limit]:
        row=rows[i]; ident=row['_id']; path=prior/'records'/ident/'features.json'; f=s1.read(path); source=base/ident/'R1/chroma_data'; s1.require(f['id']==ident and set(f['dense'])==set(f['memory'])==set(s1.docs_for(row)),'Feature mismatch'); s1.require(s2.dbhash(source)==f['checkpoint'],'Checkpoint changed'); inputs[ident]=(f,source)
    print(f'{len(inputs)} cached features and R1 checkpoints verified.',flush=True)
    if a.verify_only: return
    out.mkdir(parents=True,exist_ok=True); lock=(out/'.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest={'source_hashes':{str(p):s1.sha(p) for p in [Path(__file__).resolve(),Path(s1.__file__).resolve(),Path(s2.__file__).resolve(),Path(s3.__file__).resolve(),Path(p4.__file__).resolve(),data,cfg,prior/'manifest.json',root/'repro/core/embeddings.py',root/'repro/adapter.py']},'gamma':GAMMA,'beta':BETA,'diversity':DIVERSITY,'order':order,'arms':list(ARMS)}
    mf=out/'manifest.json'
    if mf.exists(): s1.require(s1.read(mf)==manifest,'Frozen inputs changed; use new output folder')
    else: s1.save(mf,manifest)
    emb=None; adapter=None
    if a.evaluate:
        from repro.config import load_config
        from repro.adapter import OpenAIAdapter
        from repro.scripts.compare import exact_match,f1_score
        config=load_config(str(cfg)); adapter=OpenAIAdapter(config['model'],config['experiment']['retries'])
    records=[]; audits=[]
    for pos,i in enumerate(order[:a.limit],1):
        row=rows[i]; ident=row['_id']; docs=s1.docs_for(row); titles=list(docs); f,source=inputs[ident]; folder=out/'records'/ident; path=folder/'bridges.json'; fingerprint=s1.digest(f)
        if path.exists(): b=s1.read(path); s1.require(b['fingerprint']==fingerprint,'Stale bridge cache')
        else:
            if emb is None:
                from repro.config import load_config
                from repro.core.embeddings import EmbeddingModel
                config=load_config(str(cfg)); emb=EmbeddingModel(config['embedding']['name'],config['embedding']['device']); s1.require(emb.backend=='nomic','Real embeddings required')
            start=time.monotonic(); q=emb.encode(row['question']); proc=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',str(source)],input=json.dumps({'q':q.tolist(),'docs':docs}),text=True,capture_output=True,cwd=root); s1.require(proc.returncode==0,'Bridge worker failed: '+proc.stderr[-4000:]+proc.stdout[-1000:]); b=json.loads(proc.stdout.splitlines()[-1]); b.update(fingerprint=fingerprint,scan_ms=(time.monotonic()-start)*1000); s1.require(s2.dbhash(source)==f['checkpoint'],'Source checkpoint changed'); s1.save(path,b)
        pairs={(x,y):(g,w) for x,y,g,w in b['pairs']}; picks={}
        for arm in ARMS:
            text,inc=s1.pack(select(titles,f['dense'],f['memory'],pairs,docs,arm),docs); picks[arm]=inc
            gold={t for t,_ in row['supporting_facts']}; s1.require(bool(gold),'Empty gold support'); r={'id':ident,'index':i,'arm':arm,'titles':inc,'recall':len(gold&set(inc))/len(gold),'complete':int(gold<=set(inc)),'context_chars':len(text)}
            if a.evaluate:
                question=row['question']; prompt='Question: '+question+'\n\nEvidence:\n'+(text or '(none)')+'\n\nReturn the JSON object:'; key=s1.digest([s3.SYSTEM,prompt]); pred=folder/('call_'+key+'.json')
                if pred.exists(): call=s1.read(pred)
                else:
                    start=time.monotonic(); ans=adapter.complete([{'role':'system','content':s3.SYSTEM},{'role':'user','content':prompt}],stage='ea_stage6_answer',max_tokens=512); parsed=s3.parse(ans.text); answer=(parsed['answer'].strip() or 'Unknown') if parsed else 'Unknown'; tokens=(ans.usage or {}).get('total_tokens'); s1.require(isinstance(tokens,int) and tokens>0,'Missing token usage'); call={'answer':answer,'tokens':tokens,'invalid_json':int(parsed is None),'answer_ms':(time.monotonic()-start)*1000}; s1.save(pred,call)
                answer=call['answer']; gold_answer=row['answer']; jk=s1.digest([question,answer,gold_answer,s1.JUDGE]); jp=folder/('judge_'+jk+'.json')
                if jp.exists(): ev=s1.read(jp)
                else:
                    judge=adapter.complete([{'role':'user','content':s1.JUDGE.format(question=question,gold=gold_answer,extracted=answer)}],stage='ea_stage6_judge',max_tokens=256); sem=p4.binary(judge.text); s1.require(sem is not None,'Invalid judge'); ev={'semantic':sem,'em':float(exact_match(answer,gold_answer)),'f1':float(f1_score(answer,gold_answer)),'judge_tokens':(judge.usage or {}).get('total_tokens')}; s1.save(jp,ev)
                r.update(call); r.update(ev)
            records.append(r)
        audits.append({'index':i,'id':ident,'bridge_pairs':sum(g for g,w in pairs.values()),'positive_memory_pairs':sum(w>1e-8 for g,w in pairs.values()),'possible_pairs':len(pairs),'memory_changes_top3':int(set(picks['graph3'])!=set(picks['graph_memory3'])),'unmapped_chunks':b['unmapped_chunks'],'scan_ms':b['scan_ms']}); print(f'{pos}/{a.limit} Q{i}: bridge pairs={audits[-1]["bridge_pairs"]}, learned pairs={audits[-1]["positive_memory_pairs"]}',flush=True)
    summary=[]
    for arm in ARMS:
        group=[r for r in records if r['arm']==arm]; m=lambda k:mean(r[k] for r in group); r={'arm':arm,'n':len(group),'support_recall_pct':100*m('recall'),'complete_support_pct':100*m('complete'),'avg_docs':mean(len(x['titles']) for x in group),'avg_context_chars':m('context_chars')}
        if a.evaluate: r.update(semantic_pct=100*m('semantic'),em_pct=100*m('em'),f1_pct=100*m('f1'),avg_inference_tokens=m('tokens'),invalid_json_calls=sum(x['invalid_json'] for x in group))
        summary.append(r)
    by={(r['id'],r['arm']):r for r in records}; comparisons=[]
    for ref in ('dense3','dense5','unary_memory3','diverse3','graph3'):
        x=[by[rows[i]['_id'],ref] for i in order[:a.limit]]; y=[by[rows[i]['_id'],'graph_memory3'] for i in order[:a.limit]]; r={'reference':ref,'candidate':'graph_memory3','recall_delta_pp':100*mean(v['recall']-u['recall'] for u,v in zip(x,y)),'complete_delta_pp':100*mean(v['complete']-u['complete'] for u,v in zip(x,y)),'complete_improved':sum(v['complete']>u['complete'] for u,v in zip(x,y)),'complete_worsened':sum(v['complete']<u['complete'] for u,v in zip(x,y))}
        if a.evaluate: r.update(semantic_delta_pp=100*mean(v['semantic']-u['semantic'] for u,v in zip(x,y)),improved=sum(v['semantic']>u['semantic'] for u,v in zip(x,y)),worsened=sum(v['semantic']<u['semantic'] for u,v in zip(x,y)),token_reduction_pct=100*(1-sum(v['tokens'] for v in y)/sum(u['tokens'] for u in x)))
        comparisons.append(r)
    prefix='evaluation' if a.evaluate else 'retrieval'; p4.write_csv(out/(prefix+'_summary.csv'),summary); p4.write_csv(out/(prefix+'_paired.csv'),comparisons); p4.write_csv(out/'bridge_audit.csv',audits); s1.save(out/(prefix+'_records.json'),records)
    print((out/(prefix+'_summary.csv')).read_text()); print((out/(prefix+'_paired.csv')).read_text()); print('Memory changed graph-only top3:',sum(x['memory_changes_top3'] for x in audits)); print('STAGE 6 COMPLETE: exploratory same-question R1 memory; setup costs excluded from inference; no memory training.')
if __name__=='__main__': main()
