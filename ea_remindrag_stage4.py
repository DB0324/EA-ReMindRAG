#!/usr/bin/env python3
"""Stage 4: offline, single-pass retrieval budget routing over cached Stage 3 outputs.
No LLM/embedding calls, no checkpoint access. Run in ReMindRAG project root.
Development-only policy; scores and judgments are reused, not fresh measurements.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os
from pathlib import Path
from statistics import mean

GAP = 0.03  # absolute Nomic cosine-score margin, exploratory, not calibrated
FIXED = ('dense3','dense5','memory3','memory5')
BASELINES = FIXED + ('adaptive_dense','adaptive_memory')
ARMS = BASELINES + ('routed_dense','routed_memory')

def require(ok, msg):
    if not ok: raise RuntimeError(msg)

def read(p): return json.loads(Path(p).read_text())
def digest(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p, obj):
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n'); os.replace(tmp,p)
def write_csv(p, records):
    require(bool(records),'Empty output '+str(p)); tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    os.replace(tmp,p)

def route(titles, dense, gap_threshold=GAP):
    require(len(titles)>=5 and len(set(titles))==len(titles),'Expected at least five unique documents')
    require(set(titles)==set(dense),'Dense scores do not match documents')
    require(all(isinstance(x,(float,int)) and math.isfinite(x) for x in dense.values()),'Invalid dense scores')
    ranked=sorted(titles,key=lambda t:-dense[t])
    gap=dense[ranked[2]]-dense[ranked[3]]
    return (3 if gap>=gap_threshold else 5), gap

def rank(titles,dense,memory,k,beta):
    return sorted(titles,key=lambda t:-(dense[t]+beta*memory[t]))[:k]

def pack(titles,docs):
    blocks=[]; included=[]; used=0
    for title in dict.fromkeys(titles):
        block=docs[title]; cost=len(block)+(2 if blocks else 0)
        if used+cost>12000: continue
        blocks.append(block); included.append(title); used+=cost
    return '\n\n'.join(blocks),included

def tests():
    titles=list('ABCDE'); d=dict(zip(titles,[.9,.8,.7,.65,.6])); m=dict.fromkeys(titles,0.)
    assert route(titles,d)[0]==3
    assert route(titles,{**d,'D':.69})[0]==5
    assert route(titles,dict.fromkeys(titles,.5))[0]==5
    assert rank(titles,d,m,3,.15)==list('ABC')
    assert rank(titles,d,{**m,'D':.9},3,.15)==list('ABD')
    assert pack(['A','B'],{'A':'A\na','B':'B\nb'})==('A\na\n\nB\nb',['A','B'])
    # Routing uses only dense scores, never answers, judgments or labels.
    print('6 Stage 4 routing/unit checks PASS')

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--limit',type=int,default=20); ap.add_argument('--verify-only',action='store_true'); a=ap.parse_args(); tests()
    root=Path.cwd().resolve(); data=root/'artifacts/data/prepared/main_independent.json'; base=root/'artifacts/ea_remindrag'; s2=base/'stage2_soft_rank_v1'; s3=base/'stage3_evidence_v1'; out=base/'stage4_single_pass_v1'
    rows=read(data); mf2=read(s2/'manifest.json'); mf3=read(s3/'manifest.json'); order=mf2['order']; require(len(rows)==100 and len({r['_id'] for r in rows})==100 and sorted(order)==list(range(100)) and mf3['order']==order,'Dataset/order mismatch'); require(1<=a.limit<=len(rows),'Invalid limit'); require(mf3['beta']==.15 and set(mf3['arms'])==set(BASELINES),'Unexpected Stage 3 configuration')
    # Verify source/config hashes exactly as Stage 3 did. Importing the old stage
    # scripts is unnecessary: their file contents plus manifest are sufficient.
    import ast
    stage3_source=root/'ea_remindrag_stage3.py'; tree=ast.parse(stage3_source.read_text()); systems=[ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SYSTEM' for t in node.targets)]; require(len(systems)==1,'Cannot identify Stage 3 prompt')
    sources=[stage3_source,data,root/'repro/configs/hotpot.yaml',root/'ea_remindrag_stage1.py',root/'ea_remindrag_stage2.py',root/'phase4_pipeline.py',root/'repro/adapter.py',s2/'manifest.json']
    sig=digest({'sources':{str(p.resolve()):sha(p) for p in sources},'arms':mf3['arms'],'beta':mf3['beta'],'system':systems[0]}); require(sig==mf3['signature'],'Stage 3 source/config provenance mismatch')
    prev_sources=[data,root/'repro/configs/hotpot.yaml',root/'ea_remindrag_stage2.py',root/'ea_remindrag_stage1.py',root/'phase4_pipeline.py',root/'repro/core/embeddings.py',root/'repro/adapter.py',base/'stage1_dev_v1/manifest.json']; require(digest({str(p.resolve()):sha(p) for p in prev_sources})==mf2['signature'],'Stage 2 provenance mismatch')
    predictions=read(s3/'predictions.json'); by={(p['id'],p['arm']):p for p in predictions}; require(len(by)==len(predictions),'Duplicate Stage 3 predictions')
    records=[]; audit=[]; feature_hashes={}; call_hashes={}
    for i in order[:a.limit]:
        row=rows[i]; ident=row['_id']; docs={t:t+'\n'+'\n'.join(s) for t,s in row['context']}; titles=list(docs); fp=s2/'records'/ident/'features.json'; f=read(fp); feature_hashes[ident]=sha(fp); require(f['id']==ident and set(f['dense'])==set(f['memory'])==set(titles),'Feature mismatch '+ident); require(all(isinstance(x,(float,int)) and math.isfinite(x) for x in f['memory'].values()),'Invalid memory scores')
        k,gap=route(titles,f['dense'])
        # Both routed arms use the same k. Only the 3-doc ranking differs.
        # At k=5 both arms intentionally use dense5 (post-hoc design choice).
        chosen={'routed_dense':f'dense{k}','routed_memory':'memory3' if k==3 else 'dense5'}
        for arm in BASELINES:
            p=by.get((ident,arm)); require(p is not None,'Missing prediction '+ident+' '+arm); require(p['index']==i and isinstance(p['tokens'],int) and p['tokens']>0 and p['semantic'] in (0,1) and p['gold']==row['answer'],'Invalid prediction '+ident+' '+arm)
            if arm in FIXED:
                budget=int(arm[-1]); beta=.15 if arm.startswith('memory') else 0.; evidence,included=pack(rank(titles,f['dense'],f['memory'],budget,beta),docs); prompt='Question: '+row['question']+'\n\nEvidence:\n'+(evidence or '(none)')+'\n\nReturn the JSON object:'; key=digest([sig,digest(f),row['question'],prompt]); require(p['call_keys']==[key] and p['titles']==included and p['answer_calls']==1,'Stage 3 request mismatch '+ident+' '+arm); cp=s3/'records'/ident/('call_'+key+'.json'); call=read(cp); require(call['key']==key and call['titles']==included and call['answer']==p['answer'] and call['tokens']==p['tokens'],'Cached call mismatch'); call_hashes[ident+'/'+key]=sha(cp)
            records.append({**p,'route_source':arm})
        for arm,src in chosen.items(): records.append({**by[ident,src],'arm':arm,'route_source':src})
        audit.append({'index':i,'id':ident,'dense_gap_3_4':gap,'chosen_k':k,'dense_arm':chosen['routed_dense'],'memory_arm':chosen['routed_memory'],'memory_top3_changed':int(set(by[ident,'dense3']['titles'])!=set(by[ident,'memory3']['titles']))})
    print(f'{a.limit} questions and all required Stage 3 fixed requests verified. No model calls.')
    if a.verify_only: return
    out.mkdir(parents=True,exist_ok=True)
    # Report costs of the selected cached request only; not wall-clock speed.
    # Stage 2 historical training and instrumented retrieval cost are separate.
    summary=[]; rby={(p['id'],p['arm']):p for p in records}
    for arm in ARMS:
        g=[r for r in records if r['arm']==arm]; require(len(g)==a.limit,'Incomplete arm'); m=lambda key:mean(r[key] for r in g)
        summary.append({'arm':arm,'n':len(g),'semantic_pct':100*m('semantic'),'answer_em_pct':100*m('em'),'answer_f1_pct':100*m('f1'),'support_recall_pct':100*m('support_recall'),'complete_support_pct':100*m('complete_support'),'avg_inference_tokens':m('tokens'),'avg_answer_calls':m('answer_calls'),'avg_docs':mean(len(r['titles']) for r in g),'gate_pass_count':sum(r['final_gate_pass'] for r in g),'selected_k3_count':sum(r['route_source'].endswith('3') for r in g) if arm.startswith('routed') else None})
    pairs=[]
    for ref,cand in [('dense3','routed_dense'),('dense5','routed_dense'),('dense5','routed_memory'),('adaptive_dense','routed_dense'),('adaptive_memory','routed_memory'),('routed_dense','routed_memory')]:
        x=[rby[rows[i]['_id'],ref] for i in order[:a.limit]]; y=[rby[rows[i]['_id'],cand] for i in order[:a.limit]]; up=sum(not u['semantic'] and v['semantic'] for u,v in zip(x,y)); down=sum(u['semantic'] and not v['semantic'] for u,v in zip(x,y)); pairs.append({'reference':ref,'candidate':cand,'improved':up,'worsened':down,'semantic_delta_pp':100*(up-down)/len(x),'token_reduction_pct':100*(1-sum(r['tokens'] for r in y)/sum(r['tokens'] for r in x))})
    write_csv(out/'summary.csv',summary); write_csv(out/'paired_comparison.csv',pairs); write_csv(out/'routing_audit.csv',audit); save(out/'predictions.json',records); save(out/'manifest.json',{'development_only':True,'margin_threshold':GAP,'n':a.limit,'selected_indices':order[:a.limit],'stage3_signature':sig,'stage3_predictions_sha256':sha(s3/'predictions.json'),'feature_hashes':feature_hashes,'call_hashes':call_hashes,'script_sha256':sha(Path(__file__)),'new_model_calls':0,'note':'Retrospective simulation using cached Stage 3 answers/judgments; no fresh inference or measured end-to-end latency. Memory only used for top-3 by design. Costs exclude memory training, retrieval, judge and failed calls. Not independent validation.'})
    print('\n===== STAGE 4 SUMMARY ====='); print((out/'summary.csv').read_text()); print('===== PAIRED COMPARISON ====='); print((out/'paired_comparison.csv').read_text()); print('Routed to 3 documents:',sum(r['chosen_k']==3 for r in audit),'/',a.limit); print('STAGE 4 OFFLINE ROUTING: COMPLETED')
if __name__=='__main__': main()
