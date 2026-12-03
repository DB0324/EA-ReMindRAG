#!/usr/bin/env python3
"""Targeted R2 punishment ablation, using independent copies of saved R1 DBs.
Run at the ReMindRAG project root after other model jobs finish. No source edits.
"""
from __future__ import annotations
import argparse, ast, csv, hashlib, importlib, inspect, json, os, random, shutil, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ARMS = ('original', 'projection')
SPLIT = 'main_independent'
REGRESSIONS = [16, 47, 66, 78, 83, 90]


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def read(p):
    return Path(p).read_text()


def load(p):
    return json.loads(read(p))


def save(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    os.replace(tmp, p)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fingerprint(p):
    return {str(f.relative_to(p)):sha(f) for f in sorted(p.rglob('*')) if f.is_file()}


def method_ast(p):
    nodes = [n for n in ast.walk(ast.parse(read(p))) if isinstance(n, ast.FunctionDef) and n.name=='punish_edge_weight']
    require(len(nodes)==1, f'Cannot identify unique punishment method: {p}')
    return ast.dump(nodes[0], include_attributes=False)


def projection_update(v, u):
    """Directional suppression for positive alignment; nonpositive alignment unchanged."""
    v=np.asarray(v,dtype=float); u=np.asarray(u,dtype=float)
    require(v.ndim==u.ndim==1 and v.shape==u.shape, 'Invalid vector shapes')
    norm=float(np.linalg.norm(u)); require(norm>0 and np.isfinite(norm) and np.isfinite(v).all(),'Invalid vector')
    u=u/norm; score=float(v@u)
    if score<=1e-12:
        return v.copy()
    p=score*u
    # The existing paper-motivated coefficient; clip tiny numeric overshoot at 1.
    require(score<=1+1e-5,'Projection norm exceeds unit range; inspect memory')
    delta=(2/np.pi)*np.cos(np.pi*min(score,1.0)/2)
    return v-delta*p


def corrected_punish(self, query, path_list):
    u=self.embedding.sentence_embedding(query)
    for kind, ident in path_list:
        require(kind in ('relation','connection'),f'Unexpected edge kind: {kind}')
        c=self.relation_collection if kind=='relation' else self.connection_collection
        v=np.asarray(c.get(ids=ident,include=['embeddings'])['embeddings'][0],dtype=float)
        new=projection_update(v,u)
        self.logger.info(f'Punish Path {ident}.')
        if not np.array_equal(v,new):
            c.update(ids=[ident],embeddings=[new])


def unit_test():
    cases=[([0,0],[.6,-.8]),([.4,.1],[.6,-.8]),([.4,.1],[.6,.8]),([.3,-.4],[.6,-.8]),([.4,.3],[.6,-.8]),([-.3,.4],[.6,-.8])]
    class C:
        def __init__(self,v): self.v=np.asarray(v,dtype=float)
        def get(self,**kw): return {'embeddings':[self.v.copy()]}
        def update(self,ids,embeddings): self.v=np.asarray(embeddings[0])
    count=0
    for kind in ('relation','connection'):
        for v,u in cases:
            v=np.array(v); u=np.array(u); u/=np.linalg.norm(u)
            c=C(v); db=SimpleNamespace(embedding=SimpleNamespace(sentence_embedding=lambda _:u),relation_collection=c,connection_collection=c,logger=SimpleNamespace(info=lambda *_:None))
            corrected_punish(db,'test',[(kind,'edge')])
            s=float(v@u); p=s*u
            expected=v-(2/np.pi)*np.cos(np.pi*abs(s)/2)*p if s>1e-12 else v
            require(np.allclose(c.v,expected,atol=1e-10),'Projection equation mismatch')
            require(float(c.v@u)<=s+1e-10,'Punishment increased alignment')
            require(np.allclose(c.v-(c.v@u)*u,v-s*u),'Orthogonal component changed')
            require(np.linalg.norm(c.v)<=np.linalg.norm(v)+1e-10,'Norm increased')
            count+=1
    print(f'Proposed punishment unit tests: {count}/{count} PASS',flush=True)


def worker(root, arm, base, idx, mode, ident):
    module=importlib.import_module('ReMindRag.database.chromaDB')
    expected=root/'references/ReMindRAG_local/ReMindRag/database/chromaDB.py'
    require(Path(module.__file__).resolve()==expected.resolve(),f'Wrong package imported: {module.__file__}')
    classes=[c for c in vars(module).values() if inspect.isclass(c) and 'punish_edge_weight' in c.__dict__ and 'enhance_edge_weight' in c.__dict__]
    require(len(classes)==1,'Cannot identify DB class')
    cls=classes[0]; original=cls.punish_edge_weight
    implementation=original if arm=='original' else corrected_punish
    counts={'requested':0,'positive_alignment_requested':0,'observed_changed_edges':0,'invocations':0}
    def wrapped(self,query,path_list):
        paths=list(path_list); counts['invocations']+=1; counts['requested']+=len(paths)
        # Snapshot edge vectors to distinguish log requests from actual updates.
        # Extra embedding and DB reads are diagnostics, so elapsed times are instrumented.
        before={}
        u=np.asarray(self.embedding.sentence_embedding(query),dtype=float); u/=np.linalg.norm(u)
        for kind,edge in paths:
            c=self.relation_collection if kind=='relation' else self.connection_collection
            v=np.asarray(c.get(ids=edge,include=['embeddings'])['embeddings'][0],dtype=float)
            before[(kind,edge)]=v.copy(); counts['positive_alignment_requested']+=int(float(v@u)>1e-12)
        result=implementation(self,query,paths)
        for (kind,edge),v in before.items():
            c=self.relation_collection if kind=='relation' else self.connection_collection
            after=np.asarray(c.get(ids=edge,include=['embeddings'])['embeddings'][0],dtype=float)
            counts['observed_changed_edges']+=int(not np.allclose(v,after,rtol=0,atol=1e-8))
        return result
    cls.punish_edge_weight=wrapped
    from repro.scripts import official_experiment as runner
    require(hasattr(runner,'BASE') and callable(runner.main),'Official runner interface changed')
    runner.BASE=base
    sys.argv=[str(Path(runner.__file__)),'--mode',mode,'--split',SPLIT,'--index',str(idx),'--round','2']
    runner.main()
    marker=base/SPLIT/ident/('R2/training_record.json' if mode=='train' else 'test_R2.json')
    require(marker.is_file(),f'Runner did not write expected isolated result: {marker}')
    save(base/SPLIT/ident/f'{mode}_R2_punishment_audit.json',counts)


def valid(p,ident,mode):
    if not p.is_file(): return False
    try:
        d=load(p)
        return d['status']=='complete' and d['id']==ident and d['round']==2 and d['mode']==mode and d['parent_unchanged' if mode=='train' else 'checkpoint_unchanged'] is True
    except (KeyError,ValueError, OSError): return False


def run_logged(cmd,cwd,env,log):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a') as f:
        p=subprocess.run(cmd,cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT)
    require(p.returncode==0,f'Process failed ({p.returncode}): inspect {log}')


def evaluate(root,out,selected,rows,env):
    # Reuse the exact previously verified main evaluator in an isolated working directory.
    # Synthetic labels R0/R1 here denote original-R2/projection-R2 only.
    import phase4_pipeline as p4
    work=out/'evaluation_work'; work.mkdir(parents=True,exist_ok=True)
    source=root/'repro/scripts/official_evaluate_main.py'; code=read(source)
    require('range(2)' in code and 'len(records) == 200' in code,'Unexpected evaluator source; inspect before evaluating')
    n=len(selected); code=code.replace('len(records) == 200',f'len(records) == {2*n}').replace('Expected 200 predictions',f'Expected {2*n} predictions')
    script=work/'repro/scripts/official_evaluate_main.py'; script.parent.mkdir(parents=True,exist_ok=True); script.write_text(code)
    data_rel=Path('artifacts/data/prepared/main_independent.json'); save(work/data_rel,[rows[i] for i in selected])
    if not (work/'repro/configs').exists(): shutil.copytree(root/'repro/configs',work/'repro/configs')
    (work/'artifacts/logs').mkdir(parents=True,exist_ok=True)
    inputs=[]; raw={}
    rel=Path('artifacts/official_experiments_v1/main_independent')
    for j,arm in enumerate(ARMS):
        for i in selected:
            row=rows[i]; ident=row['_id']; folder=out/arm/SPLIT/ident
            d=load(folder/'test_R2.json'); require(d['question']==row['question'] and d['ground_truth']==row['answer'],'Dataset mismatch')
            raw[arm,i]=d
            # Only the isolated evaluator's input metadata is relabelled.
            save(work/rel/ident/f'test_R{j}.json',{**d,'round':j})
            inputs.append({'id':ident,'method':f'R{j}','question':row['question'],'prediction':d['answer'],'gold':row['answer']})
    signature=p4.digest({'code':code,'inputs':inputs})
    marker=work/'completed.json'; result=work/rel/'evaluation/predictions.json'
    if not (marker.exists() and result.exists() and load(marker).get('signature')==signature):
        print('Evaluating both R2 branches with existing evaluator...',flush=True)
        run_logged([sys.executable,'-u',str(script)],work,env,out/'logs/evaluation.log')
        require(result.exists(),'Evaluator output missing'); save(marker,{'signature':signature})
    recovered=p4.recover_old([result],inputs,trusted=True)
    records=[]
    for j,arm in enumerate(ARMS):
        for i in selected:
            row=rows[i]; ident=row['_id']; d=raw[arm,i]; folder=out/arm/SPLIT/ident
            k=p4.digest(p4.triple(row['question'],d['answer'],row['answer']))
            require(k in recovered,f'Cannot match evaluator result: {arm} Q{i}')
            judge=recovered[k]; train=load(folder/'R2/training_record.json'); audit=load(folder/'train_R2_punishment_audit.json')
            records.append({'arm':arm,'index':i,'id':ident,'group':'regression' if i in REGRESSIONS else 'control','semantic':judge['semantic'],'answer':d['answer'],'extracted':judge['extracted'],'gold':row['answer'],'em':d['em'],'f1':d['f1'],'inference_tokens':d['statistics']['total_tokens'],'training_tokens':train['statistics']['total_tokens'],**audit})
    save(out/'per_question.json',records)
    with (out/'per_question.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    summary=[]
    for group in ('all','regression','control'):
        for arm in ARMS:
            ds=[d for d in records if d['arm']==arm and (group=='all' or d['group']==group)]
            summary.append({'group':group,'arm':arm,'n':len(ds),'semantic_pct':100*float(np.mean([d['semantic'] for d in ds])),'mean_inference_tokens':float(np.mean([d['inference_tokens'] for d in ds])),'mean_training_tokens':float(np.mean([d['training_tokens'] for d in ds])),'punish_requested':sum(d['requested'] for d in ds),'positive_alignment_requested':sum(d['positive_alignment_requested'] for d in ds),'observed_changed_edge_events':sum(d['observed_changed_edges'] for d in ds)})
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    by={(d['arm'],d['index']):d for d in records}
    improved=sum(by['original',i]['semantic']<by['projection',i]['semantic'] for i in selected)
    worsened=sum(by['original',i]['semantic']>by['projection',i]['semantic'] for i in selected)
    save(out/'paired_outcomes.json',{'improved':improved,'worsened':worsened,'unchanged':len(selected)-improved-worsened,'note':'Exploratory, regression-enriched subset; conditional on original R1 memory. Not a population estimate.'})
    print('\n===== TARGETED PUNISHMENT ABLATION =====\n'+read(out/'summary.csv'),flush=True)
    print('Paired outcomes:',improved,'improved,',worsened,'worsened',flush=True)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--verify-only',action='store_true'); ap.add_argument('--worker',nargs=5,help=argparse.SUPPRESS); args=ap.parse_args()
    root=Path.cwd().resolve()
    if args.worker:
        arm,base,idx,mode,ident=args.worker; worker(root,arm,Path(base),int(idx),mode,ident); return
    unit_test()
    local=root/'references/ReMindRAG_local/ReMindRag/database/chromaDB.py'; original=root/'references/ReMindRAG_official/ReMindRag/database/chromaDB.py'
    same=method_ast(local)==method_ast(original)
    print('Original/local punishment method AST identical:',same,flush=True)
    require(same,'Original/local punishment differs: inspect diff before ablation')
    if args.verify_only: return
    require((root/'phase4_pipeline.py').is_file(),'Existing phase4_pipeline.py required at project root')
    out=root/'artifacts/phase5/targeted_punishment_v1'; out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(out/'.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows=load(root/'artifacts/data/prepared/main_independent.json'); require(len(rows)==len({r['_id'] for r in rows})==100,'Expected 100 unique rows')
    with (root/'artifacts/phase5/main_independent/transitions.csv').open() as f: transitions=[d for d in csv.DictReader(f) if d['from']=='R1' and d['to']=='R2']
    require(len(transitions)==100,'Expected 100 R1->R2 transitions')
    require(sorted(int(d['index']) for d in transitions if int(d['semantic_change'])==-1)==REGRESSIONS,'Regression set changed')
    rng=random.Random(123); changed=[]; unchanged=[]
    for d in transitions:
        i=int(d['index']); require(d['id']==rows[i]['_id'],'Transition identity mismatch')
        if i in REGRESSIONS: continue
        (changed if int(d['changed_memory_edges'] or 0)>0 else unchanged).append(i)
    controls=sorted(rng.sample(sorted(changed),3)+rng.sample(sorted(unchanged),3)); selected=sorted(REGRESSIONS+controls)
    src=root/'artifacts/official_experiments_v1'/SPLIT
    manifest={'script_sha':sha(__file__),'source_sha':sha(local),'official_source_sha':sha(original),'runner_sha':sha(root/'repro/scripts/official_experiment.py'),'evaluator_sha':sha(root/'repro/scripts/official_evaluate_main.py'),'dataset_sha':sha(root/'artifacts/data/prepared/main_independent.json'),'selected':selected,'regressions':REGRESSIONS,'controls':controls,'R1_fingerprints':{rows[i]['_id']:fingerprint(src/rows[i]['_id']/'R1') for i in selected}}
    mf=out/'manifest.json'
    if mf.exists(): require(load(mf)==manifest,'Input or script changed; preserve current output and use a new version directory')
    else: save(mf,manifest)
    print('Selected regressions:',REGRESSIONS,'controls:',controls,flush=True)
    env=os.environ.copy(); env['PYTHONPATH']=os.pathsep.join([str(root/'references/ReMindRAG_local'),str(root),env.get('PYTHONPATH','')]); env['NLTK_DATA']=str(root/'.venv/nltk_data'); env.setdefault('OLLAMA_API_KEY','ollama'); env.setdefault('REMINDRAG_USE_LOCAL_EMBEDDING','1')
    for i in selected:
        ident=rows[i]['_id']; parent=src/ident/'R1'; t=load(parent/'training_record.json'); require(t['id']==ident and t['round']==1 and t['status']=='complete' and t['parent_unchanged'] is True,'Invalid R1 source')
        require((parent/'chroma_data/chroma.sqlite3').exists(),'Missing R1 database')
        for arm in ARMS:
            require(shutil.disk_usage(out).free>=20*1024**3,'Less than 20 GiB free')
            base=out/arm; folder=base/SPLIT/ident; dest=folder/'R1'
            if not dest.exists():
                folder.mkdir(parents=True,exist_ok=True); tmp=folder/'R1.copying'
                if tmp.exists(): shutil.rmtree(tmp)
                shutil.copytree(parent,tmp); tmp.rename(dest)
            require(fingerprint(dest)==manifest['R1_fingerprints'][ident],'Copied R1 checkpoint changed')
            for mode in ('train','test'):
                marker=folder/('R2/training_record.json' if mode=='train' else 'test_R2.json'); audit=folder/f'{mode}_R2_punishment_audit.json'
                if valid(marker,ident,mode) and audit.exists() and (mode!='train' or (folder/'R2/chroma_data/chroma.sqlite3').is_file()):
                    print(f'SKIP Q{i} {arm} {mode}',flush=True); continue
                # Never reuse a test if its training checkpoint is rebuilt.
                if mode=='train':
                    for p in (folder/'R2',folder/'test_R2.json',folder/'test_R2_punishment_audit.json',audit):
                        if p.exists(): p.rename(p.with_name(p.name+f'.incomplete.{time.time_ns()}'))
                else:
                    for p in (marker,audit):
                        if p.exists(): p.rename(p.with_name(p.name+f'.incomplete.{time.time_ns()}'))
                print(f'START Q{i} {arm} {mode} R2',flush=True)
                run_logged([sys.executable,'-u',str(Path(__file__).resolve()),'--worker',arm,str(base),str(i),mode,ident],root,env,out/'logs'/f'q{i:03d}_{arm}_{mode}.log')
                require(valid(marker,ident,mode) and audit.exists(),f'Invalid isolated output Q{i} {arm} {mode}')
                require(fingerprint(dest)==manifest['R1_fingerprints'][ident],'Isolated R1 changed')
                print(f'DONE Q{i} {arm} {mode} R2',flush=True)
        require(fingerprint(parent)==manifest['R1_fingerprints'][ident],'Original R1 changed')
    evaluate(root,out,selected,rows,env)
    print('TARGETED ABLATION COMPLETED:',out,flush=True)

if __name__=='__main__': main()
