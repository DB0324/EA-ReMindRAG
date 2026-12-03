#!/usr/bin/env python3
"""Phase 4: matched HotpotQA evaluation and cost analysis; run at repository root.
Only writes artifacts/phase4/main_independent. Optional replay uses disposable DB copies.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np

METHODS = ['LLM', 'BM25', 'Dense', 'FullContext']
ROUNDS = [f'R{i}' for i in range(4)]


def read(p):
    return json.loads(Path(p).read_text())


def save(p, data):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(tmp, p)


def write_csv(p, rows):
    if not rows:
        return
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with p.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def binary(x):
    if isinstance(x, bool): return int(x)
    if isinstance(x, (int, float)) and x in (0, 1): return int(x)
    if isinstance(x, str) and x.strip().lower().rstrip('.') in ('true','false','0','1'):
        return int(x.strip().lower().rstrip('.') in ('true','1'))
    return None


def first(d, keys):
    for key in keys:
        if key in d and d[key] is not None: return d[key]
    return None


def walk(obj):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values(): yield from walk(v)
    elif isinstance(obj, list):
        for v in obj: yield from walk(v)


def triple(q, pred, gold): return [q, pred, gold]


def recover_old(paths, items, trusted=False):
    """Reuse only exact raw-answer triples (or identity in a newly generated trusted copy)."""
    lookup={digest(triple(d['question'],d['prediction'],d['gold'])):d for d in items}
    by_id={}
    for d in items: by_id.setdefault(d['id'],[]).append(d)
    result={}; conflicts=set()
    raw_keys=('prediction','raw_prediction','original_prediction','raw_answer','original_response','original_answer','answer','response','raw_response','pred','raw','prediction_raw','answer_raw')
    for p in paths:
        if not p.exists(): continue
        for original in walk(read(p)):
            d=dict(original)
            for key in ('metrics','scores','evaluation'):
                if isinstance(original.get(key),dict):
                    for k,v in original[key].items(): d.setdefault(k,v)
            q=first(d,('question','query'))
            gold=first(d,('ground_truth','gold','gold_answer','reference_answer','reference','ground_truth_answer','target'))
            raw=[d[k] for k in raw_keys if isinstance(d.get(k),str)]
            ext=first(d,('extracted_answer','extracted_prediction','extracted','short_answer','normalized_prediction','rewritten_answer','prediction_extracted','answer_extracted','normalized_answer','extracted_pred','rewritten_prediction'))
            sem=binary(first(d,('semantic_correct','semantic_accuracy','semantic','semantic_match','judge_result','judge','is_correct','semantic_score','semantic_judgment','semantic_label','semantic_ok','judge_correct','semantic_valid')))
            if not isinstance(ext,str) or sem is None: continue
            matches=set()
            if isinstance(q,str) and isinstance(gold,str):
                for pred in raw:
                    k=digest(triple(q,pred,gold))
                    if k in lookup: matches.add(k)
            ident=first(d,('id','_id','question_id','qid','example_id'))
            method=d.get('method')
            rnd=d.get('round')
            if method is None and rnd is not None:
                method=str(rnd) if str(rnd).startswith('R') else 'R'+str(rnd)
            if isinstance(ident,str):
                for item in by_id.get(ident,[]):
                    if method is not None and item['method']!=method: continue
                    if q is not None and q!=item['question']: continue
                    if gold is not None and gold!=item['gold']: continue
                    if item['prediction'] in raw or (trusted and method==item['method'] and not raw):
                        matches.add(digest(triple(item['question'],item['prediction'],item['gold'])))
            if len(matches)!=1: continue
            k=next(iter(matches)); item={'extracted':ext,'semantic':sem,'origin':str(p)}
            if k in result and (result[k]['extracted'],result[k]['semantic'])!=(ext,sem): conflicts.add(k)
            else: result[k]=item
    for k in conflicts: result.pop(k,None)
    return result


def canonical_evaluation(root,out,rows,groups,kind):
    """Run the user's previously verified judge script, without changing prompt roles.
    Copies only JSON inputs, so no saved result or DB can be overwritten.
    """
    work=out/'canonical_judge'/kind
    work.mkdir(parents=True,exist_ok=True)
    source=root/'repro/scripts'/('official_evaluate_main.py' if kind=='official' else 'evaluate_baselines_main.py')
    require(source.is_file(),f'Missing verified evaluator: {source}')
    code=source.read_text()
    if kind=='official':
        require('range(2)' in code and 'len(records) == 200' in code,'Official evaluator no longer matches the verified R0-R1 script; inspect before changing it')
        code=code.replace('range(2)','range(4)').replace('len(records) == 200','len(records) == 400').replace('Expected 200 predictions','Expected 400 predictions')
        result_rel=Path('artifacts/official_experiments_v1/main_independent/evaluation/predictions.json')
        methods=ROUNDS
    else:
        result_rel=Path('artifacts/baseline_evaluation/main_independent/predictions.json')
        methods=METHODS
    script=work/'repro/scripts'/source.name; script.parent.mkdir(parents=True,exist_ok=True); script.write_text(code)
    data_rel=Path('artifacts/data/prepared/main_independent.json'); (work/data_rel).parent.mkdir(parents=True,exist_ok=True); shutil.copy2(root/data_rel,work/data_rel)
    for m in methods:
        for row in rows:
            origin=Path(groups[m][row['_id']]['source']); rel=origin.relative_to(root); target=work/rel; target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(origin,target)
    config_dir=work/'repro/configs'
    if not config_dir.exists(): shutil.copytree(root/'repro/configs',config_dir)
    # The original evaluator may have relative log paths.
    (work/'artifacts/logs').mkdir(parents=True,exist_ok=True)
    signature=digest({'code':code,'inputs':[(m,r['_id'],groups[m][r['_id']]['prediction'],groups[m][r['_id']]['gold']) for m in methods for r in rows]})
    marker=work/'completed.json'; result=work/result_rel
    if marker.exists() and result.exists() and read(marker).get('signature')==signature:
        print(f'Reusing completed canonical {kind} evaluation',flush=True)
        return result
    env=os.environ.copy(); env['PYTHONPATH']=os.pathsep.join([str(root/'references/ReMindRAG_local'),str(root),env.get('PYTHONPATH','')])
    print(f'Running existing {kind} evaluator in isolated output directory; no graph rebuild or training.',flush=True)
    # A previous interrupted canonical evaluation can be rerun; its original inputs are intact.
    with (work/'execution.log').open('a') as log:
        proc=subprocess.Popen([sys.executable,'-u',str(script)],cwd=work,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line,end='',flush=True); log.write(line); log.flush()
        rc=proc.wait()
    require(rc==0,f'Canonical {kind} evaluation failed; inspect {work/"execution.log"}')
    require(result.is_file(),f'Canonical output not found: {result}')
    save(marker,{'signature':signature,'result':str(result)})
    return result


def load_inputs(root):
    rows = read(root/'artifacts/data/prepared/main_independent.json')
    ids = [r['_id'] for r in rows]
    require(len(ids)==100 and len(set(ids))==100, 'Expected 100 unique main IDs')
    pilot = read(root/'artifacts/data/prepared/pilot.json')
    require(not set(ids)&{r['_id'] for r in pilot}, 'Pilot overlap detected')
    base = root/'artifacts/official_experiments_v1/main_independent'
    by_id = {r['_id']:r for r in rows}; groups = {m:{} for m in METHODS+ROUNDS}
    training = {r:[] for r in ROUNDS}
    for idx, row in enumerate(rows):
        ident = row['_id']; folder=base/ident
        for rnd, method in enumerate(ROUNDS):
            ck = folder/method
            marker = 'build_record.json' if rnd==0 else 'training_record.json'
            t = read(ck/marker)
            require(t.get('id')==ident and t.get('round')==rnd and t.get('status')=='complete' and t.get('mode')==('build' if rnd==0 else 'train'), f'Invalid checkpoint marker: {ident}/{method}')
            require((ck/'chroma_data/chroma.sqlite3').is_file(), f'Missing database: {ck}')
            if rnd: require(t.get('parent_unchanged') is True, f'Parent changed: {ident}/{method}')
            training[method].append(t)
            d=read(folder/f'test_{method}.json')
            require(d.get('id')==ident and d.get('round')==rnd and d.get('mode')=='test' and d.get('status')=='complete' and d.get('checkpoint_unchanged') is True, f'Invalid test: {ident}/{method}')
            require(d['question']==row['question'] and d['ground_truth']==row['answer'], f'Test question/gold mismatch: {ident}/{method}')
            s=d['statistics']; tokens=s['total_tokens']; calls=s['total_calls']
            require(isinstance(tokens,int) and tokens>0 and isinstance(calls,int) and calls>0, f'Invalid token/call counts: {ident}/{method}')
            groups[method][ident]={'index':idx,'id':ident,'method':method,'question':d['question'],'prediction':d['answer'],'gold':d['ground_truth'],'tokens':tokens,'calls':calls,'elapsed_seconds':float(d['elapsed_seconds']),'timing_scope':'official test wall time (includes setup/copy)','stats':s,'source':str(folder/f'test_{method}.json')}
    # Identify the one configuration with all four methods and matching IDs.
    candidates=[]
    for folder in (root/'artifacts/memory_experiments_v1').glob('*/main_independent/baselines'):
        found={}; good=True
        for method in METHODS:
            files=list((folder/method/'k5').glob('*.json'))
            if len(files)!=100: good=False; break
            records=[read(p) for p in files]
            if {d.get('id') for d in records}!=set(ids): good=False; break
            found[method]=list(zip(files,records))
        if good: candidates.append((folder,found))
    require(len(candidates)==1, f'Expected one complete baseline config, found {len(candidates)}')
    baseline_base, found=candidates[0]
    for method in METHODS:
        for p,d in found[method]:
            ident=d['id']; row=by_id[ident]
            require(d['status']=='ok' and d['method']==method and d['top_k']==5 and d['question']==row['question'] and d['ground_truth']==row['answer'], f'Invalid baseline: {p}')
            require(isinstance(d['query_total_tokens'],int) and d['query_total_tokens']>0, f'Missing tokens: {p}')
            groups[method][ident]={'index':ids.index(ident),'id':ident,'method':method,'question':d['question'],'prediction':d['answer'],'gold':d['ground_truth'],'tokens':d['query_total_tokens'],'calls':1,'elapsed_seconds':d['latency_ms']/1000,'timing_scope':'baseline retrieval + answer; excludes engine setup','retrieval_seconds':d['retrieval_latency_ms']/1000,'source':str(p)}
    print('Integrity: 100 questions, 400 official tests, 400 baselines, 400 build/train markers; no pilot overlap.',flush=True)
    print('Baseline path:',baseline_base,flush=True)
    return rows,groups,training,base


def evaluate(root,out,rows,groups,cfg):
    from repro.scripts.compare import exact_match,f1_score
    items=[groups[m][r['_id']] for m in METHODS+ROUNDS for r in rows]
    keys={digest(triple(d['question'],d['prediction'],d['gold'])) for d in items}
    sources=[root/'repro/scripts/official_evaluate_main.py',root/'repro/scripts/evaluate_baselines_main.py']
    require(all(p.is_file() for p in sources),'Missing a previously verified evaluation script')
    model_sig=digest({'model':cfg['model'],'evaluator_source_sha256':[hashlib.sha256(p.read_bytes()).hexdigest() for p in sources]})
    cache_path=out/'judge_cache.json'
    if cache_path.exists():
        state=read(cache_path); require(state.get('signature')==model_sig,'Judge configuration changed; archive phase4 output before rerunning')
    else: state={'signature':model_sig,'entries':{}}
    cache=state['entries']
    prior=recover_old([root/'artifacts/official_experiments_v1/main_independent/evaluation/predictions.json',root/'artifacts/baseline_evaluation/main_independent/predictions.json'],items)
    for k,v in prior.items(): cache.setdefault(k,v)
    save(cache_path,state)
    missing=keys-set(cache); initial=len(missing)
    print(f'Unique answers: {len(keys)}; reusable judgments: {len(keys)-initial}; remaining: {initial}',flush=True)
    for kind,methods in [('official',ROUNDS),('baseline',METHODS)]:
        needed={digest(triple(d['question'],d['prediction'],d['gold'])) for d in items if d['method'] in methods}-set(cache)
        if not needed: continue
        result=canonical_evaluation(root,out,rows,groups,kind)
        recovered=recover_old([result],items,trusted=True)
        for k,v in recovered.items(): cache.setdefault(k,v)
        save(cache_path,state)
        still=needed-set(cache)
        if still:
            sample=next((d for d in walk(read(result)) if any(k in d for k in ('id','_id','question','prediction','round','method'))),{})
            raise RuntimeError(f'{kind} evaluator produced results but {len(still)} judgments could not be matched. Inspect {result}; sample keys: {list(sample)}. No different judge has been substituted.')
    require(keys<=set(cache),'Missing judgments after canonical evaluation')
    for d in items:
        k=digest(triple(d['question'],d['prediction'],d['gold']))
        v=cache[k]; d.update(extracted=v['extracted'],semantic=int(v['semantic']),judge_origin=v['origin'])
        d.update(raw_em=float(exact_match(d['prediction'],d['gold'])),raw_f1=float(f1_score(d['prediction'],d['gold'])),ext_em=float(exact_match(d['extracted'],d['gold'])),ext_f1=float(f1_score(d['extracted'],d['gold'])))
        require(all(0<=d[x]<=1 for x in ('raw_em','raw_f1','ext_em','ext_f1')), 'Metric outside [0,1]; inspect scoring functions')
    save(out/'evaluation_run_statistics.json',{'unique_answers':len(keys),'reused_judgments_at_start':len(keys)-initial,'judgments_missing_at_start':initial,'newly_matched_judgments':initial,'note':'Canonical evaluator overhead is in canonical_judge/<kind>/execution.log and evaluator output. Existing judge records are reused when exact input matches.'})
    save(out/'predictions.json',items)
    write_csv(out/'per_question.csv',[{k:v for k,v in d.items() if k!='stats'} for d in items])
    return items


def mean(xs): return float(np.mean(xs))


def summarize(rows,groups):
    summary=[]
    for m in METHODS+ROUNDS:
        ds=[groups[m][r['_id']] for r in rows]
        a={'method':m,'n':len(ds)}
        for metric in ['raw_em','raw_f1','ext_em','ext_f1','semantic']: a[metric+'_pct']=100*mean([d[metric] for d in ds])
        a.update(avg_tokens=mean([d['tokens'] for d in ds]),median_tokens=float(np.median([d['tokens'] for d in ds])),total_tokens=sum(d['tokens'] for d in ds),avg_calls=mean([d['calls'] for d in ds]),avg_elapsed_seconds=mean([d['elapsed_seconds'] for d in ds]),median_elapsed_seconds=float(np.median([d['elapsed_seconds'] for d in ds])),timing_scope=ds[0]['timing_scope'])
        if 'retrieval_seconds' in ds[0]: a['avg_retrieval_seconds']=mean([d['retrieval_seconds'] for d in ds])
        summary.append(a)
    return summary


def mcnemar(a,b):
    better=int(np.sum((a==0)&(b==1))); worse=int(np.sum((a==1)&(b==0))); n=better+worse
    p=min(1.,2*sum(math.comb(n,k) for k in range(min(better,worse)+1))/(2**n)) if n else 1.
    return better,worse,p


def holm(records,field='p_exact'):
    order=sorted(range(len(records)),key=lambda i:records[i][field]); running=0.
    for rank,i in enumerate(order):
        running=max(running,min(1.,(len(order)-rank)*records[i][field])); records[i]['p_holm']=running


def ci(vals): return [float(x) for x in np.quantile(vals,[.025,.975])]


def statistical(rows,groups,boot):
    ids=[r['_id'] for r in rows]; rng=np.random.default_rng(123); draws=rng.integers(0,len(ids),size=(boot,len(ids)))
    pairs=[('R0','R1'),('R0','R2'),('R0','R3'),('R1','R2'),('R1','R3'),('R2','R3')]+[(m,'R3') for m in METHODS]
    records=[]; continuous=[]
    for a,b in pairs:
        for metric in ('semantic','raw_em','ext_em'):
            x=np.array([groups[a][i][metric] for i in ids]); y=np.array([groups[b][i][metric] for i in ids]); delta=100*(y-x)
            better,worse,p=mcnemar(x,y); lo,hi=ci(delta[draws].mean(axis=1))
            records.append({'reference':a,'comparison':b,'metric':metric,'difference_pp':mean(delta),'ci95_low_pp':lo,'ci95_high_pp':hi,'wrong_to_right':better,'right_to_wrong':worse,'p_exact':p})
        for metric in ('raw_f1','ext_f1','tokens','elapsed_seconds'):
            x=np.array([groups[a][i][metric] for i in ids],dtype=float); y=np.array([groups[b][i][metric] for i in ids],dtype=float); delta=y-x
            if metric.endswith('f1'): delta*=100
            lo,hi=ci(delta[draws].mean(axis=1)); result={'reference':a,'comparison':b,'metric':metric,'mean_difference':mean(delta),'ci95_low':lo,'ci95_high':hi}
            if metric=='tokens':
                savings=100*(1-y[draws].sum(axis=1)/x[draws].sum(axis=1)); l,h=ci(savings)
                result.update(token_reduction_pct=100*(1-y.sum()/x.sum()),reduction_ci95_low=l,reduction_ci95_high=h)
            if metric=='elapsed_seconds': result['note']='Cross-method timings have different scopes; within official rounds same scope.'
            continuous.append(result)
    for metric in ('semantic','raw_em','ext_em'): holm([d for d in records if d['metric']==metric])
    return records,continuous


def costs(rows,groups,training):
    ids=[r['_id'] for r in rows]; cold=sum(groups['R0'][i]['tokens'] for i in ids)
    build=sum(d['statistics']['total_tokens'] for d in training['R0']); cumulative=0; result=[]
    for rnd,m in enumerate(ROUNDS):
        train=0 if rnd==0 else sum(d['statistics']['total_tokens'] for d in training[m]); cumulative+=train
        warm=sum(groups[m][i]['tokens'] for i in ids); saved=cold-warm
        result.append({'round':m,'graph_build_tokens':build,'round_training_tokens':train,'cumulative_training_tokens':cumulative,'inference_tokens':warm,'inference_tokens_saved_vs_r0':saved,'reduction_pct':100*saved/cold,'break_even_passes':0 if rnd==0 else (math.ceil(cumulative/saved) if saved>0 else None),'tokens_reduced_questions':sum(groups[m][i]['tokens']<groups['R0'][i]['tokens'] for i in ids),'tokens_increased_questions':sum(groups[m][i]['tokens']>groups['R0'][i]['tokens'] for i in ids),'tokens_unchanged_questions':sum(groups[m][i]['tokens']==groups['R0'][i]['tokens'] for i in ids),'training_elapsed_seconds':sum(float(d['elapsed_seconds']) for d in training[m]) if rnd else 0})
    return result


def agent_breakdown(rows,groups):
    out=[]
    for m in ROUNDS:
        for r in rows:
            d=groups[m][r['_id']]; s=d['stats']
            for name,v in s.items():
                if isinstance(v,dict) and isinstance(v.get('total_tokens'),(int,float)):
                    out.append({'id':r['_id'],'round':m,'agent':name,'tokens':v['total_tokens'],'calls':v.get('calls'),'scope':'agent-level, not exact traversal-only'})
    return out


def replay(root,out,rows,groups,base):
    """Measure successful LLM tokens inside PathFinder.get_query_ans on fresh test copies.
    This is a new measurement, not historical recovery or a paper-equivalent definition.
    """
    import importlib
    from repro.adapter import OpenAIAdapter
    from repro.scripts.official_experiment import initialize_rag
    mod=importlib.import_module('ReMindRag.generator.pathfinder')
    classes=[v for v in vars(mod).values() if isinstance(v,type) and v.__module__==mod.__name__ and 'get_query_ans' in v.__dict__]
    require(len(classes)==1,'Cannot identify PathFinder class; inspect official source')
    cls=classes[0]; old_path=cls.get_query_ans; old_complete=OpenAIAdapter.complete
    active=0; counter={'tokens':0,'calls':0,'pathfinder_calls':0}
    def path_wrapper(self,*a,**kw):
        nonlocal active
        active+=1; counter['pathfinder_calls']+=1
        try: return old_path(self,*a,**kw)
        finally: active-=1
    def completion_wrapper(self,*a,**kw):
        result=old_complete(self,*a,**kw)
        if active:
            usage=result.usage or {}; require(isinstance(usage.get('total_tokens'),int),'Missing replay token count')
            counter['tokens']+=usage['total_tokens']; counter['calls']+=1
        return result
    cls.get_query_ans=path_wrapper; OpenAIAdapter.complete=completion_wrapper
    records=[]
    try:
        # Import once, replay serially, keep one disposable database copy at a time.
        for m in ROUNDS:
            for ix,row in enumerate(rows,1):
                ident=row['_id']; p=out/'traversal_replay'/m/f'{ident}.json'; source=base/ident/m
                signature=digest({'checkpoint_marker':read(source/('build_record.json' if m=='R0' else 'training_record.json')),'test':read(base/ident/f'test_{m}.json'),'scope':'PathFinder.get_query_ans/v1'})
                if p.exists():
                    rec=read(p); require(rec.get('signature')==signature,f'Stale replay: {p}'); records.append(rec); continue
                require(shutil.disk_usage(out).free>=20*1024**3,'Less than 20 GiB free: stop replay')
                with tempfile.TemporaryDirectory(prefix='phase4_replay_',dir=out) as td:
                    db=Path(td)/'database'; shutil.copytree(source,db)
                    rag,agents=initialize_rag(db)
                    counter.update(tokens=0,calls=0,pathfinder_calls=0); start=time.monotonic()
                    answer,chunks,edges=rag.generate_response(user_input=row['question'],chat_history=[],search_key_nums=2,max_jumps=10,max_split_question_num=1,force_do_rag=True,do_update=False)
                    rec={'id':ident,'round':m,'signature':signature,**counter,'elapsed_seconds':time.monotonic()-start,'answer_matches_saved':answer==groups[m][ident]['prediction'],'scope':'successful adapter calls within PathFinder.get_query_ans; replay'}
                    del rag,agents
                save(p,rec); records.append(rec)
                if ix%10==0 or ix==1: print(f'Traversal replay {m}: {ix}/100',flush=True)
    finally:
        cls.get_query_ans=old_path; OpenAIAdapter.complete=old_complete
    write_csv(out/'traversal_replay_per_question.csv',records)
    report=[]
    for m in ROUNDS:
        ds=[d for d in records if d['round']==m]; require(len(ds)==100,'Incomplete replay')
        require(any(d['pathfinder_calls']>0 for d in ds),f'No PathFinder instrumentation observed in {m}')
        report.append({'round':m,'n':len(ds),'mean_pathfinder_tokens':mean([d['tokens'] for d in ds]),'total_pathfinder_tokens':sum(d['tokens'] for d in ds),'mean_pathfinder_llm_calls':mean([d['calls'] for d in ds]),'same_answer_count':sum(d['answer_matches_saved'] for d in ds),'scope':'fresh instrumented replay, not historical tokens'})
    write_csv(out/'traversal_replay_summary.csv',report); save(out/'traversal_replay_summary.json',report)
    return report


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path.cwd()); ap.add_argument('--bootstrap',type=int,default=10000); ap.add_argument('--replay-traversal',action='store_true',help='Run 400 fresh instrumented tests on disposable DB copies; expensive'); args=ap.parse_args()
    root=args.root.resolve(); os.chdir(root); sys.path.insert(0,str(root)); sys.path.insert(0,str(root/'references/ReMindRAG_local'))
    os.environ.setdefault('NLTK_DATA',str(root/'.venv/nltk_data')); os.environ.setdefault('OLLAMA_API_KEY','ollama'); os.environ.setdefault('REMINDRAG_USE_LOCAL_EMBEDDING','1')
    require(args.bootstrap>=1000,'Use at least 1000 bootstrap samples')
    from repro.config import load_config
    cfg=load_config(str(root/'repro/configs/hotpot.yaml'))
    out=root/'artifacts/phase4/main_independent'; out.mkdir(parents=True,exist_ok=True)
    # Prevent simultaneous writers on this output directory.
    import fcntl
    lock=(out/'.lock').open('w'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows,groups,training,base=load_inputs(root)
    evaluate(root,out,rows,groups,cfg)
    summary=summarize(rows,groups); write_csv(out/'comparison.csv',summary); save(out/'comparison.json',summary)
    stat,continuous=statistical(rows,groups,args.bootstrap); write_csv(out/'mcnemar.csv',stat); write_csv(out/'paired_bootstrap.csv',continuous); save(out/'statistical_tests.json',{'mcnemar':stat,'paired_bootstrap':continuous,'bootstrap_samples':args.bootstrap,'seed':123,'holm_family':'10 comparisons per binary metric','ci_note':'95% percentile paired bootstrap; intervals not multiplicity adjusted'})
    cost=costs(rows,groups,training); write_csv(out/'training_cost.csv',cost); save(out/'training_cost.json',cost)
    agents=agent_breakdown(rows,groups); write_csv(out/'agent_tokens.csv',agents)
    if agents:
        ag=[]
        for m in ROUNDS:
            for name in sorted({d['agent'] for d in agents if d['round']==m}):
                ds=[d for d in agents if d['round']==m and d['agent']==name]
                ag.append({'round':m,'agent':name,'n':len(ds),'avg_tokens':mean([d['tokens'] for d in ds]),'total_tokens':sum(d['tokens'] for d in ds),'scope':'agent-level only'})
        write_csv(out/'agent_token_summary.csv',ag)
    print('\n===== FINAL MAIN COMPARISON =====')
    print(f'{"Method":<14}{"Raw EM":>9}{"Raw F1":>9}{"Ext EM":>9}{"Ext F1":>9}{"Semantic":>10}{"Avg tokens":>13}{"Mean sec":>10}')
    for d in summary: print(f'{d["method"]:<14}{d["raw_em_pct"]:9.2f}{d["raw_f1_pct"]:9.2f}{d["ext_em_pct"]:9.2f}{d["ext_f1_pct"]:9.2f}{d["semantic_pct"]:10.2f}{d["avg_tokens"]:13.2f}{d["avg_elapsed_seconds"]:10.2f}')
    print('\n===== COST / BREAK-EVEN =====')
    for d in cost: print(d['round'], 'training cumulative:',d['cumulative_training_tokens'],'token reduction %:',round(d['reduction_pct'],2),'break-even passes:',d['break_even_passes'])
    print('\n===== SEMANTIC MCNEMAR =====')
    for d in stat:
        if d['metric']=='semantic': print(d['reference'],'->',d['comparison'], 'delta pp:',round(d['difference_pp'],2),'discordant:',d['wrong_to_right'],d['right_to_wrong'],'p:',round(d['p_exact'],6),'Holm p:',round(d['p_holm'],6))
    # Check prior published-in-chat results as a diagnostic, not an enforced target.
    expected={'LLM':29,'BM25':62,'Dense':64,'FullContext':70,'R0':64,'R1':65}
    warnings=[f'{d["method"]}: prior semantic {expected[d["method"]]}%, current {d["semantic_pct"]:.2f}%' for d in summary if d['method'] in expected and abs(d['semantic_pct']-expected[d['method']])>1e-6]
    if warnings: print('WARNING: prior evaluation mismatch (inspect cache/judge):',warnings,flush=True)
    notes=['Historical traversal-only tokens are not recoverable from aggregate agent counters alone.','Official timing includes initialization and checkpoint copying; baseline timing excludes engine initialization.','Semantic judgments use the local model; cached judgments are reused only on matching question, raw answer and gold.','Repeated questions measure within-question memory reuse, not held-out transfer.','Token accounting excludes failed retries and non-LLM computation.','Q95 graph was recovered with a malformed-triple guard; direct-context baselines differ from graph-backed pilot storage.','Break-even assumes identical future repeated-query costs; shared graph build excluded.','Bootstrap intervals are paired and descriptive for this sample; Holm-adjusted McNemar p values are provided.']
    save(out/'analysis_manifest.json',{'status':'saved_analysis_complete','n':len(rows),'warnings':warnings,'limitations':notes,'traversal_replay_requested':args.replay_traversal})
    lines=['# Phase 4 — main evaluation','', '| Method | Raw EM | Raw F1 | Extracted EM | Extracted F1 | Semantic | Mean tokens | Mean seconds |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for d in summary: lines.append(f'| {d["method"]} | {d["raw_em_pct"]:.2f} | {d["raw_f1_pct"]:.2f} | {d["ext_em_pct"]:.2f} | {d["ext_f1_pct"]:.2f} | {d["semantic_pct"]:.2f} | {d["avg_tokens"]:.2f} | {d["avg_elapsed_seconds"]:.2f} |')
    lines+=['','## Cost and break-even','', '| Round | Cumulative training tokens | Inference reduction (%) | Break-even passes |','|---|---:|---:|---:|']
    for d in cost: lines.append(f'| {d["round"]} | {d["cumulative_training_tokens"]} | {d["reduction_pct"]:.2f} | {d["break_even_passes"]} |')
    lines+=['','## Limitations','']+['- '+x for x in notes]+['- '+x for x in warnings]
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    if args.replay_traversal:
        print('\n===== OPTIONAL TRAVERSAL REPLAY =====',flush=True)
        replay_report=replay(root,out,rows,groups,base)
        print(json.dumps(replay_report,indent=2),flush=True)
        manifest=read(out/'analysis_manifest.json'); manifest['status']='saved_analysis_and_traversal_replay_complete'; save(out/'analysis_manifest.json',manifest)
    else: print('\nExact traversal-only tokens: NOT AVAILABLE in saved aggregate records; optional --replay-traversal measures fresh PathFinder calls.')
    print('\nPHASE 4 SAVED ANALYSIS: COMPLETED\nOutput:',out,flush=True)

if __name__=='__main__': main()
