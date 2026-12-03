from __future__ import annotations
import argparse, json, time, hashlib
from pathlib import Path
from repro.config import load_config, config_hash
from repro.adapter import OpenAIAdapter
from repro.state import MemorySnapshot, atomic_json, clone_snapshot
from repro.baselines import bm25_rank, full_context
from repro.core.embeddings import EmbeddingModel
from repro.core.traversal import GraphRetriever
from repro.core.memory_replay import update_edges

def answer_prompt(q, evidence=None):
    system='Answer the question concisely. Return only the short answer.'
    if evidence is not None: system += ' Use only the supplied evidence.'
    body=f'Question: {q}'
    if evidence is not None: body += '\nEvidence:\n'+'\n'.join(x['text'] for x in evidence)
    return [{'role':'system','content':system},{'role':'user','content':body}]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',required=True); ap.add_argument('--split',choices=['pilot','main'],default='pilot'); ap.add_argument('--arm',required=True,choices=['Cold','Memory','memory','Variants','variants','LLM','BM25','Dense','FullContext','baselines']); ap.add_argument('--rounds',type=int); ap.add_argument('--resume',action='store_true'); ap.add_argument('--dry-run',action='store_true'); args=ap.parse_args(); cfg=load_config(args.config); root=Path(cfg['_root'])
    arm={'memory':'Memory','variants':'Variants','baselines':'BM25'}.get(args.arm,args.arm); rows=json.loads((root/'artifacts/data/prepared'/f'{args.split}.json').read_text()); rounds=args.rounds if args.rounds is not None else (cfg['experiment']['memory_rounds'] if arm=='Memory' else 0)
    run_id=arm + ('__dry_run' if args.dry_run else ''); out=root/'artifacts/runs'/run_id; out.mkdir(parents=True,exist_ok=True); pred=out/'predictions.jsonl'; done=set()
    expected={'config_hash':config_hash(cfg),'arm':arm,'split':args.split,'dry_run':args.dry_run}
    metadata=out/'config.json'
    if args.resume and metadata.exists() and json.loads(metadata.read_text()) != expected: raise RuntimeError('Resume rejected: config, arm, split, or dry-run mode differs')
    if args.resume and pred.exists(): done={json.loads(x)['idempotency_key'] for x in pred.read_text().splitlines() if x.strip()}
    adapter=None if args.dry_run else OpenAIAdapter(cfg['model'],cfg['experiment']['retries']); emb=EmbeddingModel(cfg.get('embedding',{}).get('name','nomic-ai/nomic-embed-text-v2-moe'),cfg.get('embedding',{}).get('device','cpu'))
    with pred.open('a') as f:
      for row in rows:
        graph_key=hashlib.sha256((row['_id']+config_hash(cfg)).encode()).hexdigest()[:16]; pristine=root/'artifacts/graphs'/graph_key/'pristine'; graph_dir=root/'artifacts/graphs'/graph_key/'branches'/run_id
        if not pristine.exists(): raise FileNotFoundError(f'Missing pristine graph {pristine}; run build_graphs first')
        if not graph_dir.exists(): clone_snapshot(pristine, graph_dir)
        graph_path=graph_dir/'graph.json'; graph=json.loads(graph_path.read_text()); retriever=GraphRetriever(graph,emb,cfg.get('rag',{}).get('max_jumps',10),cfg.get('rag',{}).get('search_key_nums',2),cfg.get('rag',{}).get('strong_connection_threshold',0.55))
        for rnd in range(rounds+1):
          key=f'{arm}:{row["_id"]}:{rnd}:origin'
          if key in done: continue
          if arm=='LLM': evidence=None; retrieval={'chunks':[],'edges':[],'replayed_edges':[],'seed_nodes':[]}
          elif arm=='BM25': evidence=bm25_rank(row['question'],graph['chunks'],k=5); retrieval={'chunks':evidence,'edges':[],'replayed_edges':[],'seed_nodes':[]}
          elif arm=='FullContext': evidence=full_context(graph['chunks']); retrieval={'chunks':evidence,'edges':[],'replayed_edges':[],'seed_nodes':[]}
          elif arm=='Dense':
            q=emb.query(row['question']); evidence=sorted(graph['chunks'],key=lambda c: float(q@emb.query(c['text'])),reverse=True)[:5]; retrieval={'chunks':evidence,'edges':[],'replayed_edges':[],'seed_nodes':[]}
          else:
            retrieval=retriever.retrieve(row['question'],use_memory=(arm in ('Memory','Variants') and rnd>0)); evidence=retrieval['chunks']
          started=time.monotonic(); usage=None; status='ok'; raw='[dry-run]' if args.dry_run else ''
          try:
            if adapter:
              c=adapter.complete(answer_prompt(row['question'],evidence),stage='answer'); raw,usage=c.text,c.usage
          except Exception: status='error'; raw=''
          update_enabled=arm=='Memory' and rnd<rounds and not args.dry_run
          traversed=[e['id'] for e in retrieval.get('edges',[])]; state_event=None
          if update_enabled and status=='ok' and traversed:
            qv=emb.query(row['question']); update_edges(graph,traversed,qv,effective=bool(raw)); graph_path.write_text(json.dumps(graph,indent=2)); snap=MemorySnapshot(graph_dir); state=snap.load(); state['events'].append({'round':rnd,'idempotency_key':key,'edge_ids':traversed,'effective':bool(raw)}); state['edges']={e['id']:e.get('embedding',[]) for e in graph['edges'] if e['id'] in traversed}; snap.commit(state); state_event=True
          rec={'run_id':run_id,'id':row['_id'],'variant':'origin','round':rnd,'graph_key':graph_key,'parent_state':f'{run_id}:{rnd-1}' if rnd else None,'update_enabled':update_enabled,'model':cfg['model']['name'],'status':status,'raw_answer':raw,'answer':raw,'retrieved_chunks':[{'title':x['title'],'sentence_index':x['sentence_index'],'id':x.get('id')} for x in evidence],'traversed_edges':traversed,'replayed_edges':len(retrieval.get('replayed_edges',[])),'replayed_edge_ids':[e['id'] for e in retrieval.get('replayed_edges',[])],'seed_nodes':retrieval.get('seed_nodes',[]),'expansion_steps':len(traversed),'traversal_calls':0 if arm in ('LLM','BM25','Dense','FullContext') else 1,'traversal_tokens':None,'query_total_tokens':(usage or {}).get('total_tokens') if usage else None,'latency_ms':(time.monotonic()-started)*1000,'stop_reason':'completed' if status=='ok' else 'error','idempotency_key':key,'dry_run':args.dry_run}
          f.write(json.dumps(rec)+'\n'); f.flush()
    atomic_json(metadata,expected); print(f'Wrote {pred}')
if __name__=='__main__': main()
