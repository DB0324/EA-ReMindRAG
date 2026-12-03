from __future__ import annotations
import argparse, json, random, hashlib
from pathlib import Path
from repro.config import load_config, artifact_path

def validate(rows):
    ids=[]
    for r in rows:
        if not isinstance(r,dict) or not r.get('_id') or not r.get('question') or not isinstance(r.get('context'),list): raise ValueError('Each row needs _id, question and context')
        ids.append(r['_id'])
    if len(ids)!=len(set(ids)): raise ValueError('Duplicate HotpotQA _id')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',required=True); ap.add_argument('--seed',type=int); ap.add_argument('--input'); args=ap.parse_args()
    cfg=load_config(args.config); src=Path(args.input or cfg['paths']['raw_data']); src=src if src.is_absolute() else Path(cfg['_root'])/src
    if not src.exists(): raise FileNotFoundError(f'Input dataset not found: {src}. Download official HotpotQA data into artifacts/data/raw.')
    rows=json.loads(src.read_text()); validate(rows); rng=random.Random(args.seed or cfg.get('seed',123)); ordered=list(rows); rng.shuffle(ordered)
    n=cfg.get('experiment',{}).get('main_size',100); pilot=min(cfg.get('experiment',{}).get('pilot_size',10),len(ordered)); out=Path(cfg['_root'])/'artifacts/data/prepared'; out.mkdir(parents=True,exist_ok=True)
    for name,subset in [('pilot',ordered[:pilot]),('main',ordered[:min(n,len(ordered))])]:
        (out/f'{name}.json').write_text(json.dumps(subset,indent=2)); (out/f'{name}_manifest.json').write_text(json.dumps([{'id':r['_id'],'context_hash':hashlib.sha256(json.dumps(r['context'],sort_keys=True).encode()).hexdigest()} for r in subset],indent=2))
    print(f'Prepared {len(ordered)} rows; pilot={pilot}, main={min(n,len(ordered))}')
if __name__=='__main__': main()

