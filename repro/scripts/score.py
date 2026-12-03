from __future__ import annotations
import argparse,json
from pathlib import Path
from repro.config import load_config
from repro.metrics import em,f1
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--config',required=True); ap.add_argument('--split',default='main'); ap.add_argument('--metrics',default='em,f1'); ap.add_argument('--resume',action='store_true'); args=ap.parse_args(); cfg=load_config(args.config); root=Path(cfg['_root']); gold={r['_id']:r for r in json.loads((root/'artifacts/data/prepared'/f'{args.split}.json').read_text())}; rows=[]
 for p in (root/'artifacts/runs').glob('*/predictions.jsonl'):
  for line in p.read_text().splitlines():
   if line.strip():
    r=json.loads(line)
    if r.get('dry_run') or r.get('raw_answer') == '[dry-run]' or r.get('status') != 'ok': continue
    g=gold.get(r['id'])
    if g:
     r.update({'em':em(r.get('answer',''),g.get('answer','')),'f1':f1(r.get('answer',''),g.get('answer',''))}); rows.append(r)
 out=root/'artifacts/reports'; out.mkdir(parents=True,exist_ok=True); (out/'metrics.json').write_text(json.dumps(rows,indent=2)); print(f'Scored {len(rows)} predictions')
if __name__=='__main__': main()

