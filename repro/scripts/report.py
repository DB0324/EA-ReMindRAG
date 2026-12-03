from __future__ import annotations
import argparse,json,csv
from pathlib import Path
from repro.config import load_config
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--config',required=True); ap.add_argument('--split',default='main'); args=ap.parse_args(); root=Path(load_config(args.config)['_root']); rows=json.loads((root/'artifacts/reports/metrics.json').read_text()); out=root/'artifacts/reports/metrics.csv';
 groups={}
 for r in rows: groups.setdefault(r['run_id'],[]).append(r)
 with out.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['arm','n','em','f1','tokens','success']); w.writeheader()
  for arm,rs in sorted(groups.items()): w.writerow({'arm':arm,'n':len(rs),'em':sum(r.get('em',0) for r in rs)/len(rs),'f1':sum(r.get('f1',0) for r in rs)/len(rs),'tokens':sum(r.get('query_total_tokens') or 0 for r in rs)/len(rs),'success':sum(r.get('status')=='ok' for r in rs)/len(rs)})
 print(f'Wrote {out}')
if __name__=='__main__': main()

