from __future__ import annotations
import hashlib, json
from pathlib import Path
import yaml

def load_config(path: str | Path) -> dict:
    p = Path(path).resolve(); data = yaml.safe_load(p.read_text()) or {}
    data['_config_path'] = str(p)
    root = Path(data.get('paths', {}).get('root', '.'))
    data['_root'] = str((p.parent.parent.parent / root).resolve() if not root.is_absolute() else root)
    return data

def config_hash(cfg: dict) -> str:
    clean = {k:v for k,v in cfg.items() if not k.startswith('_')}
    return hashlib.sha256(json.dumps(clean, sort_keys=True).encode()).hexdigest()

def artifact_path(cfg: dict, *parts: str) -> Path:
    p = Path(cfg['_root'])
    out = p.joinpath(*parts); out.parent.mkdir(parents=True, exist_ok=True); return out

