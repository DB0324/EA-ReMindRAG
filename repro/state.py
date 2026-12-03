from __future__ import annotations
import hashlib, json, os, shutil, tempfile
from pathlib import Path
import numpy as np

def edge_delta(x): return (2/np.pi) * np.cos((np.pi/2) * np.linalg.norm(x))
def positive_update(v, u): return np.asarray(v) + edge_delta(np.asarray(v)) * np.asarray(u)
def negative_update(v, u):
    v, u = np.asarray(v, dtype=float), np.asarray(u, dtype=float); return v - edge_delta(v @ u) * (v @ u) * u

class MemorySnapshot:
    def __init__(self, path: str | Path): self.path = Path(path); self.path.mkdir(parents=True, exist_ok=True)
    @property
    def memory_file(self): return self.path/'memory.json'
    def load(self): return json.loads(self.memory_file.read_text()) if self.memory_file.exists() else {'edges':{},'events':[]}
    def checksum(self): return hashlib.sha256(json.dumps(self.load(), sort_keys=True).encode()).hexdigest()
    def commit(self, state: dict):
        fd, tmp = tempfile.mkstemp(prefix='.memory-', dir=self.path); os.close(fd)
        Path(tmp).write_text(json.dumps(state, sort_keys=True, indent=2)); os.replace(tmp, self.memory_file)

def clone_snapshot(src, dst):
    if Path(dst).exists(): shutil.rmtree(dst)
    shutil.copytree(src, dst)

def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.json-',dir=path.parent); os.close(fd); Path(tmp).write_text(json.dumps(value,indent=2,sort_keys=True)); os.replace(tmp,path)

