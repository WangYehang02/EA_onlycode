"""Inference/evaluation I/O without importing the training runtime."""
from pathlib import Path
import hashlib,json
import numpy as np
R=Path(__file__).resolve().parent.parent
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    s=json.dumps(x,indent=2,allow_nan=False)
    with Path(p).open('x') as f:f.write(s)
def bind(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(8388608):h.update(b)
    q=p.resolve();name=q.relative_to(R.resolve()).as_posix() if q.is_relative_to(R.resolve()) else str(q)
    return dict(path=name,bytes=p.stat().st_size,sha256=h.hexdigest())
def load(p,keys=None):
    with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in (f.files if keys is None else keys)}
