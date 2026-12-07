import hashlib, json, os, tempfile, zipfile
from pathlib import Path
import numpy as np
from design import CASES, HORIZON

ROOT=Path(__file__).resolve().parents[1]
NS=64*HORIZON+1

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()

def verify():
    p=ROOT/'LOCK.json'; spec=json.loads(p.read_text())
    if spec['cases']!=CASES:raise ValueError('実験条件が一致しません')
    for name,d in spec['files'].items():
        if sha(ROOT/name)!=d:raise ValueError('入力ハッシュ不一致 '+name)
    return sha(p)

def path(store,g,c,i):
    return Path(store)/g/c['id']/f'phase{i:02d}.npz'

def audit_required(c,i):
    return (c['anchor'] and i==3) or (c['width']==2 and c['rotation']==-4 and c['capacity']==1.2
            and c['resistance']==.5 and c['period']==1 and i==0)

def commit(p,run,g,c,i,y,audit):
    p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent,suffix='.npz',delete=False) as tmp:name=tmp.name
    try:
        np.savez_compressed(name,run=run,grid=g,case=c['id'],phase=i,y=y,native=audit,
                            sha=hashlib.sha256(y.tobytes()+audit.tobytes()).hexdigest())
        os.replace(name,p)
    finally:Path(name).unlink(missing_ok=True)

def read(p,run,g,c,i):
    try:
        with np.load(p,allow_pickle=False) as z:
            y=z['y'];a=z['native']
            if (str(z['run']),str(z['grid']),str(z['case']),int(z['phase']))!=(run,g,c['id'],i):return None
            if (y.shape!=(10,NS) or y.dtype!=np.float64 or not np.isfinite(y).all() or np.any(y[:,0]!=0)
                    or abs(y).max()>=5 or a.shape!=((NS,) if audit_required(c,i) else (0,)) or not np.isfinite(a).all()
                    or str(z['sha'])!=hashlib.sha256(y.tobytes()+a.tobytes()).hexdigest()):return None
            return y,a
    except (KeyError,ValueError,OSError,EOFError,zipfile.BadZipFile):return None

def emit(**kw):
    print('@R80 '+json.dumps(kw,ensure_ascii=False),flush=True)
