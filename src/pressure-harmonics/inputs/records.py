import hashlib, json, os, tempfile, zipfile
from pathlib import Path
import numpy as np
from design import CASES,COMMANDS,STAGES
ROOT=Path(__file__).resolve().parents[1]
ANCHORS=[c['id'] for c in CASES if c['fine']][::15]
def digest(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()
def check_lock():
    lock=json.loads((ROOT/'LOCK.json').read_text())
    for key,value in lock['sha256'].items():
        if digest(ROOT/key)!=value:raise ValueError(f'固定データが一致しません {key}')
    if lock['cases']!=CASES:raise ValueError('異なる計算条件')
    return digest(ROOT/'LOCK.json')
def grids_cases():
    return [(g,c) for g in STAGES for c in CASES if g=='gpu32' or c['fine']]
def where(store,g,c,i):
    return Path(store)/g/c['id']/f'phase{i:02d}.npz'
def commit(p,**kw):
    p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent,suffix='.npz',delete=False) as tmp: name=tmp.name
    try:
        np.savez_compressed(name,**kw);os.replace(name,p)
    finally:Path(name).unlink(missing_ok=True)
def read(p,run,g,c,i):
    try:
        with np.load(p,allow_pickle=False) as z:
            y=z['y'];audit=z['native'];required=c['id'] in ANCHORS and i==3
            if (str(z['run'])!=run or str(z['grid'])!=g or str(z['case'])!=c['id'] or int(z['phase'])!=i
                or y.shape!=(10,193) or y.dtype!=np.float64 or not np.isfinite(y).all() or np.max(abs(y))>=5 or np.any(y[:,0]!=0)
                or audit.shape!=((193,) if required else (0,)) or not np.isfinite(audit).all()
                or str(z['sha'])!=hashlib.sha256(y.tobytes()+audit.tobytes()).hexdigest()):return None
            return y,audit
    except (OSError,KeyError,ValueError,EOFError,zipfile.BadZipFile):return None
def emit(**data):
    print('@R74 '+json.dumps(data,ensure_ascii=False),flush=True)
