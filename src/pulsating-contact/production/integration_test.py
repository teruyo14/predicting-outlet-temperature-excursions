"""Exercise the scoring, resume, corruption detection and exported archive on synthetic signals."""
from pathlib import Path
from zipfile import ZipFile
import sys,json,tempfile,hashlib,ast
import numpy as np
base=Path(__file__).resolve().parents[2]
tmp=Path(tempfile.mkdtemp(prefix='duct-contact-test-'))
with ZipFile(base/'release/R80_Conjugate_Pulsation_Inputs.zip') as z:z.extractall(tmp/'clean')
sys.path.insert(0,str(tmp/'clean/code'))
from design import pairs,phases,TOTAL,LAGS
from storage import ROOT,sha,verify,commit,read,path,audit_required
from score import forecast,combine
from run import collect
identity=verify()
st=tmp/'synthetic';cache=tmp/'cache';cache.mkdir()
for g,c in pairs():
    steps=forecast(c).copy()
    if c['anchor']:
        with np.load(ROOT/'anchors'/(g+'.npz')) as z:steps[:,:193]=z['y'][:,0,:]
    y=np.concatenate([steps[:,None,:],combine(steps,c['period'])],axis=1)
    for i in phases(c):
        p=path(st,g,c,i)
        audit=y[i,5] if audit_required(c,i) else np.array([])
        commit(p,identity,g,c,i,y[i],audit)
assert read(p,'wrong_run',g,c,i) is None
last=p.read_bytes();p.write_bytes(b'bad');assert read(p,identity,g,c,i) is None;p.write_bytes(last)
target,ok=collect(st,cache,tmp,identity,dict(test_only=True))
assert ok
with ZipFile(target) as z:
    raw=[k for k in z.namelist() if k.startswith('raw/')]
    assert len(raw)*10==TOTAL
    for line in z.read('MANIFEST.sha256').decode().splitlines():
        d,k=line.split('  ',1);assert hashlib.sha256(z.read(k)).hexdigest()==d
    s=json.loads(z.read('scores/summary.json'))
    assert s['gpu32']['material_phase']['phase_material_cases']==512 and s['gpu48']['material_phase']['phase_material_cases']==256
    assert s['gpu32']['material_phase']['exact']==512
# Change one trace to exercise the diagnostics route.
g,c=pairs()[0];i=0;p=path(st,g,c,i);y,a=read(p,identity,g,c,i);y[1,20]+=.002;commit(p,identity,g,c,i,y,a)
diag,ok=collect(st,cache,tmp,identity,dict(test_only=True))
assert not ok and 'Diagnostics' in diag.name
print('Validated independent clean import, normal and diagnostics exports, raw count, integrity manifest, resume identity and corruption handling.')
