from pathlib import Path
import io,json,sys,zipfile
import numpy as np
root=Path(__file__).resolve().parents[1];p=root/'bundle';sys.path.insert(0,str(p/'code'))
from design import CASES,phases
from storage import sha
old=root.parent/'revision75/analysis/Rotating_Duct_R74_GPU_Results.zip'
cid='A4_P1_Re15_E45_H35_R+4'
with zipfile.ZipFile(old) as z:
    for grid in ('gpu32','gpu48'):
        data=[]
        for i in range(16):
            with np.load(io.BytesIO(z.read(f'raw/{grid}/{cid}/phase{i:02d}.npz'))) as f:data.append(f['y'])
        np.savez_compressed(p/'anchors'/(grid+'.npz'),y=np.stack(data))
for c in CASES:
    with np.load(p/'forecasts'/(c['id']+'.npz')) as z:
        y=z['steps'];assert y.shape==(len(phases(c)),385) and np.isfinite(y).all() and abs(y).max()<5
        if c['anchor']:
            with np.load(root.parent/'revision74/bundle/forecasts'/(cid+'.npz')) as prev:
                err=np.max(abs(prev['phase']-y[:,:193]))
                print('Legacy forecast max discrepancy',err);assert err<5.e-9
files=sorted([*p.glob('forecasts/*.npz'),*p.glob('anchors/*.npz'),p/'PROTOCOL.md',
              *[p/'code'/n for n in ('design.py','predict.py','reference.py','orbit.py','mac.py','direct.cpp','kernels.cu','gpu.py')]])
f=p/'FORECASTS.json'
with f.open('x') as out:json.dump(dict(cases=CASES,r74_archive_sha256=sha(old),files={str(n.relative_to(p)):sha(n) for n in files}),out,indent=1)
print('Forecast lock',sha(f))
