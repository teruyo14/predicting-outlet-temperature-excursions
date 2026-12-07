from pathlib import Path
import sys, csv, json
from zipfile import ZipFile
from io import BytesIO
import numpy as np
from mac import solve
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.append(str(ROOT/'lbm'))
from flow import duct
OUT=HERE/'results';OUT.mkdir(exist_ok=True)
def reference(h,r):
    with ZipFile(ROOT/'results/l4/PRFluids_A100_PRODUCTION_results.zip') as z:
        name=next(n for n in z.namelist() if n.split('/')[-1]==f'q27_h{h}_x{h//2+1}_r{r}.npz')
        with np.load(BytesIO(z.read(name))) as f:return f['u']
def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def run():
    rows=[]
    for h in (16,32,48,64,96):
        for r in ((0,-4,4) if h!=96 else (0,-4)):
            f=OUT/f'mac_h{h}_r{r}.npz'
            if not f.exists():
                cells,checks=solve(h,r)
                np.savez_compressed(f,u=cells,checks=json.dumps(checks))
            with np.load(f) as a:m=a['u'];checks=json.loads(str(a['checks']))
            row=dict(h=h,R=r,MAC_bulk=m[0].mean(),MAC_secondary=np.hypot(m[1],m[2]).max(),exact_axial='',LBM_bulk='',LBM_secondary='',rel_axial='',rel_secondary='',**checks)
            if not r:
                ref=duct(h)[0]
                row['exact_axial']=np.linalg.norm(m[0]-ref)/np.linalg.norm(ref)
            if h<=64:
                b=reference(h,r)
                row.update(LBM_bulk=b[0].mean(),LBM_secondary=np.hypot(b[1],b[2]).max(),
                           rel_axial=np.linalg.norm(m[0]-b[0])/np.linalg.norm(b[0]),
                           rel_secondary=np.linalg.norm(m[1:]-b[1:])/np.linalg.norm(b[1:]) if r else '')
            rows.append(row);write('momentum.csv',rows)
            print(h,r,row['MAC_bulk'],row['rel_axial'],row['rel_secondary'],flush=True)
if __name__=='__main__':run()
