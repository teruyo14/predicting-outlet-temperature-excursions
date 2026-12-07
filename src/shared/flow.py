"""Compute independent steady velocity fields without using any thermal observations."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, json, sys
from mac import solve,conductance
ROOT=Path(__file__).resolve().parents[1]
FIELDS=ROOT/'results'/'flows'
def filename(a,r,h): return FIELDS/f'A{a:g}_R{r:+d}_h{h}.npz'
def job(case):
    a,r,h=case
    f=filename(a,r,h); FIELDS.mkdir(parents=True,exist_ok=True)
    if f.exists(): return
    u,v,w,meta=solve(h,r,a)
    meta.update(aspect=a,rotation=r,h=h,Re0=8,pressure=1/(8*conductance(a)),bulk=u[0].mean())
    if r==0: assert abs(u[0].mean()-1)<.012 and np.abs(u[1:]).max()<1e-9
    np.savez_compressed(f,u=u,v=v,w=w,metadata=json.dumps(meta))
    print(f.name, round(meta['bulk'],7),flush=True)
if __name__=='__main__':
    h=int(sys.argv[1])
    cases=[(a,r,h) for a in [3.,1.,1.5,2.,4.,6.] for r in ([-4,4,0] if h==32 else [-4,4])]
    with ProcessPoolExecutor(2) as pool: list(pool.map(job,cases))
