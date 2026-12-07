"""Fixed factorial panel, companion controls and flow inputs."""
from pathlib import Path
from itertools import product
import hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
D=2*np.sin(.55)
BASE_OFFSET=.06497753047364141
def cases():
    rows=[]
    for a,re,r,c in product([1.5,4.5],[4,16],[2,6],[.15,.9]):
        rows.append((a,re,r,c,20,2.4/re,'factorial'))
    for re in [4,16]:rows.append((1.5,re,6,.9,20,.3,'matched_diffusivity'))
    for k in [5,80]:rows.append((4.5,16,2,.9,k,.15,'conductivity'))
    return rows
def key(case):
    a,re,r,c,k,alpha,group=case
    return f'A{a:g}_Re{re}_R{r}_c{c:g}_K{k}_alpha{alpha:g}'
def pathflow(a,re,r,h):return OUT/'flows'/f'A{a:g}_Re{re}_R{r:+d}_h{h}.npz'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def make_flow(args):
    from mac import solve,conductance
    a,re,r,h=args;p=pathflow(a,re,r,h)
    if p.exists():return
    u,v,w,meta=solve(h,r,a,re)
    np.savez_compressed(p,u=u,v=v,w=w,meta=json.dumps(dict(**meta,Re0=re,R=r,A=a,h=h,pressure=1/(re*conductance(a)),bulk=u[0].mean())))
    print(p.name,flush=True)
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    f=[(a,re,r,h) for a,re,r,h in product([1.5,4.5],[4,16],[-6,-2,2,6],[32,40])]
    with ProcessPoolExecutor(3) as pool:list(pool.map(make_flow,f))
