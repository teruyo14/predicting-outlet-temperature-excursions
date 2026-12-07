"""Direct reversals at the intervals selected solely from the two anchor materials."""
import argparse,csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
from experiment import case_path,arguments,cpu_step,DT,HORIZON,D

def solve(item):
    root,r,c,k,split=item
    def history(j):
        with np.load(case_path(root,96,r,c,j,split,2)) as z:return z['g']
    f=np.log(k/5)/np.log(8);guess=(1-f)*history(5)+f*history(40)
    lag=abs(int(guess.argmax())-int(guess.argmin()))
    target=root.parent/'reversals';target.mkdir(exist_ok=True)
    dest=case_path(target,96,r,c,k,split,2)
    if dest.exists():
        with np.load(dest) as s:
            if int(s['lag'])!=lag:raise ValueError('saved lag differs')
            direct=s['direct']
    else:
        shape,args=arguments(96,r,c,k,split);cmd=np.zeros(round(HORIZON/DT)*2);cmd[:lag*2]=D
        direct=cpu_step(shape,args,cmd,2);np.savez_compressed(dest,lag=lag,direct=direct,dt=DT)
    g=history(k);ref=D*(g-np.r_[np.zeros(lag),g[:-lag]])
    return dict(R=r,c=c,k=k,split=split,predicted_lag=lag*DT,
        direct_peak=np.max(abs(direct)),optimum=D*np.ptp(g),maxerr=float(abs(direct-ref).max()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('results',type=Path);a=p.parse_args()
    jobs=[(a.results,*z) for z in product((-4,0,4),(.3,.9),(10,20),(.25,.5,.75))]
    with ProcessPoolExecutor(max_workers=3) as pool:rows=list(pool.map(solve,jobs))
    with (a.results.parent/'material_direct.csv').open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
