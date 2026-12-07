"""Independent CPU integrations on the GPU thermal grid. Run python extended_checks.py material-transfer extracted_gpu_dir output_dir."""
import csv, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
src,raw,out=map(lambda s:Path(s).resolve(),sys.argv[1:4]);sys.path.insert(0,str(src))
from experiment import arguments,cpu_step,DT,D,case_path
out.mkdir(parents=True,exist_ok=True)
def solve(case):
    R,c,k,f,mode=case;sub=2;T=12 if mode=='tail' else 6
    dest=out/f'{mode}_R{R}_c{c:g}_K{k}_f{f:g}.npz'
    def history(K):
        with np.load(case_path(raw/'results',192,R,c,K,f,2)) as d:return d['g']
    g=history(k)
    cmd=np.ones(round(T/DT)*sub)
    lag=-1
    if mode=='reverse':
        w=np.log(k/5)/np.log(8);guess=(1-w)*history(5)+w*history(40)
        lag=abs(int(guess.argmax())-int(guess.argmin()));cmd[:]=0;cmd[:lag*sub]=D
    if dest.exists():
        with np.load(dest) as z:y=z['y']
    else:
        shape,args=arguments(192,R,c,k,f);y=cpu_step(shape,args,cmd,sub);np.savez_compressed(dest,y=y,dt=DT,lag=lag)
    target=g if mode=='tail' else D*(g-np.r_[np.zeros(lag),g[:-lag]])
    row=dict(R=R,c=c,k=k,split=f,mode=mode,horizon=T,lag=lag*DT if lag>=0 else '',maxerr=np.max(abs(y[:len(g)]-target)),peak=D*np.ptp(y) if mode=='tail' else abs(y).max(),gpu_optimal_peak=D*np.ptp(g),endpoint=y[-1],min_time=int(y.argmin())*DT,max_time=int(y.argmax())*DT)
    print(row,flush=True);return row
if __name__=='__main__':
    cases=[(0,1.5,5,.625,'tail'),(-4,1.5,40,.25,'tail'),(0,1.5,20,.25,'reverse'),(-4,.9,20,.5,'reverse')]
    with ProcessPoolExecutor(max_workers=3) as pool:rows=list(pool.map(solve,cases))
    with (out/'checks.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
