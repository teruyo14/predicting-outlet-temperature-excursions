"""Three-dimensional step and reversal integrations for a split heater. Times use L/U0."""
import argparse
import itertools
import os
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from coefficients import coefficients, model

HERE = Path(__file__).resolve().parent
DT = 1 / 320
HORIZON = 6.
D = 2*np.sin(.55)
GRIDS = {64:(64,32,16,4), 96:(96,64,32,8), 128:(128,96,48,8),
         160:(160,112,56,12), 192:(192,144,72,12)}

def arguments(nx,r,capacity,k,split):
    nx,nz,ny,ns=GRIDS[nx]
    with np.load(HERE/f'q27_h64_x33_r{r}.npz') as f:
        u=f['u']
    args=coefficients((nx,nz,ny),ns,capacity,True,supplied=u,conductivity=k)
    index=round(nx*split)
    assert abs(nx*split-index)<1e-10
    profile=[]
    for length,sign in [(index,1),(nx-index,-1)]:
        q=(np.arange(length)+.5)/length-.5
        profile.extend(sign*q/np.sqrt(np.sum(q*q)/nx))
    q=np.array(profile)/np.sqrt(2.)
    assert abs(q.sum())<1e-12 and abs(np.mean(q*q)-1)<5e-15
    args[-2].reshape(nz//2,ny+ns,nx)[:,0,:]=q/(.2/ns*capacity)
    return (nx,nz//2,ny+ns),args

def cpu_step(shape,args,commands,sub):
    y=np.zeros(len(commands)//sub+1)
    model()(*shape,len(y)-1,sub,2,DT/sub,*args,np.ascontiguousarray(commands,dtype=float),y)
    if not np.isfinite(y).all():raise FloatingPointError('nonfinite solution')
    return y

def case_path(out,nx,r,c,k,f,sub):
    return out/f'x{nx}_R{r}_c{c:g}_k{k:g}_f{f:g}_s{sub}.npz'

def integrate(out,case,backend=cpu_step,sub=2,check_direct=False):
    nx,r,c,k,f=case
    file=case_path(out,*case,sub)
    if file.exists():
        try:
            with np.load(file) as saved:
                y=saved['g'];expected=round(HORIZON/DT)+1
                valid=(y.shape==(expected,) and np.isfinite(y).all() and np.ptp(y)>0 and
                       tuple(saved['grid'])==GRIDS[nx] and float(saved['dt'])==DT and
                       (int(saved['R']),float(saved['c']),float(saved['k']),float(saved['split']),int(saved['sub']))==(r,c,k,f,sub))
                if check_direct:
                    valid=valid and saved['direct'].shape==(2,expected) and np.isfinite(saved['direct']).all()
                    valid=valid and np.array_equal(saved['lags'],[abs(int(y.argmax())-int(y.argmin())),round(.325/DT)])
                if valid:return 'cached'
        except (OSError,ValueError,KeyError,EOFError,zipfile.BadZipFile):
            pass
    shape,args=arguments(*case)
    n=round(HORIZON/DT)
    step=backend(shape,args,np.ones(n*sub),sub)
    ilo,ihi=int(np.argmin(step)),int(np.argmax(step)); gap=abs(ihi-ilo)
    result=dict(g=step,dt=DT,sub=sub,grid=GRIDS[nx],R=r,c=c,k=k,split=f)
    if check_direct:
        # Use the predicted interval, then a prescribed interval away from alignment.
        gaps=[gap,round(.325/DT)];direct=[]
        for lag in gaps:
            cmd=np.zeros(n*sub);cmd[:lag*sub]=D
            direct.append(backend(shape,args,cmd,sub))
        result.update(direct=np.array(direct),lags=np.array(gaps))
    tmp=file.with_suffix('.partial')
    with tmp.open('wb') as handle:np.savez_compressed(handle,**result)
    tmp.replace(file)
    return 'calculated'

def execute(task):
    out,case=task
    nx,r,c,k,f=case
    direct=nx==96 and c==.9 and ((k==5 and f==.25) or (k==40 and f==.75))
    return case,integrate(out,case,check_direct=direct)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('out',type=Path);parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--interior',action='store_true',help='Solve at withheld conductivities 10 and 20.')
    a=parser.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    jobs=list(itertools.product((64,96),(-4,0,4),(.3,.9),((10,20) if a.interior else (5,40)),(.25,.5,.75)))
    t=time.monotonic()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i,(case,status) in enumerate(pool.map(execute,((a.out,x) for x in jobs)),1):
            print(i,'/',len(jobs),case,status,round(time.monotonic()-t,1),flush=True)
