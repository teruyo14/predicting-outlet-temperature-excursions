"""Coupled grid refinement for the historical near-threshold positive-rotation case."""
from pathlib import Path
import ctypes as ct, os, time, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor,as_completed
from mac import solve
from design import ROOT,OUT,pathflow
from reference import compile_kernel,thermal_inputs
from forecast import extrema
def one(job):
 h,clock=job;nx=4*h;nz=2*h;ns=h//4;hm=2*h;n=6*clock*h;dt=6/n
 p=OUT/f'mesh_h{h}_k{clock}.npz'
 if p.exists():return p.name
 st=time.monotonic();f=pathflow(2,14,5,hm)
 if not f.exists():
    u,v,w,m=solve(hm,5,2,14)
    tmp=f.with_suffix(f'.{os.getpid()}.npz');np.savez_compressed(tmp,u=u,v=v,w=w,residual=m['residual'],div=m['div']);tmp.replace(f)
 z,div=thermal_inputs(2,14,5,1.1,30,2.4/14,nx,h,ns,'split',hm,50,.2)
 y=np.zeros(n+1);t=np.arange(n+1)*dt;cmd=np.ones(n)
 ptr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');fn=ct.CDLL(str(compile_kernel())).response
 fn.argtypes=[ct.c_int]*6+[ct.c_double]+[ptr]*10;fn.restype=None
 fn(nx,nz,h+ns,n,1,2,dt,*z,cmd,y);assert np.isfinite(y).all()
 tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,t=t,y=y,h=h,hm=hm,nx=nx,ns=ns,dt=dt,div=div,seconds=time.monotonic()-st);tmp.replace(p)
 return p.name,extrema(t,y)['ceiling']
if __name__=='__main__':
 (OUT/'flows').mkdir(exist_ok=True,parents=True);compile_kernel()
 with ProcessPoolExecutor(3) as pool:
    jobs=[(64,24),(48,24),(32,24),(24,24),(16,24),(12,24),(24,48)]
    for i,f in enumerate(as_completed([pool.submit(one,j) for j in jobs]),1):print(f'{i}/{len(jobs)}',f.result(),flush=True)

