"""Post-score field verification at the left-peak time of the positive-rotation short duct."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import subprocess,ctypes as ct,sys,json,os
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'code'),str(ROOT/'parity')]
import parity_study as ps
from study import GRIDS,D,thermal_inputs,sha,key
from basis import outlet_weights,span_flux
OUT=ps.OUT/'fields'
def capture(grid):
    lock,doc=ps.check();case=(40,.15,15,4);prior=np.load(ps.OUT/'returns'/(key(case)+'.npz'))
    time=float(prior['t'][np.argmax(abs(prior['left']))]);lag=float(prior['lag'])
    nx,h,ns,sub=GRIDS[grid];nz=round(2.5*h);n=round(time*320);dt=1/(sub*320)
    assert abs(n/320-time)<1e-12 and abs(round(lag/dt)*dt-lag)<1e-12
    src=ps.HERE/'thermal_ports.cpp';lib=OUT/('capture-'+sha(src)[:10]+'.so')
    if not lib.exists():
        tmp=lib.with_suffix('.'+str(os.getpid())+'.so');subprocess.run(['c++','-DCAPTURE','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(src),'-o',str(tmp)],check=True);tmp.replace(lib)
    v,div=thermal_inputs(2.5,10,4,.8,20,40/(10*15),nx,h,ns,'split',48,40,.15)
    v[6].reshape(nz,h+ns,nx)[:,0,:]*=(1+span_flux(nz,1)[:,None])/np.sqrt(2)
    U=v[7].reshape(nz,h+ns);beta=U[:nz//2].sum()/U.sum();dw=outlet_weights(U,1).ravel()
    t=np.arange(n+1)/320;cmd=np.zeros(n*sub);cmd[:round(lag/dt)]=D;y=np.zeros(n+1);dif=y.copy();field=np.zeros((nz,h+ns,nx))
    ptr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');fn=ct.CDLL(str(lib)).response
    fn.argtypes=[ct.c_int]*6+[ct.c_double]+[ptr]*13;fn.restype=None
    fn(nx,nz,h+ns,n,sub,2,dt,*v,cmd,y,dw,dif,field.ravel())
    T=(1.5*field[:,ns:,-1]-.5*field[:,ns:,-2]);u=U[:,ns:];left=(u[:nz//2]*T[:nz//2]).sum()/u[:nz//2].sum();right=(u[nz//2:]*T[nz//2:]).sum()/u[nz//2:].sum();bulk=(u*T).sum()/u.sum()
    assert max(abs(bulk-y[-1]),abs((left-right)/2-dif[-1]))<1e-12
    if grid=='medium':assert abs(left-prior['left'][n])<1e-12
    np.savez_compressed(OUT/(grid+'.npz'),outlet=T,weight=u,time=time,lag=lag,lock=lock,t=t,bulk=y,left=y+2*(1-beta)*dif,right=y-2*beta*dif)
    return dict(grid=grid,time=time,lag=lag,bulk=bulk,left=left,right=right,minimum=T.min(),maximum=T.max())
if __name__=='__main__':
    OUT.mkdir(exist_ok=True); 
    with ProcessPoolExecutor(2) as p:rows=list(p.map(capture,['medium','fine']))
    (OUT/'readings.json').write_text(json.dumps(rows,indent=2));print(rows)

