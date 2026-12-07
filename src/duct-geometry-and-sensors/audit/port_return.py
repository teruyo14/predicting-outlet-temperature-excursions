"""Post-score direct actuation at the four previously locked left-half optimal lags."""
from pathlib import Path
import sys,json,csv,ctypes as ct
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'code'),str(ROOT/'parity')]
import parity_study as ps
from study import key,HORIZON,GRIDS,D,thermal_inputs
from basis import span_flux,outlet_weights
OUT=ps.OUT/'returns'
def trial(row):
    c=row['case'];l,dep,pr,r=c;nx,h,ns,sub=GRIDS['medium'];nz=round(2.5*h)
    lock,_=ps.check();p=OUT/(key(c)+'.npz');t=np.arange(HORIZON*320+1)/320
    lag=round(row['local_left']['lag']*320*sub)/(320*sub)
    if not p.exists():
        v,div=thermal_inputs(2.5,10,r,.8,20,l/(10*pr),nx,h,ns,'split',48,l,dep)
        v[6].reshape(nz,h+ns,nx)[:,0,:]*=(1+span_flux(nz,1)[:,None])/np.sqrt(2)
        U=v[7].reshape(nz,h+ns);beta=U[:nz//2].sum()/U.sum()
        n=len(t)-1;cmd=np.zeros(n*sub);cmd[:round(lag*320*sub)]=D
        y=np.zeros(n+1);d=y.copy();dw=outlet_weights(U,1).ravel()
        ptr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');fn=ct.CDLL(str(ps.compile())).response
        fn.argtypes=[ct.c_int]*6+[ct.c_double]+[ptr]*12;fn.restype=None
        fn(nx,nz,h+ns,n,sub,2,1/(320*sub),*v,cmd,y,dw,d)
        np.savez_compressed(p,t=t,bulk=y,left=y+2*(1-beta)*d,right=y-2*beta*d,lag=lag,lock=lock)
    with np.load(ps.OUT/'direct'/(key(c)+'_mixed_medium.npz')) as g,np.load(p) as out:
        assert str(out['lock'])==lock and float(out['lag'])==lag
        i=abs(out['left']).argmax()
        err=max(max(abs(out[ch]-D*(g[ch]-np.interp(t-lag,t,g[ch],left=0,right=g[ch][-1])))) for ch in ('bulk','left','right'))
        return dict(L=l,R=r,lag=lag,left_peak=abs(out['left'][i]),bulk_same_time=abs(out['bulk'][i]),bulk_peak=max(abs(out['bulk'])),right_peak=max(abs(out['right'])),time=t[i],reconstruction_error=err)
if __name__=='__main__':
    OUT.mkdir(exist_ok=True);lock,doc=ps.check()
    with ProcessPoolExecutor(2) as p:rows=list(p.map(trial,doc['rows']))
    with (OUT/'scores.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(rows)

