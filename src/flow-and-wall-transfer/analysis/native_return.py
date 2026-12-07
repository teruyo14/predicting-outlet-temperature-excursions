"""Resolve the half-sample interpolation error in the directly applied reversals."""
from score import *
import ctypes as ct
from reference import compile_kernel,thermal_inputs
from concurrent.futures import ProcessPoolExecutor
def verify(item):
    i,s,lock=item;cse=cases()[i];a,re,r,c,k,alpha,_=cse
    t,y,lag=waveform(cse,s,'return','medium',lock)
    ts,step,_=waveform(cse,s,'split','medium',lock);idx=round(640*lag)
    if idx%2:
        arrays,div=thermal_inputs(a,re,r*s,c,k,alpha,128,24,6,'split')
        n=(len(t)-1)*2;v=np.zeros(n+1)
        f=ct.CDLL(str(compile_kernel())).response;ptr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
        f.argtypes=[ct.c_int]*6+[ct.c_double]+[ptr]*10;f.restype=None
        f(128,round(a*24),30,n,1,2,1/640,*arrays,np.ones(n),v)
        q=OUT/'native_step'/(key(cse)+f'_{s:+d}.npz')
        np.savez_compressed(q,t=np.arange(n+1)/640,y=v,lock=lock)
        js=np.arange(len(t))*2
        assert np.max(abs(step[:len(t)]-v[js]))<1e-12
        difference=v[js]-np.where(js>=idx,v[np.maximum(js-idx,0)],0.)
    else:
        js=np.arange(len(t))
        difference=step[js]-np.where(js>=idx//2,step[np.maximum(js-idx//2,0)],0.)
    return dict(case=key(cse),sign=s,half_sample=idx%2,native_error=float(np.max(abs(y-difference))))
if __name__=='__main__':
    h,_=check();(OUT/'native_step').mkdir(exist_ok=True)
    with ProcessPoolExecutor(2) as p:rows=list(p.map(verify,[(i,s,h) for i in SENTINELS for s in [-1,1]]))
    save('forced_native.csv',rows);print(rows)

