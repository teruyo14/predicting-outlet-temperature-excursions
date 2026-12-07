"""Post-lock sensitivity of direct peak times to momentum resolution and recording horizon."""
import csv,ctypes as ct,sys,time
from pathlib import Path
import numpy as np
import direct,flow
ROOT=flow.ROOT
def compute(root,a,r,hm,nx,h,ns,sub,end):
    f0=direct.filename
    direct.filename=lambda a,r,h: root/'results/flows'/f'A{a:g}_R{r:+d}_h{h}.npz'
    try: arrays,_=direct.thermal_inputs(a,r,r,nx,h,ns,hm)
    finally:direct.filename=f0
    fn=ct.CDLL(str(direct.compile_kernel())).response
    ar=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');fn.argtypes=[ct.c_int]*6+[ct.c_double]+[ar]*10;fn.restype=None
    n=round(end*640); y=np.zeros(n+1);fn(nx,round(a*h),h+ns,n,sub,2,1/(640*sub),*arrays,np.ones(n*sub),y);i=y.argmax()
    peak=(i+.5*(y[i-1]-y[i+1])/(y[i-1]-2*y[i]+y[i+1]))/640
    return float(peak),float(abs(y[-1])/y[i]),float(np.max(abs(y[1600:]))/y[i])
if __name__=='__main__':
    out=ROOT/'results/extra_checks.csv'
    with out.open('w') as f:
        w=csv.writer(f);w.writerow(['A','R','test','peak','terminal_fraction','max_after_2p5_fraction'])
        for a in [1,8]:
            root=ROOT if a==1 else ROOT/'replication'
            for r in [-4,4]:
                for tag,settings in [('momentum32',(32,128,32,8,2,2.5)),('long_coarse',(48,96,16,4,1,5))]:
                    val=compute(root,a,r,*settings)
                    w.writerow([a,r,tag,*val]);f.flush();print(a,r,tag,val,flush=True)
