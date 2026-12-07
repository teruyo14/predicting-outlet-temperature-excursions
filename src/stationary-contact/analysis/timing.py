"""Post hoc fixed-space resolution of the largest primary-grid timing discrepancy in each panel."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv,sys,ctypes,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
from study import OUT, GRIDS, NAMES, verify, compile_kernel, thermal_inputs, extrema
from design import CAP, CONDUCTIVITY, DEPTH, PR, LENGTH, key
def integrate(row):
    stage,v,metric,n,rate=row
    a=float(v['A']); r=int(v['R']);re=int(v['Re']);rc=float(v['rc']); cap=float(v.get("capacity",CAP))
    nx,h,ns,_=GRIDS["medium"];chi=LENGTH/(re*PR)
    vec,_=thermal_inputs(a,re,r,cap,CONDUCTIVITY,chi,nx,h,ns,n,48,LENGTH,DEPTH,rc)
    ptr=np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
    fn=ctypes.CDLL(str(compile_kernel())).response;fn.argtypes=[ctypes.c_int]*6+[ctypes.c_double]+[ptr]*10;fn.restype=None
    N=6*rate; t=np.arange(N+1)/rate; y=np.zeros(N+1)
    fn(nx,round(a*h),h+ns,N,1,2,1/rate,*vec,np.ones(N),y)
    assert np.isfinite(y).all()
    case=key((a,re,r,rc))
    np.savez_compressed(OUT/"temporal"/f"{stage}_{case}_{metric}_{rate}.npz",t=t,y=y)
    return dict(stage=stage,case=case,capacity=cap,metric=metric,rate=rate,original=float(v[metric+"_medium"]),age=extrema(t,y)[metric],pred=float(v[metric+("_r48" if stage==1 else "_coupled")]))
def run():
    verify();task=[]
    for stage,src,pred in [(1,OUT/"scores.csv","r48"),(2,OUT/"challenge/scores.csv","coupled")]:
        with src.open() as f:rows=[v for v in csv.DictReader(f) if float(v["rc"])>0]
        for metric,n in [("tp","full"),("lag","split")]:
            v=max(rows,key=lambda v:abs(float(v[metric+"_"+pred])-float(v[metric+"_medium"])))
            task.extend((stage,v,metric,n,rate) for rate in [240,480])
    (OUT/"temporal").mkdir(exist_ok=True);compile_kernel()
    with ProcessPoolExecutor(4) as pool:table=list(pool.map(integrate,task))
    with (OUT/"temporal/diagnostics.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=table[0]);wr.writeheader();wr.writerows(table)
    for a,b in zip(table[::2],table[1::2]):print(a["stage"],a["metric"],"output interpolation",a["age"]-a["original"],"halved internal step",b["age"]-a["age"],"error at 480",b["pred"]-b["age"])
if __name__=="__main__":run()
