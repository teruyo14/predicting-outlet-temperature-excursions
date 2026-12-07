"""Prospectively specified mechanism audits: axial solid conduction and truncation."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import reference
from reference import check,direct,SENTINELS
from design import *
from forecast import trace
from concurrent.futures import ProcessPoolExecutor
def audit(item):
    i,sign,lock=item;case=cases()[i];a,re,r,c,k,alpha,_=case;out=OUT/'audit'
    with np.load(pathflow(a,re,sign*r,32)) as f:
        t,y=trace(f['u'][0],f['v'],f['w'],c,k,alpha,32,64)
    np.savez_compressed(out/(key(case)+f'_{sign:+d}_rank64.npz'),t=t,y=y)
    ordinary=reference.thermal_inputs
    def no_axial(*args):
        arr,div=ordinary(*args);arr[5].fill(0);return arr,div
    try:
        reference.thermal_inputs=no_axial
        # The low-level kernel detects the absence of axial wall conduction;
        # at zero solid speed its axial update is the identity on that row.
        direct((case,sign,'split','medium',None),lock,directory=out)
    finally:reference.thermal_inputs=ordinary
    print(key(case),sign,flush=True)
if __name__=='__main__':
    lock,_=check();(OUT/'audit').mkdir(exist_ok=True)
    with ProcessPoolExecutor(2) as p:list(p.map(audit,[(i,s,lock) for i in SENTINELS for s in [-1,1]]))

