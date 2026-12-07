"""Matched CPU cost on two explicitly identified cases, with precomputed velocities."""
from score import *
from forecast import trace
import reference,time,tempfile,platform
def main():
    h,doc=check();reference.compile_kernel();rows=[]
    for i in [0,15]:
        case=cases()[i];a,re,r,c,k,alpha,_=case
        p0=time.process_time();w0=time.perf_counter()
        with np.load(pathflow(a,re,r,32)) as z:tm,ym=trace(z['u'][0],z['v'],z['w'],c,k,alpha,32,32)
        model=time.process_time()-p0;wm=time.perf_counter()-w0
        p0=time.process_time();w0=time.perf_counter()
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for name in ['full','split']:
                dest=reference.direct((case,1,name,'medium',None),h,folder)
                with np.load(folder/dest) as left,np.load(OUT/'direct'/dest) as right:assert np.max(abs(left['y']-right['y']))<1e-10
        dc=time.process_time()-p0;wd=time.perf_counter()-w0
        rows.append(dict(case=key(case),sign=1,model_cpu_seconds=model,two_direct_cpu_seconds=dc,ratio=dc/model,model_wall_seconds=wm,two_direct_wall_seconds=wd,model_state_per_profile=32*161,direct_state_per_profile=128*round(a*24)*30))
        save('cost.csv',rows);print(rows[-1],flush=True)
if __name__=='__main__':main()

