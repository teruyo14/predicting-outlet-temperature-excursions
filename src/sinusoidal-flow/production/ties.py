"""Post-score mesh check of the two competing commands at each of three disputed starts."""
from reference import *
import csv
FLOW=(2,1,-4)
PAIRS={0:(.625,.75),4:(1.25,1.5),8:(1.,1.25)}
def run(job):
    grid,i=job;cf=coefficients(FLOW,grid);lags=PAIRS[i]
    waves=np.stack([cpu_trace(FLOW,grid,cf,i,l) for l in lags])
    atomic(OUT/'ties'/(grid+f'_phase{i}.npz'),waves=waves,lags=lags,phase=i,grid=grid,flow=FLOW)
    print(grid,i,abs(waves).max(1).tolist(),flush=True)
if __name__=='__main__':
    for name in ('gpu32','gpu48'):
        _,_,_,hm,nt,_,_=GRIDS[name];orbit(FLOW,hm,nt)
        with ProcessPoolExecutor(3) as pool:list(pool.map(run,[(name,i) for i in PAIRS]))
