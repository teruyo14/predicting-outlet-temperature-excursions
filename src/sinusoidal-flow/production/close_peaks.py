"""Target both pulse lobes in the timing outlier and both lags in the 16-phase ranking miss."""
from reference import *
def solve(task):
    flow,i,lags,grid=task;cf=coefficients(flow,grid)
    y=np.stack([cpu_trace(flow,grid,cf,i,l) for l in lags])
    atomic(OUT/'ties'/(grid+'_'+key(flow)+f'_phase{i}.npz'),waves=y,phase=i,lags=lags,flow=flow,grid=grid)
    print(grid,key(flow),i,'peak ages',abs(y).argmax(1)/SAMPLE,'values',abs(y).max(1),flush=True)
if __name__=='__main__':
    for grid in ('gpu32','gpu48'):
        with ProcessPoolExecutor(2) as p:list(p.map(solve,[((3,1,4),0,[.25],grid),((2,2,4),5,[.625,.75],grid)]))
