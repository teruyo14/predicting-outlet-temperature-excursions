"""Run the cross-solver comparison on CPU, retaining each numerical trajectory."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,time,os
import numpy as np
from heat import run,SAMPLE
from flow_compare import OUT,reference
GRIDS=['144x96x48','160x112x56','176x128x64','192x144x72']
def task(job):
    method,h,grid,sub,end,direct,r,port=job
    base=f'{method}_{h}_{grid}_{sub}_{end:g}_{int(direct)}'
    key=base if port=='tilt' else f'{base}_R{r}_{port}'
    target=OUT/(key+'.npz')
    if target.exists():return
    u=reference(h,r) if method=='LBM' else np.load(OUT/f'mac_h{h}_r{r}.npz')['u']
    start=time.perf_counter()
    wave=run(u,tuple(map(int,grid.split('x'))),sub,end,direct,.3 if port=='tilt' else .6,port)
    assert np.isfinite(wave).all()
    tmp=target.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,time=np.arange(len(wave))*SAMPLE,g=wave);tmp.replace(target)
    print(key,round(time.perf_counter()-start,2),flush=True)
def jobs():
    # Cross the two momentum solvers with the four thermal grids. Evaluate the
    # most sensitive case both as a direct command history and by superposition.
    for grid in GRIDS:
        for method in ('MAC','LBM'):
            yield method,64,grid,4,10.,False,-4,'tilt'
    for grid in GRIDS[-2:]:
        yield 'MAC',64,grid,4,17.5,True,-4,'tilt'
    for h in (32,48,96):
        for grid in (GRIDS[1],GRIDS[-1]):
            yield 'MAC',h,grid,4,10.,False,-4,'tilt'
    for method in ('MAC','LBM'):
        for sub in (2,8):
            for grid in (GRIDS[1],GRIDS[-1]):
                yield method,64,grid,sub,.75,False,-4,'tilt'
    # Both measured heater responses and the existing frozen two-gain policies.
    for r in (-4,4):
        for port in ('up','down'):
            for method in ('MAC','LBM'):
                yield method,64,GRIDS[1],4,10.,False,r,port
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=2);p.add_argument('--group',choices=['all','main','ports'],default='all');opt=p.parse_args()
    planned=[j for j in jobs() if opt.group=='all' or (j[-1]=='tilt')==(opt.group=='main')]
    with ProcessPoolExecutor(max_workers=opt.workers) as pool:list(pool.map(task,planned))
