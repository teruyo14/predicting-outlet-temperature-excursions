"""Vary resolution along a specified path at the historical threshold case."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import csv,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
import reference,design
from mac import solve
from study import integrate
from forecast import extrema
OUT=ROOT/'results/mesh_audit'
OLD=ROOT/'inputs/grid_case'
def path_flow(a,re,r,h):
    return (OLD if h in (32,40) else OUT)/f'A2_Re14_R+5_h{h}.npz'
def momentum(h):
    p=path_flow(2,14,5,h)
    if not p.exists():
        u,v,w,meta=solve(h,5,2,14);np.savez_compressed(p,u=u,v=v,w=w)
def evaluate(job):
    name,nx,h,ns,sub,hm=job;dest=OUT/(name+'.npz')
    if not dest.exists():
        reference.pathflow=path_flow
        vs,div=reference.thermal_inputs(2,14,5,1.1,30,2.4/14,nx,h,ns,'split',hm,50,.2)
        t,y=integrate(vs,2,nx,h,ns,sub,6)
        np.savez_compressed(dest,t=t,y=y,div=div,grid=job[1:])
    return dest.name
def peak(path):
    with np.load(path) as z:return extrema(z['t'],z['y'])['ceiling']
def oldfile(grid):return next(OLD.glob('*split_'+grid+'.npz'))
JOBS=[('legacy_replay',96,16,4,1,40),('x_only',192,32,8,3,40),('x_wall',192,32,10,3,40),('x_wall_time',192,32,10,4,40),('finer_m64',192,40,10,4,64),('finer_m80',192,40,10,4,80),('fine_m80',160,32,8,3,80)]
if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True);reference.compile_kernel()
    for h in (64,80):momentum(h)
    with ProcessPoolExecutor(2) as pool:
        for i,f in enumerate(as_completed([pool.submit(evaluate,j) for j in JOBS]),1):print(i,len(JOBS),f.result(),flush=True)
    with np.load(oldfile('coarse')) as l,np.load(OUT/'legacy_replay.npz') as n:
        replay=np.max(abs(l['y'][:len(n['y'])]-n['y']));assert replay<1e-11,replay
    rows=[dict(id=g,P=peak(oldfile(g))) for g in ['coarse','medium','fine','finer']]
    rows.extend(dict(id=j[0],P=peak(OUT/(j[0]+'.npz'))) for j in JOBS)
    with (OUT/'results.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=['id','P']);wr.writeheader();wr.writerows(rows)
    print('Historical replay, maximum pointwise error',replay,'Rows',rows,flush=True)

