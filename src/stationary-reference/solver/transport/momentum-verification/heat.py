"""Same three-dimensional FV heat operator as the production run, with a factored CN time integrator."""
import ctypes as ct
from hashlib import sha256
from pathlib import Path
import os,subprocess,tempfile
import numpy as np
from scipy import sparse
from flow_compare import HERE,ROOT,OUT
from thermal import assemble
from delay_response import D,FROZEN,clock,TAPS,train,projection
SAMPLE=.00625
def parameters(u,grid,c,port):
    nx,nz,ny=grid;nk=ny+2
    A,m,_,w,_=assemble(u,2,nz,ny,wall_capacity=c)
    step=-(sparse.diags(1/m)@A).tocsr()
    assert np.max(abs(w-w[::-1]))<2e-9
    count=(nz//2)*nk; indices=np.arange(count);last=indices%nk
    def neighbour(offset,mask):
        target=indices[mask]+offset;arr=np.zeros(count);arr[mask]=np.asarray(step[indices[mask],target]).ravel()
        assert arr.min()>=0
        return arr
    lo=neighbour(-1,last>0);hi=neighbour(1,last+1<nk)
    bot=neighbour(-nk,indices>=nk);top=neighbour(nk,indices<count-nk)
    # Assert the entire full-width operator commutes with midspan reflection.
    perm=np.arange(2*nz*nk).reshape(2,nz,nk)[:,::-1,:].ravel()
    defect=step-step[perm][:,perm];assert np.max(abs(defect.data),initial=0)<1e-7
    vel=np.pad(w[:nz//2],((0,0),(2,0))).ravel()
    wall=np.where(last<2,.3*20/c*(nx/50)**2,0.)
    x=2*(np.arange(nx)+.5)/nx-1;x/=np.sqrt(np.mean(x*x))
    if port in ("up","down"):
        from axial_ports import heaters
        x=heaters(nx)[:,int(port=="down")]
    src=np.zeros((count,nx));src[last==0]=x/(.1*c)
    return [lo,hi,bot,top,vel*nx,wall,src.ravel(),vel/vel.sum()]
def model():
    src=HERE/'heat.cpp';dst=Path(tempfile.gettempdir())/('heat54_'+sha256(src.read_bytes()).hexdigest()[:14]+'.so')
    if not dst.exists():
        tmp=dst.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(src),'-o',str(tmp)],check=True);tmp.replace(dst)
    fn=ct.CDLL(str(dst)).response;arr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    fn.argtypes=[ct.c_int]*5+[ct.c_double]+[arr]*10;fn.restype=None
    return fn
def run(u,grid,sub,end=10.,direct=False,capacity=.3,port="tilt"):
    n=round(end/SAMPLE);dt=SAMPLE/sub
    t=(np.arange(n*sub)+.5)*dt
    command=np.ones_like(t)
    if direct:
        command[:]=0
        for time,a in zip(clock(.35),TAPS):
            command+=D*a*((t>=time).astype(float)-(t>=time+12.35).astype(float))
    result=np.zeros(n+1);nx,nz,ny=grid
    model()(nx,nz//2,ny+2,n,sub,dt,*parameters(u,grid,capacity,port),command,result)
    return result
if __name__=='__main__':
    import argparse,time
    from flow_compare import reference
    p=argparse.ArgumentParser();p.add_argument('solver');p.add_argument('h',type=int);p.add_argument('grid');p.add_argument('sub',type=int);p.add_argument('end',type=float);p.add_argument('--direct',action='store_true');a=p.parse_args()
    grid=tuple(map(int,a.grid.split('x')));r=-4
    u=reference(a.h,r) if a.solver=='LBM' else np.load(OUT/f'mac_h{a.h}_r{r}.npz')['u']
    out=OUT/f'{a.solver}_{a.h}_{a.grid}_{a.sub}_{a.end:g}_{int(a.direct)}.npz'
    if not out.exists():
        start=time.perf_counter();g=run(u,grid,a.sub,a.end,a.direct)
        np.savez_compressed(out,g=g,time=np.arange(len(g))*SAMPLE)
        print(out.name,g.max(),time.perf_counter()-start,flush=True)
