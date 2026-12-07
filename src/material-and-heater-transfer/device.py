"""Double-precision GPU integration. Requires CuPy and CUDA for production."""
from pathlib import Path
import numpy as np
from experiment import DT
HERE=Path(__file__).resolve().parent

def factors(shape,args,half):
    nx,nz,ny=shape
    ly,uy,lz,uz,speed,wall=[a.reshape(nz,ny) for a in args[:6]]
    def lines(lo,hi,axis):
        lo=np.moveaxis(lo,axis,0);hi=np.moveaxis(hi,axis,0)
        inv=np.empty_like(lo);fac=np.empty_like(lo)
        inv[0]=1/(1+half*(lo[0]+hi[0]));fac[0]=half*hi[0]*inv[0]
        for j in range(1,len(lo)):
            inv[j]=1/(1+half*(lo[j]+hi[j])-half*lo[j]*fac[j-1])
            fac[j]=half*hi[j]*inv[j]
        return [np.ascontiguousarray(np.moveaxis(a,0,axis)).ravel() for a in (inv,fac)]
    iy,fy=lines(ly,uy,1);iz,fz=lines(lz,uz,0)
    ix=np.empty((nz,ny,nx));fx=np.empty_like(ix)
    for j in range(nx):
        lo=speed+(wall if j else 0);hi=wall if j+1<nx else 0
        ix[:,:,j]=1/(1+half*(lo+hi)-(half*lo*fx[:,:,j-1] if j else 0))
        fx[:,:,j]=half*hi*ix[:,:,j]
    return iy,fy,iz,fz,ix.ravel(),fx.ravel()

def gpu_step(shape,args,commands,sub):
    import cupy as cp
    nx,nz,ny=shape;cells=ny*nz;n=nx*cells;dt=DT/sub;half=dt/2
    module=cp.RawModule(code=(HERE/'adi.cu').read_text(),options=('--fmad=false',))
    rhs,line,stream=[module.get_function(name) for name in ('rhs','line','stream')]
    ly,uy,lz,uz,speed,wall,src,w=map(cp.asarray,args)
    iy,fy,iz,fz,ix,fx=map(cp.asarray,factors(shape,args,half))
    state=cp.zeros(n,dtype=cp.float64);v=cp.empty_like(state);out=cp.zeros(len(commands)//sub+1)
    view=state.reshape(cells,nx);threads=128
    def dim(n):return ((n+threads-1)//threads,)
    def ints(*v):return tuple(np.int32(x) for x in v)
    for k,command in enumerate(commands):
        rhs(dim(n),(threads,),ints(nx,nz,ny)+(dt,float(command),state,ly,uy,lz,uz,speed,wall,src,v))
        line(dim(nx*nz),(threads,),ints(nx,nz,ny,1,1)+(half,ly,iy,fy,v))
        line(dim(nx*ny),(threads,),ints(nx,ny,nz,ny,0)+(half,lz,iz,fz,v))
        stream(dim(cells),(threads,),ints(nx,cells)+(half,speed,wall,ix,fx,v,state))
        if (k+1)%sub==0:
            out[(k+1)//sub]=cp.sum(w*(1.5*view[:,-1]-.5*view[:,-2]))
    result=out.get()
    if not np.isfinite(result).all():raise FloatingPointError('nonfinite GPU history')
    return result
