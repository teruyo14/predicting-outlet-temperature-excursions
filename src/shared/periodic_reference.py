from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import ctypes as ct,os,sys,subprocess
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from predict import *
# h, Nx, Ns, underlying MAC h & time steps/cycle, frozen-coefficient blocks/time, heat steps/time.
GRIDS={'coarse':(12,60,3,24,96,64,128),'medium':(20,100,5,24,96,128,256),
      'gpu32':(32,160,8,32,128,128,384),'gpu48':(48,240,12,48,192,256,512)}
def overlap(n,m):
    x=np.arange(n+1)/n;y=np.arange(m+1)/m
    return n*np.maximum(0,np.minimum(x[1:,None],y[None,1:])-np.maximum(x[:-1,None],y[None,:-1]))
def at(field,time,p):
    q=(time/p*len(field))%len(field);i=int(q);w=q-i
    return (1-w)*field[i]+w*field[(i+1)%len(field)]
def coefficients(flow,grid):
    a,p,r=flow;h,nx,ns,hm,nt,bfreq,hfreq=GRIDS[grid];nz=a*h;ny=h+ns;dt=1/hfreq;s=.5*dt
    f=orbit(flow,hm,nt)
    with np.load(f) as z:u=z['u'];v=z['v'];w=z['w']
    # Resample u by area overlap, transverse fluxes by interpolating the MAC corner streamfunction.
    uz=(overlap(nz,a*hm)@u)@overlap(h,hm).T
    psi=np.zeros((nt,a*hm+1,hm+1));psi[:,1:-1,1:]=np.cumsum(w,axis=2)/hm
    assert max(abs(psi[:,:,-1]).ravel())<2e-8;psi[:,:,-1]=0
    assert np.max(abs(-hm*np.diff(psi,axis=1)[:,:,1:-1]-v))<2e-8
    zz,yy=np.meshgrid(np.linspace(0,a,nz+1),np.linspace(0,1,h+1),indexing='ij')
    if h!=hm:
        psi=RegularGridInterpolator((np.linspace(0,a,a*hm+1),np.linspace(0,1,hm+1)),psi.transpose(1,2,0))((zz,yy)).transpose(2,0,1)
    vy=-h*np.diff(psi,axis=1);wz=h*np.diff(psi,axis=2)
    assert np.max(abs(np.diff(vy,axis=2)+np.diff(wz,axis=1)))*h<1e-9
    dy,m,k,face=geometry(h,ns);chi=LAM/(RE*PR);wall=chi*K/CAP*(nx/LAM)**2
    inv=np.zeros(nx);fac=inv.copy()
    for x in range(nx):
        left=wall if x else 0;right=wall if x+1<nx else 0
        inv[x]=1/(1+s*(left+right)-(s*left*fac[x-1] if x else 0));fac[x]=s*right*inv[x]
    g=np.zeros((p*bfreq,10,nz,ny));base=chi*k*dy/m*h*h
    for b,mat in enumerate(g):
        mid=(b+.5)/bfreq;end=(b+1)/bfreq
        ly,uy,lz,rz,speed,iy,fy,iz,fz,weight=mat
        ly[:]=np.r_[0,face]/m;uy[:]=np.r_[face,0]/m;lz[:]=base;rz[:]=base;lz[0]=0;rz[-1]=0
        V=at(vy,mid,p);W=at(wz,mid,p)
        ly[:,ns:]+=LAM*h/2*V[:,:-1];uy[:,ns:]-=LAM*h/2*V[:,1:];lz[:,ns:]+=LAM*h/2*W[:-1];rz[:,ns:]-=LAM*h/2*W[1:]
        speed[:,ns:]=nx*at(uz,mid,p);mix=at(uz,end,p);weight[:,ns:]=mix/mix.sum()
        for j in range(ny):
            iy[:,j]=1/(1+s*(ly[:,j]+uy[:,j])-(s*ly[:,j]*fy[:,j-1] if j else 0));fy[:,j]=s*uy[:,j]*iy[:,j]
        for j in range(nz):
            iz[j]=1/(1+s*(lz[j]+rz[j])-(s*lz[j]*fz[j-1] if j else 0));fz[j]=s*rz[j]*iz[j]
    return g,inv,fac,profile(nx)/m[0],wall
def native():
    src=ROOT/'code/direct.cpp';lib=OUT/('direct-'+sha(src)[:12]+'.so')
    if not lib.exists():
        tmp=lib.with_suffix(f'.{os.getpid()}.so');subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-shared','-fPIC',str(src),'-o',str(tmp)],check=True);tmp.replace(lib)
    ptr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    fn=ct.CDLL(str(lib)).trace;fn.argtypes=[ct.c_int]*10+[ct.c_double]*2+[ptr]*5;fn.restype=None
    return fn
def cpu_trace(flow,grid,cf,phase,lag):
    a,p,r=flow;h,nx,ns,hm,nt,bfreq,hfreq=GRIDS[grid];g,inv,fac,q,wall=cf;out=np.zeros(END*SAMPLE+1)
    native()(nx,a*h,h+ns,ns,p*bfreq,hfreq//bfreq,bfreq//SAMPLE,phase*(p*bfreq//PHASES),END*SAMPLE,round(bfreq*lag),1/hfreq,wall,g,inv,fac,q,out)
    assert np.isfinite(out).all() and abs(out).max()<5;return out
def run_cpu(job):
    row,grid,d=job;flow=tuple(row['flow']);cf=coefficients(flow,grid)
    dest=OUT/'reference'/grid/(key(flow)+'.npz')
    steps=np.stack([cpu_trace(flow,grid,cf,i,END+1) for i in range(PHASES)])
    phases=np.arange(0,PHASES,4) if grid=='medium' else np.array([],dtype=int)
    vals=[cpu_trace(flow,grid,cf,i,LAGS[row['choice']['phase'][i]]) for i in phases]
    atomic(dest,steps=steps,starts=phases,returns=np.array(vals).reshape(-1,END*SAMPLE+1),lock=d)
    print(grid,key(flow),flush=True)
if __name__=='__main__':
    doc,d=lock();native()
    with ProcessPoolExecutor(5) as pool:list(pool.map(run_cpu,[(row,g,d) for row in doc['rows'] for g in ['coarse','medium']]))
