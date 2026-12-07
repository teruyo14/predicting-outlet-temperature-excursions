from design import *
from scipy.interpolate import RegularGridInterpolator
import ctypes as ct, os, subprocess, time, sys
from concurrent.futures import ProcessPoolExecutor,as_completed
def overlap(n,m):
    x=np.arange(n+1)/n;y=np.arange(m+1)/m
    return n*np.maximum(0,np.minimum(x[1:,None],y[None,1:])-np.maximum(x[:-1,None],y[None,:-1]))
def thermal_inputs(a,re,r,c,k_wall,alpha,nx,h,ns,profile,hm=40,length=50.,wall_depth=.2,rc=0.):
    nz,ny=int(round(a*h)),h
    with np.load(pathflow(a,re,r,hm)) as f: us=f['u'][0]
    ux=overlap(nz,us.shape[0])@us@overlap(ny,us.shape[1]).T
    assert ux.min()>0 and abs(ux.mean()-us.mean())<2e-12
    if r:
        with np.load(pathflow(a,re,r,hm)) as f: vf,wf=f['v'],f['w']
        # Recover the cross-sectional streamfunction on MAC corners from normal fluxes.
        psi=np.zeros((wf.shape[0]+2,hm+1));psi[1:-1,1:]=np.cumsum(wf,axis=1)/hm
        assert np.max(abs(psi[:,-1]))<2e-9
        psi[:,-1]=0
        assert np.max(abs(-hm*np.diff(psi,axis=0)[:,1:-1]-vf))<2e-9
        interp=RegularGridInterpolator((np.linspace(0,a,len(psi)),np.linspace(0,1,hm+1)),psi)
        z,y=np.meshgrid(np.linspace(0,a,nz+1),np.linspace(0,1,h+1),indexing='ij')
        psi=interp((z,y))
        v=-h*np.diff(psi,axis=0); w=h*np.diff(psi,axis=1)
    else:v=np.zeros((nz,h+1));w=np.zeros((nz+1,h))
    div=h*np.max(np.abs(np.diff(v,axis=1)+np.diff(w,axis=0)));assert div<1e-8
    thickness=np.r_[np.full(ns,wall_depth/ns),np.full(ny,1/h)]
    k=np.r_[np.full(ns,k_wall),np.ones(ny)];cap=np.r_[np.full(ns,c),np.ones(ny)]
    vol=thickness*cap; face=alpha/(thickness[:-1]/(2*k[:-1])+thickness[1:]/(2*k[1:]))
    # Two half cells and the massless interphase act in series.
    face[ns-1] = 1 / (1/face[ns-1] + rc/alpha)
    lo=np.tile(np.r_[0,face]/vol,(nz,1));hi=np.tile(np.r_[face,0]/vol,(nz,1))
    back=np.tile(alpha*k/cap*h*h,(nz,1));front=back.copy();back[0]=0;front[-1]=0
    lo[:,ns:]+=(length/2)*h*v[:,:-1];hi[:,ns:]-=(length/2)*h*v[:,1:]
    back[:,ns:]+=(length/2)*h*w[:-1];front[:,ns:]-=(length/2)*h*w[1:]
    speed=np.pad(ux,((0,0),(ns,0))); wall=np.tile(np.r_[np.full(ns,alpha*k_wall/c*(nx/length)**2),np.zeros(ny)],(nz,1))
    x=(np.arange(nx)+.5)/nx
    x=2*x-1 if profile=="full" else 1-4*abs(x-.5)
    x/=np.sqrt(np.mean(x*x))
    source=np.zeros((nz,ns+ny,nx));source[:,0]=x/vol[0]
    return [np.ascontiguousarray(v.ravel(),dtype='d') for v in [lo,hi,back,front,nx*speed,wall,source,speed/speed.sum()]],div
def compile_kernel():
    src=ROOT/'code/thermal.cpp'; lib=ROOT/'results'/('thermal-'+sha(src)[:12]+'.so')
    if not lib.exists():
        tmp=lib.with_suffix(f'.{os.getpid()}.so')
        subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(src),'-o',str(tmp)],check=True);tmp.replace(lib)
    return lib
