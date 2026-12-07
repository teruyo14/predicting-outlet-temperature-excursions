"""Direct full-span conjugate thermal integration. This module never fits a predictor."""
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import ctypes as ct, hashlib, json, subprocess, sys, time, os, itertools
from concurrent.futures import ProcessPoolExecutor, as_completed
from flow import ROOT,filename
LEVELS={'coarse':(96,16,4,1),'fine':(128,32,8,2),'finest':(160,40,10,2)}
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check_lock():
    p=ROOT/'results'/'prediction_lock.json'
    digest=hashfile(p)
    assert digest==(p.parent/'prediction_lock.sha256').read_text().split()[0]
    spec=json.loads(p.read_text())
    for name,v in spec['scripts'].items():assert hashfile(ROOT/'study'/name)==v,name
    return digest
def overlap(n,m):
    x=np.arange(n+1)/n;y=np.arange(m+1)/m
    return n*np.maximum(0,np.minimum(x[1:,None],y[None,1:])-np.maximum(x[:-1,None],y[None,:-1]))
def thermal_inputs(a,r,s,nx,h,ns,hm=48):
    nz,ny=int(round(a*h)),h
    with np.load(filename(a,r,hm)) as f: us=f['u'][0]
    ux=overlap(nz,us.shape[0])@us@overlap(ny,us.shape[1]).T
    assert ux.min()>0 and abs(ux.mean()-us.mean())<2e-12
    if s:
        with np.load(filename(a,s,hm)) as f: vf,wf=f['v'],f['w']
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
    thickness=np.r_[np.full(ns,.2/ns),np.full(ny,1/h)]
    k=np.r_[np.full(ns,20.),np.ones(ny)];cap=np.r_[np.full(ns,.3),np.ones(ny)]
    vol=thickness*cap; face=.3/(thickness[:-1]/(2*k[:-1])+thickness[1:]/(2*k[1:]))
    lo=np.tile(np.r_[0,face]/vol,(nz,1));hi=np.tile(np.r_[face,0]/vol,(nz,1))
    back=np.tile(.3*k/cap*h*h,(nz,1));front=back.copy();back[0]=0;front[-1]=0
    lo[:,ns:]+=25*h*v[:,:-1];hi[:,ns:]-=25*h*v[:,1:]
    back[:,ns:]+=25*h*w[:-1];front[:,ns:]-=25*h*w[1:]
    speed=np.pad(ux,((0,0),(ns,0))); wall=np.tile(np.r_[np.full(ns,.3*20/.3*(nx/50)**2),np.zeros(ny)],(nz,1))
    x=2*(np.arange(nx)+.5)/nx-1;x/=np.sqrt(np.mean(x*x))
    source=np.zeros((nz,ns+ny,nx));source[:,0]=x/vol[0]
    return [np.ascontiguousarray(v.ravel(),dtype='d') for v in [lo,hi,back,front,nx*speed,wall,source,speed/speed.sum()]],div
def compile_kernel():
    src=ROOT/'study/thermal.cpp'; lib=ROOT/'results'/('thermal-'+hashfile(src)[:12]+'.so')
    if not lib.exists():
        tmp=lib.with_suffix(f'.{os.getpid()}.so')
        subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(src),'-o',str(tmp)],check=True);tmp.replace(lib)
    return lib
def run(case):
    a,r,s,level=case; nx,h,ns,sub=LEVELS[level]; nz=round(a*h); start=time.monotonic()
    check=check_lock();dest=ROOT/f'results/heat/A{a:g}_R{r:+d}_S{s:+d}_{level}.npz'
    if dest.exists():
        with np.load(dest) as f: assert str(f['lock'])==check
        return str(dest.name)+' resumed'
    coeff,div=thermal_inputs(a,r,s,nx,h,ns)
    lib=ct.CDLL(str(compile_kernel()));fn=lib.response
    ptr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');fn.argtypes=[ct.c_int]*6+[ct.c_double]+[ptr]*10;fn.restype=None
    def integrate(end):
        n=round(end*640);y=np.zeros(n+1)
        fn(nx,nz,h+ns,n,sub,2,1/(640*sub),*coeff,np.ones(n*sub),y)
        assert np.isfinite(y).all()
        return y
    y=integrate(2.5); extended=abs(y[-1])>.1*y.max() or np.argmax(y)>.8*(len(y)-1)
    if extended:y=integrate(5.)
    i=int(np.argmax(y));assert 0<i<len(y)-1
    y0,y1,y2=y[i-1:i+2]; frac=.5*(y0-y2)/(y0-2*y1+y2)
    assert abs(frac)<=.501
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,time=np.arange(len(y))/640,g=y,peak=(i+frac)/640,sampled=i/640,
      end_ratio=abs(y[-1])/y.max(),extended=extended,div=div,lock=check,seconds=time.monotonic()-start)
    tmp.replace(dest);return f'{dest.name} {time.monotonic()-start:.1f}s'
if __name__=='__main__':
    check_lock()
    out=ROOT/'results/heat';out.mkdir(exist_ok=True);compile_kernel()
    widths=[3.,1.,1.5,2.,4.,6.]
    cases=[(a,r,r,l) for l in LEVELS for a in widths for r in [-4,4]]
    cases+=[(a,r,s,'fine') for a in [1.,6.] for r in [-4,4] for s in [-r,0]]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv)>1 else 3) as pool:
        for i,f in enumerate(as_completed([pool.submit(run,c) for c in cases]),1):print(f'{i}/{len(cases)}',f.result(),flush=True)
