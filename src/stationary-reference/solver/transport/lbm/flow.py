"""TRT with Guo force. Only NumPy is needed for the host driver."""
from pathlib import Path
import ctypes as ct
import math, time, hashlib, json, subprocess, os
import numpy as np
ROOT=Path(__file__).resolve().parent
class Domain(ct.Structure):
    _fields_=[(k,ct.c_int) for k in ('x','y','z','q')]+[(k,ct.c_double) for k in ('even','odd','g','rot')]
class Lattice(ct.Structure):
    _fields_=[(k,ct.c_int*27) for k in ('x','y','z','opp')]+[('w',ct.c_double*27)]
def velocities(q):
    c=np.array([(x,y,z) for x in (-1,0,1) for y in (-1,0,1) for z in (-1,0,1) if q==27 or abs(x)+abs(y)+abs(z)<3])
    if len(c)!=q: raise ValueError(q)
    order=(c*c).sum(1)
    w=np.prod(np.where(c==0,2/3,1/6),axis=1) if q==27 else np.choose(order,[1/3,1/18,1/36])
    opp=[np.where((c==-v).all(1))[0][0] for v in c]
    lattice=Lattice(*( (ct.c_int*27)(*a) for a in (*c.T,opp)),(ct.c_double*27)(*w))
    return c,w,lattice
def duct(h):
    # Exact series at cell centers, normalized by continuum bulk.
    a=3.; y=(np.arange(h)+.5)/h; z=((np.arange(3*h)+.5)/h-a/2)[:,None]
    odd=np.arange(1,120,2); conduct=(1-192/(np.pi**5*a)*sum(np.tanh(odd*np.pi*a/2)/odd**5))/12
    u=np.broadcast_to(.5*y*(1-y),(3*h,h)).copy()
    for k in odd:
        r=np.exp(k*np.pi*(abs(z)-a/2))*(1+np.exp(-2*k*np.pi*abs(z)))/(1+np.exp(-k*np.pi*a))
        u-=4/(np.pi*k)**3*r*np.sin(k*np.pi*y)
    return u/conduct,conduct
def cpu_engine():
    tag=hashlib.sha256((ROOT/'flow_core.h').read_bytes()+(ROOT/'flow.cpp').read_bytes()).hexdigest()[:12]
    lib=Path(os.environ.get('TMPDIR','/tmp'))/('duct44_'+tag+'.so')
    if not lib.exists():
        tmp=lib.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['c++','-O3','-std=c++14','-shared','-fPIC',str(ROOT/'flow.cpp'),'-o',str(tmp)],check=True);tmp.replace(lib)
    fn=ct.CDLL(str(lib)).evolve
    fn.argtypes=[ct.c_int,Domain,ct.POINTER(Lattice),ct.c_void_p,ct.c_void_p];fn.restype=None
    def run(n,d,l,a,b): fn(n,d,ct.byref(l),a.ctypes.data,b.ctypes.data)
    return np,run
def gpu_engine():
    import cupy as cp
    src=(ROOT/'flow_core.h').read_text()+(ROOT/'flow_kernel.cu').read_text()
    kernel=cp.RawKernel(src,'advance',options=('--std=c++14',))
    cache={}
    assert ct.sizeof(Domain)==48 and ct.sizeof(Lattice)==648
    def run(n,d,l,a,b):
        dims=(d.x*d.y*d.z+127)//128
        key=(bytes(d),bytes(l))
        if key not in cache:
            cache.clear()
            cache[key]=tuple(cp.asarray(np.frombuffer(x,dtype='u1')) for x in key)
        args=cache[key]
        for t in range(n): kernel((dims,),(128,),(*args,a,b) if t%2==0 else (*args,b,a))
        cp.cuda.Stream.null.synchronize()
    return cp,run
def solve(q,h,nx,rot,eng,uref=.035,re=8.,tol=3.e-7,perturb=0.,checkpoint=None,pump_scale=1.):
    xp,run=eng; c,w,l=velocities(q); exact,cond=duct(h); nu=uref*h/re
    g=pump_scale*nu*uref/(cond*h*h); k=rot*uref/h
    d=Domain(nx,h,3*h,q,1/(.5+3*nu),1/(.5+(3/16)/(3*nu)),g,k)
    shape=(nx,3*h,h);n=math.prod(shape)
    ux=uref*np.broadcast_to(exact,shape).copy()
    if perturb: ux*=1+perturb*np.cos(2*np.pi*np.arange(nx)/nx)[:,None,None]
    # Start from local equilibrium. Surface-adjacent cells sit a half spacing from the wall.
    f=xp.asarray(np.stack([w0*(1+3*ci[0]*ux+4.5*(ci[0]*ux)**2-1.5*ux**2) for ci,w0 in zip(c,w)]).reshape(q,n))
    b=xp.empty_like(f); block=2*max(10,int(.13*h*h/nu/2)); start=0; last=None
    if checkpoint and Path(checkpoint).exists():
        with np.load(checkpoint) as snap:
            f=xp.asarray(snap['f']);start=int(snap['t']);last=snap['last']
    def macro(pop):
        # Stored populations are post-collision; their momentum exceeds physical momentum by F/2.
        rho=pop.sum(axis=0);m=xp.asarray(c.T,dtype='d')@pop/rho
        hh=.5*k; vx=(m[0]-.5*g-hh*m[1])/(1+hh*hh);vy=m[1]+hh*vx
        vals=xp.stack((rho,vx,vy,m[2])).reshape((4,*shape))
        return vals if xp is np else xp.asnumpy(vals)
    initial=start; tick=time.monotonic()
    for t in range(start+block,1000*block+1,block):
        run(block,d,l,f,b); vals=macro(f)
        err=np.inf if last is None else np.max(abs(vals[1:]-last))/uref
        if err<tol:
            run(1,d,l,f,b)
            adjacent=np.max(abs(macro(b)[1:]-vals[1:]))/uref
            if adjacent<tol:break
        last=vals[1:].copy()
        if checkpoint and (t//block)%4==0:
            p=Path(checkpoint);p.parent.mkdir(parents=True,exist_ok=True)
            tmp=p.with_suffix('.pending.npz');np.savez(tmp,f=f if xp is np else xp.asnumpy(f),t=t,last=last);tmp.replace(p)
    else: raise RuntimeError('Steady tolerance not reached')
    rho=vals[0]; u=vals[1:].mean(axis=1)/uref
    info=dict(q=q,h=h,nx=nx,rotation=rot,re_reference=re,uref=uref,force=g,pump_scale=pump_scale,nu=nu,steps=t,updates=n*t,
        residual=err,adjacent_residual=adjacent,block=block,bulk=u[0].mean(),secondary_max=np.hypot(u[1],u[2]).max(),
        mach=np.sqrt(3)*uref*np.sqrt((u*u).sum(0)).max(),mass_error=abs(rho.mean()-1),
        density_range=np.ptp(rho),axial_variation=np.ptp(vals[1:],axis=1).max()/uref,
        profile_error=np.linalg.norm(u[0]-exact)/np.linalg.norm(exact),seconds=time.monotonic()-tick)
    if not np.isfinite(u).all() or abs(rho.mean()-1)>1e-7: raise RuntimeError(info)
    return u,info
