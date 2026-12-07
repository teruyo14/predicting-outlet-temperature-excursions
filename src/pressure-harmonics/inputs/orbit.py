"""Periodic, fully developed incompressible momentum under sinusoidal pressure forcing."""
from pathlib import Path
import json, os, sys
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu
from mac import matrices,face,conductance
ROOT=Path(__file__).resolve().parents[1];OUT=Path(os.environ['R74_CACHE']); OUT.mkdir(parents=True, exist_ok=True)
LAM=20.;RE=float(os.environ['R74_RE']);EPS=float(os.environ['R74_EPS']);HARM=float(os.environ['R74_HARM']);PR=12.;K=20.;CAP=.8;DEPTH=.2;RC=.10
FLOWS=[(a,p,r) for a in (2,3) for p in (1,2) for r in (-4,4)]
LAGS=np.array([.25,.375,.5,.625,.75,.875,1.,1.25,1.5])
def key(flow):return 'A%d_P%d_R%+d'%tuple(flow)
def path(flow,h,nt):return OUT/'orbits'/(key(flow)+f'_h{h}_n{nt}.npz')
def atomic(path,**kw):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(f'.{os.getpid()}.tmp.npz');np.savez_compressed(tmp,**kw);tmp.replace(path)
def orbit(flow,h,nt):
    a,p,r=flow;dest=path(flow,h,nt)
    if dest.exists():return dest
    dt=LAM*p/nt;nz=a*h;ny=h
    lu,uy,uz=matrices(nz,ny,True,True,h);lv,vy,vz=matrices(nz,ny-1,True,False,h);lw,wy,wz=matrices(nz-1,ny,False,True,h)
    V=sp.kron(sp.eye(nz),face(ny,'avg'),format='csr');W=sp.kron(face(nz,'avg'),sp.eye(ny),format='csr')
    dy=sp.kron(sp.eye(nz),face(ny,'div'),format='csr')*h;dz=sp.kron(face(nz,'div'),sp.eye(ny),format='csr')*h
    nv,nw=lv.shape[0],lw.shape[0];n=lu.shape[0]
    L=sp.bmat([[lu/RE,-r*V,None],[r*V.T,lv/RE,None],[None,None,lw/RE]],format='csc')
    div=sp.hstack([sp.csr_matrix((n,n)),dy,dz],format='csr');B=div[1:]
    left=sp.eye(L.shape[0],format='csc')+dt/2*L;right=sp.eye(L.shape[0],format='csr')-dt/2*L
    fac=splu(sp.bmat([[left,-B.T],[B,None]],format='csc'))
    def nonlinear(x):
        u,v,w=np.split(x,[n,n+nv]);vc=V@v;wc=W@w
        return np.r_[vc*(uy@u)+wc*(uz@u),v*(vy@v)+(V.T@wc)*(vz@v),(W.T@vc)*(wy@w)+w*(wz@w)]
    x=np.zeros(L.shape[0]);prev=x.copy();pressure=1/(RE*conductance(a));tail=np.zeros(n-1)
    theta=2*np.pi*(np.arange(nt)+.5)/nt
    cosine=np.cos(theta)+HARM*np.cos(2*theta+np.pi/3)
    for cycle in range(30):
        old=x.copy();previous_adv=prev.copy();fields=[];md=0.
        for j in range(nt):
            fields.append(x.copy());adv=nonlinear(x);rhs=right@x-dt*(1.5*adv-.5*prev);rhs[:n]+=dt*pressure*(1+EPS*cosine[j])
            x=fac.solve(np.r_[rhs,tail])[:L.shape[0]];prev=adv
            md=max(md,np.max(abs(div@x)))
        mismatch=max(np.max(abs(x-old)),np.max(abs(prev-previous_adv)))
        if mismatch<2e-9:break
    else:raise RuntimeError(('orbit convergence',flow,h,nt,mismatch))
    f=np.stack(fields);u,v,w=np.split(f,[n,n+nv],axis=1)
    assert u.min()>0 and md<2e-8
    atomic(dest,u=u.reshape(nt,nz,h),v=v.reshape(nt,nz,h-1),w=w.reshape(nt,nz-1,h),meta=json.dumps(dict(cycle=cycle+1,div=md,period_residual=mismatch,min_u=float(u.min()),h=h,nt=nt)))
    return dest
def work(j):return str(orbit(*j))
def stokes():
    vals=[]
    for h in [12,24]:
        flow=(2,1,0)
        z=np.load(orbit(flow,h,96));q=z['u'].mean(axis=(1,2));k=np.arange(len(q))
        amp=2*np.mean(q*np.exp(-2j*np.pi*k/len(q)));j=np.arange(1,300,2)
        m,n=np.meshgrid(j,j,indexing='ij');ref=(EPS/(RE*conductance(2)))*np.sum(64/np.pi**4/(m*m*n*n)/(np.pi**2*(m*m+n*n/4)/RE+2j*np.pi/LAM))
        vals.append([h,float(q.mean()),float(abs(amp-ref)/abs(ref)),float(np.angle(amp/ref,deg=True))])
    return vals
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as pool:
        for p in pool.map(work,[(f,h,n) for f in FLOWS for h,n in ((16,64),(24,96))]):print(p,flush=True)
    print(stokes(),flush=True)
