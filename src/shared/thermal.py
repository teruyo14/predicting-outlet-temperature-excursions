"""Pressure-gradient-matched LBM flow and conjugate finite-volume thermal response.
All times use L/U_ref. The bulk outlet reading is flux-normalized in each duct."""
from pathlib import Path
import argparse,json,csv
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve,splu
def lap(n):
    diag=np.full(n,2.);diag[[0,-1]]=1
    return sparse.diags([-np.ones(n-1),diag,-np.ones(n-1)],[-1,0,1],format='csc')
def overlap(n,m):
    x=np.arange(n+1)/n;y=np.arange(m+1)/m
    return n*np.maximum(0,np.minimum(x[1:,None],y[None,1:])-np.maximum(x[:-1,None],y[None,:-1]))
def transfer(u,nz,ny,centered=False):
    z,y=u.shape[1:]
    a,b=overlap(nz,z),overlap(ny,y)
    v=np.stack([a@f@b.T for f in u]);dz=3/nz;dy=1/ny
    # Oriented internal faces only. Orthogonal Neumann projection enforces local volume continuity.
    cell=np.arange(nz*ny).reshape(nz,ny)
    i=np.r_[cell[:,:-1].ravel(),cell[:-1,:].ravel()]
    j=np.r_[cell[:,1:].ravel(),cell[1:,:].ravel()]
    m=len(i);face=np.arange(m)
    B=sparse.coo_matrix((np.r_[np.ones(m),-np.ones(m)],(np.r_[i,j],np.r_[face,face])),shape=(nz*ny,m)).tocsc()
    flux=np.r_[((v[1,:,:-1]+v[1,:,1:])*.5/dy).ravel(),((v[2,:-1]+v[2,1:])*.5/dz).ravel()]
    grad=sparse.diags(np.r_[np.full(nz*(ny-1),1/dy**2),np.full((nz-1)*ny,1/dz**2)])
    M=(B@grad@B.T).tocsc();pot=np.r_[0,spsolve(M[1:,1:],(B@flux)[1:])]
    delta=grad@(B.T@pot);flux-=delta
    interior=(cell+2*(1+np.arange(nz)[:,None])).ravel()
    donor=np.where(flux>=0,i,j)
    ad=sparse.coo_matrix((np.r_[flux,-flux],(np.r_[interior[i],interior[j]],np.r_[interior[donor],interior[donor]])),shape=(nz*(ny+2),)*2).tocsc()
    if centered:
        # Upwind minus centered flux equals |F| times half the donor/receiver difference.
        face_lap=B@sparse.diags(.5*np.abs(flux))@B.T
        cc=face_lap.tocoo()
        ad-=sparse.coo_matrix((cc.data,(interior[cc.row],interior[cc.col])),shape=ad.shape).tocsc()
    return v[0],ad,dict(face_divergence=float(np.max(abs(B@flux))),projection_max_velocity=max(np.max(abs(delta[:nz*(ny-1)]))*dy,np.max(abs(delta[nz*(ny-1):]))*dz))
def assemble(u,nx,nz,ny,centered=False,wall_capacity=.6):
    ux,ad,checks=transfer(u,nz,ny,centered=centered);mean=ux.mean()
    assert ux.min()>0 and abs(mean-u[0].mean())<5e-12
    dy=1/ny;dz=3/nz;delta=np.r_[.1,.1,np.full(ny,dy)]
    k=np.r_[20.,20.,np.ones(ny)];cap=np.r_[np.full(2,wall_capacity),np.ones(ny)];nk=ny+2
    face=.3/(delta[:-1]/(2*k[:-1])+delta[1:]/(2*k[1:]))
    wall=sparse.diags([-face,np.r_[face,0]+np.r_[0,face],-face],[-1,0,1])
    eye=lambda n:sparse.eye(n,format='csc');kron=lambda a,b:sparse.kron(a,b,format='csc')
    section=kron(eye(nz),wall)+kron(lap(nz)/dz**2,sparse.diags(.3*k*delta))+ad*(50*dy)
    A=kron(eye(nx),section)+kron(lap(nx)*nx**2/50**2,kron(eye(nz),sparse.diags(.3*k*delta*(np.arange(nk)<2))))
    speed=np.pad(ux,((0,0),(2,0)))*delta
    A+=kron(sparse.diags([-np.ones(nx-1),np.ones(nx)],[-1,0])*nx,sparse.diags(speed.ravel()))
    mass=np.tile(delta*cap,nx*nz);x=(np.arange(nx)+.5)/nx;s=2*x-1;s/=np.sqrt(np.mean(s*s))
    src=np.zeros(len(mass));src[::nk]=np.repeat(s,nz)
    return A,mass,src,ux,checks
def response(u,nx,nz,ny,dt,tend=10.,centered=False):
    A,mass,src,ux,checks=assemble(u,nx,nz,ny,centered=centered);mean=ux.mean();nk=ny+2
    lu=splu((sparse.diags(mass)+dt*A).tocsc());state=np.zeros_like(mass);old_energy=0
    g=[0.];res=0;peak=.0;snapshot=None
    for _ in range(round(tend/dt)):
        state=lu.solve(mass*state+dt*src)
        section=state[-nz*nk:].reshape(nz,nk)[:,2:];y=(ux*section).mean()/mean
        e=mass@state/(nx*nz);res=max(res,abs((e-old_energy)/dt+mean*y-src[::nk].mean()));old_energy=e
        g.append(y)
        if y>peak:
            peak=y;snapshot=state.reshape(nx,nz,nk).copy()
    g=np.array(g);checks.update(peak=peak,peak_time=dt*np.argmax(g),energy_residual=res,bulk=mean,tail=abs(g[-1])/peak)
    if res>1e-9 or checks['face_divergence']>1e-10 or checks['tail']>1e-5:raise RuntimeError(checks)
    return g,snapshot,checks
def shift(a,i):
    if i==0:return a.copy()
    b=np.zeros_like(a)
    if i<len(a):b[i:]=a[:-i]
    return b
V=1.1;J=2*np.sin(V/2);CODES=np.array([[2,-6,5,-4,4],[-2,5,-4,6,-4]])/6
def limits(g,delay,dt):
    lag=round(delay/dt)
    a=np.pad(g,(0,6*lag))
    rows=[];waves=[]
    for coef in CODES:
        h=sum(c*shift(a,lag*j) for j,c in enumerate(coef));waves.append(h)
        m1=J*max(abs(h));m2=max(2*np.sin(V)*max(abs(h)),J*np.ptp(h))
        three=J*max(abs(h-shift(h,lag)+shift(h,2*lag)))
        rows.append((m1,m2,three))
    return np.array(rows),np.array(waves)
def save_csv(file,rows):
    with open(file,'w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def runfile(path,out,dims,label):
    nx,nz,ny,dt=dims;nm=path.stem+'_'+label
    target=out/('heat_'+nm+'.npz')
    if target.exists():return
    with np.load(path) as a:u=a['u']
    g,s,ck=response(u,nx,nz,ny,dt)
    delays=np.arange(1,round(4.5/dt)+1)*dt; edges=np.array([limits(g,dl,dt)[0] for dl in delays])
    _,waves=limits(g,4.,dt);pw=abs(np.fft.rfft(waves,axis=1))**2
    ck.update(power_mismatch=np.linalg.norm(pw[0]-pw[1])/np.linalg.norm(pw[0]),nx=nx,ny=ny,nz=nz,dt=dt)
    tmp=target.with_suffix('.pending.npz')
    np.savez_compressed(tmp,g=g,snapshot=s.astype('f'),delays=delays,edges=edges,meta=json.dumps(ck));tmp.replace(target)
    print(nm,ck,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output');p.add_argument('--gpu-results',action='store_true');args=p.parse_args();out=Path(args.output)
    if args.gpu_results:
        for path in sorted(out.glob('q*_h*_x*_r*.npz')):
            if path.name.endswith('checkpoint.npz'):continue
            runfile(path,out,(48,24,12,.025),'medium')
    else:
        for label,dims,h in [('coarse',(32,16,8,.05),12),('medium',(48,24,12,.025),24),('fine',(64,32,16,.0125),32)]:
            for r in (0,4,-4):
                for q in ((27,) if label=='fine' else (27,19)):
                    runfile(out/f'q{q}_h{h}_x1_r{r}.npz',out,dims,label)
