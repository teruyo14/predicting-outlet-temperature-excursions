"""Two identical conducting walls, with an independently selectable heat redistribution at either wall."""
from pathlib import Path
import json,sys
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from thermal import transfer,lap,limits,save_csv

def twin_operator(u,nx,nz,ny,centered=False):
    ux,adv,diag=transfer(u,nz,ny,centered=centered);co=adv.tocoo();nk=ny+4
    wide=lambda i:(i//(ny+2))*nk+i%(ny+2)
    adv=sparse.coo_matrix((co.data,(wide(co.row),wide(co.col))),shape=(nk*nz,nk*nz)).tocsc()
    d=np.r_[.1,.1,np.full(ny,1/ny),.1,.1]
    fluid=np.arange(nk);fluid=(fluid>=2)&(fluid<2+ny)
    k=np.where(fluid,1.,20.);c=np.where(fluid,1.,.6)
    f=.3/(d[1:]/(2*k[1:])+d[:-1]/(2*k[:-1]))
    wall=sparse.diags([-f,np.r_[f,0]+np.r_[0,f],-f],[-1,0,1])
    K=lambda a,b:sparse.kron(a,b,format='csc');I=lambda n:sparse.eye(n,format='csc')
    plane=K(I(nz),wall)+K(lap(nz)*(nz/3)**2,sparse.diags(.3*k*d))+adv*(50/ny)
    vel=np.pad(ux,((0,0),(2,2)))*d
    A=K(I(nx),plane)+K(lap(nx)*nx**2,K(I(nz),sparse.diags(.3*k*d*(~fluid)/50**2)))
    A+=K(sparse.diags([-np.ones(nx-1),np.ones(nx)],[-1,0])*nx,sparse.diags(vel.ravel()))
    m=np.tile(d*c,nx*nz);source=np.zeros((len(m),2));x=2*(np.arange(nx)+.5)/nx-1
    tilt=np.repeat(x/np.sqrt(np.mean(x*x)),nz);source[::nk,0]=tilt;source[nk-1::nk,1]=tilt
    return A,m,source,ux,diag

def step_pair(u,grid,check_mix=False,centered=False):
    nx,nz,ny,dt=grid;A,m,q,ux,d=twin_operator(u,nx,nz,ny,centered)
    if check_mix:q=np.column_stack((q,q@np.array([.675,.325])))
    T=np.zeros_like(q,order='F');old=np.zeros(q.shape[1]);g=[old];res=0.
    lu=splu((sparse.diags(m)+dt*A).tocsc())
    for _ in range(round(8/dt)):
        T=lu.solve(m[:,None]*T+dt*q)
        face=T[-nz*(ny+4):].reshape(nz,ny+4,-1)[:,2:2+ny]
        y=(ux[:,:,None]*face).mean((0,1))/ux.mean();energy=m@T/(nx*nz)
        res=max(res,float(np.max(abs((energy-old)/dt+ux.mean()*y))));old=energy;g.append(y)
    g=np.array(g)
    err=float(max(abs(g[:,2]-g[:,:2]@[.675,.325]))) if check_mix else 0.
    assert res<1.e-9 and err<1.e-11 and max(abs(g[-1]))<1.e-7
    return g[:,:2],dict(energy=res,direct_mix=err,**d)

def run(root):
    from flow import solve,cpu_engine
    base=root/'lbm';out=root/'reflection';out.mkdir(exist_ok=True)
    for label,h,grid,rs in [('medium',24,(48,24,12,.025),(0,.125,-.125,.25,-.25,.5,-.5,1,-1,1.5,-1.5,2,-2,2.5,-2.5,3,-3,4,-4)),
                            ('coarse',12,(32,16,8,.025),(0,.125,-.125,.25,-.25,.5,-.5,1,-1,2,-2,4,-4)),
                            ('fine',32,(64,32,16,.0125),(0,.125,-.125,.25,-.25,1,-1,2,-2,4,-4))]:
        for r in rs:
            p=out/f'{label}_r{r:g}.npz'
            if p.exists():continue
            fname=f'q27_h{h}_x1_r{r:g}.npz';flow=base/fname
            if not flow.exists():
                flow=out/fname
                if not flow.exists():
                    u,m=solve(27,h,1,r,cpu_engine());np.savez_compressed(flow,u=u,meta=json.dumps(m))
            g,d=step_pair(np.load(flow)['u'],grid,check_mix=(abs(r)==4))
            np.savez_compressed(p,g=g,meta=json.dumps(d),dt=grid[-1]);print(label,r,d['energy'],flush=True)
if __name__=='__main__':run(Path(sys.argv[1]))
