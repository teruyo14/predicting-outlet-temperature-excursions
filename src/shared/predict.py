from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,hashlib,json,sys
import numpy as np
from scipy.linalg import eigh_tridiagonal
from orbit import *
SAMPLE=64;PHASES=16;END=3;CLOCK=1024
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def profile(nx):
    x=(np.arange(nx)+.5)/nx;p=1-4*abs(x-.5);return p/np.sqrt(np.mean(p*p))
def geometry(h,ns):
    chi=LAM/(RE*PR);dy=np.r_[np.full(ns,DEPTH/ns),np.full(h,1/h)];cap=np.r_[np.full(ns,CAP),np.ones(h)];k=np.r_[np.full(ns,K),np.ones(h)]
    res=dy[:-1]/(2*k[:-1])+dy[1:]/(2*k[1:]);res[ns-1]+=RC
    return dy,dy*cap,k,chi/res
def modes(flow,rank=32):
    a,p,r=flow;h=16;ns=6;nz=a*h;dy,m,k,f=geometry(h,ns);chi=LAM/(RE*PR);bands=[]
    for j in range(0,nz,2):
        diffz=(2*h*np.sin(np.pi*j/(2*nz)))**2
        eig,vec=eigh_tridiagonal((np.r_[0,f]+np.r_[f,0])/m+chi*k*dy/m*diffz,-f/np.sqrt(m[1:]*m[:-1]))
        z=np.cos(np.pi*j*(np.arange(nz)+.5)/nz);z/=np.linalg.norm(z)
        bands.extend((e,z,vec[:,i]/np.sqrt(m)) for i,e in enumerate(eig))
    sel=sorted(bands,key=lambda t:t[0])[:rank];B=np.stack([np.outer(z,y) for _,z,y in sel],axis=-1)
    fluid=B[:,ns:,:];flat=fluid.reshape(-1,rank);solid=B[:,:ns,:].reshape(-1,rank)
    axial=chi*K*dy[0]/LAM**2*(solid.T@solid)
    W=flat.T/h; b=B[:,0].sum(0)
    U=[];C=[];obs=[]
    with np.load(path(flow,h,64)) as z:
        for u,v,w in zip(z['u'],z['v'],z['w']):
            normal=(LAM/2)*v[:,:,None]*(fluid[:,:-1]+fluid[:,1:]);side=(LAM/2)*w[:,:,None]*(fluid[:-1]+fluid[1:]);ad=np.zeros_like(fluid)
            ad[:,:-1]-=h*normal;ad[:,1:]+=h*normal;ad[:-1]-=h*side;ad[1:]+=h*side
            C.append(W@ad.reshape(-1,rank));U.append(W@(u.reshape(-1,1)*flat));obs.append(u.ravel()@flat/u.sum())
    assert np.max(abs(np.array(C)+np.transpose(C,(0,2,1))))<1e-8
    return np.array([x[0] for x in sel]),axial,b,np.array(U),np.array(C),np.array(obs)
def flowtrace(flow):
    a,p,r=flow;rank=32;nx=72;nt=64;dt=1/CLOCK;lam,axial,b,U,C,W=modes(flow,rank)
    starts=(np.arange(PHASES)*p*CLOCK//PHASES);last=int(starts[-1])+END*CLOCK
    state=np.zeros((PHASES,nx,rank));prior=np.zeros_like(state);source=profile(nx)[:,None]*b
    y=np.zeros((PHASES,END*SAMPLE+1));lap=np.zeros_like(state);grad=lap.copy();names=np.arange(PHASES)
    dphase=CLOCK*p/nt
    for n in range(last):
        x=n/dphase;j=int(x)%nt;w=x-int(x);jj=(j+1)%nt
        Um=(1-w)*U[j]+w*U[jj];Cm=(1-w)*C[j]+w*C[jj]
        grad[:,0]=2*state[:,0];grad[:,1]=1.5*state[:,1]-2.5*state[:,0]
        grad[:,2:]=1.5*state[:,2:]-2*state[:,1:-1]+.5*state[:,:-2]
        lap[:,0]=state[:,1]-state[:,0];lap[:,-1]=state[:,-2]-state[:,-1]
        lap[:,1:-1]=state[:,2:]-2*state[:,1:-1]+state[:,:-2]
        cur=state@Cm.T-nx*grad@Um.T+nx**2*lap@axial
        state+=dt/(1+.5*dt*lam)*(-lam*state+1.5*cur-.5*prior+((n>=starts)[:,None,None]*source))
        prior=cur
        if (n+1)%(CLOCK//SAMPLE)==0:
            age=(n+1-starts)//(CLOCK//SAMPLE);sel=(age>=0)&(age<=END*SAMPLE);x=(n+1)/dphase;j=int(x)%nt;w=x-int(x)
            obs=(1-w)*W[j]+w*W[(j+1)%nt]
            y[names[sel],age[sel]]=(1.5*state[sel,-1]-.5*state[sel,-2])@obs
    assert np.isfinite(y).all() and np.max(abs(y))<5
    return y
def pulses(y,p,method):
    data=np.empty((PHASES,len(LAGS),y.shape[1]));avg=y.mean(0)
    for i in range(PHASES):
        for j,lag in enumerate(LAGS):
            n=round(SAMPLE*lag);shift=i+round(PHASES*lag/p);assert abs(round(PHASES*lag/p)-PHASES*lag/p)<1e-12
            first=avg if method=='mean' else y[i];second=avg if method=='mean' else y[shift%PHASES] if method=='phase' else y[i]
            data[i,j]=first;data[i,j,n:]-=second[:-n]
    return data
def predict(flow):
    y=flowtrace(flow);out=OUT/'prediction'/(key(flow)+'.npz');data={k:pulses(y,flow[1],k) for k in ('phase','shift','mean')}
    atomic(out,steps=y,**data);print('forecast',key(flow),flush=True)
    return dict(flow=flow,file=out.name,sha=sha(out),choice={k:np.argmax(abs(v).max(axis=-1),axis=1).tolist() for k,v in data.items()})
def freeze():
    assert not (OUT/'lock.json').exists() and not (OUT/'reference').exists()
    with ProcessPoolExecutor(4) as pool:rows=list(pool.map(predict,FLOWS))
    files=[ROOT/'protocol.md',ROOT/'code/orbit.py',ROOT/'code/mac.py',Path(__file__).resolve(),*[path(f,16,64) for f in FLOWS]]
    dest=OUT/'lock.json'
    with dest.open('x') as fp:json.dump(dict(rows=rows,files={str(p.relative_to(ROOT)):sha(p) for p in files},lag=LAGS.tolist(),sample=SAMPLE),fp,indent=2)
    (OUT/'lock.sha256').write_text(sha(dest)+'  lock.json\n');print('FROZEN',sha(dest),flush=True)
def lock():
    p=OUT/'lock.json';d=json.loads(p.read_text());assert sha(p)==(OUT/'lock.sha256').read_text().split()[0]
    for k,v in d['files'].items():assert sha(ROOT/k)==v,k
    for r in d['rows']:assert sha(OUT/'prediction'/r['file'])==r['sha']
    return d,sha(p)
if __name__=='__main__':freeze()
