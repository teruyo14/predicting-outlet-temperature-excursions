"""Independent cross-section projection. The only thermal datum is the old clock offset."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import sparse
from scipy.linalg import eigh_tridiagonal,eigh,expm
from scipy.sparse.linalg import splu
from design import OUT,ROOT,cases,key,pathflow,sha,BASE_OFFSET,D
NAX=160
DT=1/480
END=6.0
def refine_marker_field(u,v,w):
    """Refine the predictor's field conservatively in normal flux before clock integration."""
    from scipy.interpolate import RegularGridInterpolator
    nz,h=u.shape;a=nz/h
    psi=np.zeros((nz+1,h+1));psi[1:-1,1:]=np.cumsum(w,axis=1)/h;psi[:,-1]=0
    assert np.max(abs(-h*np.diff(psi,axis=0)[:,1:-1]-v))<2e-8
    z,y=np.meshgrid(np.linspace(0,a,2*nz+1),np.linspace(0,1,2*h+1),indexing="ij")
    psi=RegularGridInterpolator((np.linspace(0,a,nz+1),np.linspace(0,1,h+1)),psi)((z,y))
    u2=u.repeat(2,axis=0).repeat(2,axis=1)
    return u2,(-2*h*np.diff(psi,axis=0))[:,1:-1],(2*h*np.diff(psi,axis=1))[1:-1]
def physical_clock(ux,v,w,alpha,h):
    nz,ny=ux.shape; u=ux.ravel();idx=np.arange(u.size).reshape(ux.shape)
    i=np.r_[idx[:,:-1].ravel(),idx[:-1].ravel()]
    j=np.r_[idx[:,1:].ravel(),idx[1:].ravel()]
    drift=25*h*np.r_[v.ravel(),w.ravel()]
    f=alpha*h*h+drift;b=alpha*h*h-drift
    if min(f.min(),b.min())<0:raise ValueError('underresolved marker drift')
    M=sparse.coo_matrix((np.r_[f,b,-f,-b],(np.r_[j,i,i,j],np.r_[i,j,i,j])),shape=(u.size,u.size)).tocsc()
    I=sparse.eye(u.size,format='csc');dt=1/320;L=splu(I-(dt/2)*M);B=I+(dt/2)*M
    p=np.zeros_like(u);p[::h]=1/nz;m=p*0;last=-.5
    for n in range(1,1601):
        p1=L.solve(B@p);m1=L.solve(B@m+dt*.5*u*(p+p1));cur=(u@m1)/(u@p1)-.5
        if cur>=0:return float((n-1-last/(cur-last))*dt+BASE_OFFSET)
        p,m,last=p1,m1,cur
    raise ArithmeticError('clock did not cross')
def basis(ux,v,w,c,k,alpha,h,count,wall_matrix=False,length=50.,wall_depth=.2):
    nz,ny=ux.shape;ns=8;dy=np.r_[np.full(ns,wall_depth/ns),np.full(ny,1/h)]
    cap=np.r_[np.full(ns,c),np.ones(ny)];cond=np.r_[np.full(ns,k),np.ones(ny)]
    m=cap*dy;face=alpha/(dy[:-1]/(2*cond[:-1])+dy[1:]/(2*cond[1:]))
    bands=[]
    for mode in range(0,min(nz,2*count),2):
        lamz=(2*h*np.sin(np.pi*mode/(2*nz)))**2
        diag=(np.r_[0,face]+np.r_[face,0])/m+alpha*cond/cap*lamz
        vals,vec=eigh_tridiagonal(diag,-face/np.sqrt(m[:-1]*m[1:]),select='i',select_range=(0,min(count,len(m))-1))
        cz=np.cos(np.pi*mode*(np.arange(nz)+.5)/nz);cz/=np.linalg.norm(cz)
        for j,val in enumerate(vals):bands.append((val,cz,vec[:,j]/np.sqrt(m)))
    chosen=sorted(bands,key=lambda x:x[0])[:count]
    T=np.stack([np.outer(z,y) for _,z,y in chosen],axis=-1)
    weight=np.broadcast_to(m,(nz,len(m))).ravel();B=T.reshape(-1,count);WB=B.T*weight
    assert np.max(abs(WB@B-np.eye(count)))<1e-10
    # Centred conservative face transport, zero normal advective wall flux.
    fluid=T[:,ns:];adv=np.zeros_like(fluid)
    fy=(length/2)*v[:,:,None]*(fluid[:,:-1]+fluid[:,1:]);fz=(length/2)*w[:,:,None]*(fluid[:-1]+fluid[1:])
    adv[:,:-1]-=h*fy;adv[:,1:]+=h*fy;adv[:-1]-=h*fz;adv[1:]+=h*fz
    transported=np.zeros_like(T);transported[:,ns:]=adv
    C=WB@transported.reshape(-1,count)
    assert abs(C+C.T).max()<2e-8
    L=C-np.diag([x[0] for x in chosen]);U=np.pad(ux,((0,0),(ns,0)))
    speeds,V=eigh(WB@(U.ravel()[:,None]*B))
    assert speeds.min()>-1e-10 and speeds.max()<ux.max()+1e-8
    source=T[:,0,:].sum(axis=0)
    obs=(U.ravel()/U.sum())@B
    projected=speeds,V.T@L@V,V.T@source,obs@V
    if wall_matrix:
        solid=(T[:,:ns,:]@V).reshape(-1,count)
        K=alpha*k*(wall_depth/ns)/length**2*(solid.T@solid)
        assert np.linalg.eigvalsh(K).min()>-1e-13
        return (*projected,K)
    return projected
def profiles(x):
    return np.stack([np.sqrt(3)*(2*x-1),np.sqrt(3)*(1-4*np.abs(x-.5))],axis=-1)
def trace(ux,v,w,c,k,alpha,h,count,nx=NAX,dt=DT,end=END):
    speeds,L,source,obs=basis(ux,v,w,c,k,alpha,h,count)
    # Homogeneous inlet for positive characteristics. Symmetric split of the
    # transverse source/transport and axial characteristic shifts.
    aug=np.zeros((count+1,count+1));aug[:-1,:-1]=L;aug[:-1,-1]=source
    half=expm(.5*dt*aug);full=half@half
    x=np.arange(nx+1)/nx;pat=profiles(x)
    def src(E):return (E[:-1,-1,None,None]*pat[None,:,:]).reshape(count,-1)
    H,F=half[:-1,:-1],full[:-1,:-1];qh,qf=src(half),src(full)
    Y=qh.reshape(count,nx+1,2).copy();Y[:,0]=0
    C=(speeds*dt*nx)[:,None,None];assert np.max(C)<=1
    left=.5*C*(C+1);right=.5*C*(C-1);mid=1-C*C
    a=((1-C)*(2-C)/2)[:,0];b=(C*(2-C))[:,0];d=(C*(C-1)/2)[:,0]
    out=np.zeros((round(end/dt)+1,2));adj=obs@H;shift=(obs@qh).reshape(nx+1,2)[-1]
    for it in range(1,len(out)):
        Z=np.empty_like(Y);Z[:,0]=0
        Z[:,1:-1]=left*Y[:,:-2]+mid*Y[:,1:-1]+right*Y[:,2:]
        Z[:,-1]=a*Y[:,-1]+b*Y[:,-2]+d*Y[:,-3]
        out[it]=adj@Z[:,-1]+shift
        Y=(F@Z.reshape(count,-1)+qf).reshape(count,nx+1,2);Y[:,0]=0
    return np.arange(len(out))*dt,out
def extrema(t,y):
    def which(Y):
        i=int(np.argmax(Y))
        if i in (0,len(Y)-1):return float(t[i]),float(Y[i])
        frac=.5*(Y[i-1]-Y[i+1])/(Y[i-1]-2*Y[i]+Y[i+1])
        return float(t[i]+frac*(t[1]-t[0])),float(Y[i]-.25*(Y[i-1]-Y[i+1])*frac)
    tp,yp=which(y);tm,ym=which(-y)
    return dict(tp=tp,tm=tm,pos=yp,neg=ym,lag=abs(tp-tm),ceiling=D*(yp+ym))
def forecast(item):
    case,sign=item;a,re,r,c,k,alpha,_=case; h=32
    with np.load(pathflow(a,re,sign*r,h)) as f:ux=f['u'][0];v=f['v'];w=f['w']
    ph=h;pu,pv,pw=ux,v,w
    while 25*max(abs(pv).max(),abs(pw).max())>alpha*ph:
        pu,pv,pw=refine_marker_field(pu,pv,pw);ph*=2
    clock=physical_clock(pu,pv,pw,alpha,ph)
    # 32 modes is the single designated model. Rank 12 is an ablation.
    series={};row=dict(case=key(case),sign=sign,clock=clock,marker_h=ph)
    for rank in [12,32]:
        t,y=trace(ux,v,w,c,k,alpha,h,rank)
        series[f'y{rank}']=y
        row[f'full{rank}']=extrema(t,y[:,0]);row[f'split{rank}']=extrema(t,y[:,1])
    path=OUT/'predicted'/(key(case)+f'_{sign:+d}.npz');np.savez_compressed(path,t=t,**series)
    row['file']=path.name;row['sha']=sha(path)
    print(key(case),sign,round(clock,4),round(row['split32']['lag'],4),flush=True)
    return row
if __name__=='__main__':
    if (OUT/'prediction_lock.json').exists() or (OUT/'direct').exists():raise RuntimeError('requires fresh experiment')
    with ProcessPoolExecutor(3) as pool:rows=list(pool.map(forecast,[(c,s) for c in cases() for s in [-1,1]]))
    files=[*sorted((ROOT/'code').glob('*.py')),*sorted((ROOT/'code').glob('*.cpp')),ROOT/'protocol.md',*sorted((OUT/'flows').glob('*.npz'))]
    doc=dict(cases=cases(),rows=rows,files={str(p.relative_to(ROOT)):sha(p) for p in files})
    p=OUT/'prediction_lock.json'
    with p.open('x') as f:json.dump(doc,f,indent=2);f.write('\n')
    (OUT/'prediction_lock.sha256').write_text(sha(p)+'  prediction_lock.json\n');print('FROZEN',sha(p),flush=True)
