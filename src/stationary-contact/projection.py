import numpy as np
from scipy.linalg import eigh_tridiagonal, eigh
from design import D
def basis(ux,v,w,c,k,alpha,h,count,wall_matrix=False,length=50.,wall_depth=.2,rc=0.):
    nz,ny=ux.shape;ns=8;dy=np.r_[np.full(ns,wall_depth/ns),np.full(ny,1/h)]
    cap=np.r_[np.full(ns,c),np.ones(ny)];cond=np.r_[np.full(ns,k),np.ones(ny)]
    m=cap*dy;face=alpha/(dy[:-1]/(2*cond[:-1])+dy[1:]/(2*cond[1:]))
    face[ns-1] = alpha / (dy[ns-1]/(2*k) + rc + dy[ns]/2)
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
def extrema(t,y):
    def which(Y):
        i=int(np.argmax(Y))
        if i in (0,len(Y)-1):return float(t[i]),float(Y[i])
        frac=.5*(Y[i-1]-Y[i+1])/(Y[i-1]-2*Y[i]+Y[i+1])
        return float(t[i]+frac*(t[1]-t[0])),float(Y[i]-.25*(Y[i-1]-Y[i+1])*frac)
    tp,yp=which(y);tm,ym=which(-y)
    return dict(tp=tp,tm=tm,pos=yp,neg=ym,lag=abs(tp-tm),ceiling=D*(yp+ym))
