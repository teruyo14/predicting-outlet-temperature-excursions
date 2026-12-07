import numpy as np
from scipy.linalg import eigh_tridiagonal,eigh
def span_flux(nz,parity):
    if parity==0:return np.ones(nz)
    return np.sqrt(2)*np.cos(np.pi*(np.arange(nz)+.5)/nz)*np.sinc(.5/nz)
def outlet_weights(U,parity):
    if parity==0:return U/U.sum()
    half=U.shape[0]//2
    assert U.shape[0]==2*half
    return np.concatenate([.5*U[:half]/U[:half].sum(),-.5*U[half:]/U[half:].sum()])
def basis(ux,v,w,c,k,alpha,h,count,parity,length,wall_depth):
    nz,ny=ux.shape;ns=8;dy=np.r_[np.full(ns,wall_depth/ns),np.full(ny,1/h)]
    cap=np.r_[np.full(ns,c),np.ones(ny)];cond=np.r_[np.full(ns,k),np.ones(ny)]
    m=cap*dy;face=alpha/(dy[:-1]/(2*cond[:-1])+dy[1:]/(2*cond[1:]))
    bands=[]
    for mode in range(parity,min(nz,2*count),2):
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
    source=T[:,0,:].T@span_flux(nz,parity)
    obs=(outlet_weights(U,parity).ravel())@B
    projected=speeds,V.T@L@V,V.T@source,obs@V
    solid=(T[:,:ns,:]@V).reshape(-1,count)
    K=alpha*k*(wall_depth/ns)/length**2*(solid.T@solid)
    assert np.linalg.eigvalsh(K).min()>-1e-13
    return (*projected,K)
