from basis import basis
from study import pathflow,source,HORIZON
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
def predict(c,parity,rank=64):
    length,depth,pr,r=c;nx=128;dt=1/320;chi=length/(10*pr)
    with np.load(pathflow(2.5,10,r,32)) as z:
        speeds,L,b,w,K=basis(z['u'][0],z['v'],z['w'],.8,20,chi,32,rank,parity,length,depth)
    adv=sparse.diags([-.5*np.ones(nx-2),np.r_[2.5,np.full(nx-2,2.)],np.r_[-2.,np.full(nx-1,-1.5)]],[-2,-1,0],format='csr')*nx
    lap=sparse.diags([np.ones(nx-1),np.r_[-1.,np.full(nx-2,-2.),-1.],np.ones(nx-1)],[-1,0,1],format='csr')*nx**2
    op=sparse.kron(sparse.eye(nx),L,format='csc')+sparse.kron(adv,sparse.diags(speeds),format='csc')+sparse.kron(lap,K,format='csc')
    eye=sparse.eye(nx*rank,format='csc');plus=eye+dt/2*op;factor=splu(eye-dt/2*op,permc_spec='NATURAL')
    forcing=np.outer(source(nx)[:,1],b).ravel()
    y=np.zeros(HORIZON*320+1);state=np.zeros_like(forcing)
    for i in range(1,len(y)):
        state=factor.solve(plus@state+dt*forcing)
        y[i]=w@(1.5*state[-rank:]-.5*state[-2*rank:-rank])
    return np.arange(len(y))*dt,y
