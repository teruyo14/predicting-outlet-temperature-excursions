"""Post-lock sensitivity, using 48 cells/H and half the time step in both predictors."""
from pathlib import Path
import sys,json,csv
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve,splu
from predict import generator
from flow import ROOT
def read(a,r,h):
    p=ROOT/'results/flows'/f'A{a:g}_R{r:+d}_h{h}.npz'
    if not p.exists():p=ROOT/'replication/results/flows'/p.name
    with np.load(p) as f:return f['u'][0],f['v'],f['w']
def compute(a,r,h):
    ux,v,w=read(a,r,h);u=ux.flatten();bulk=u.mean();q=generator(v,w,h)
    outside=u<bulk; tau=np.zeros_like(u);tau[outside]=spsolve(-q[outside,:][:,outside],np.ones(outside.sum()))
    dt=1/640;I=sparse.eye(len(u),format='csc');T=q.T.tocsc();lu=splu(I-dt*T/2);B=I+dt*T/2
    P=np.zeros_like(u);P[::h]=1/ux.shape[0];X=np.zeros_like(u);last=-.5
    for n in range(1,3201):
        P1=lu.solve(B@P); X1=lu.solve(B@X+u*(dt/2)*(P1+P))
        residual=(u@X1)/(u@P1)-.5
        if residual>=0:break
        P,X,last=P1,X1,residual
    else:raise RuntimeError('no transit')
    return dict(A=a,R=r,bulk=bulk,mfpt=np.mean(tau[::h]),clock=(n-1-last/(residual-last))*dt)
if __name__=='__main__':
    rows=[compute(a,r,48) for a in [3,1,1.5,2,4,6,1.25,2.5,8] for r in [-4,4]]
    t=np.array([.565625,.65]);ref=rows[:2];dt=t-.5/np.array([x['bulk'] for x in ref])
    slope=(dt[1]-dt[0])/(ref[1]['mfpt']-ref[0]['mfpt'])
    ic=dt[0]-slope*ref[0]['mfpt'];bias=np.mean(t-[x['clock'] for x in ref])
    for x in rows:
        x.update(primary=.5/x['bulk']+ic+slope*x['mfpt'],secondary=x['clock']+bias)
    with (ROOT/'results/resolution_check.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print('training-only coefficients',slope,ic,bias)
