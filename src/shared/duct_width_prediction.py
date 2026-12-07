"""Freeze predictions using only steady fields and the two reference observations."""
import csv, hashlib, json, sys, os
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu,spsolve
from flow import ROOT,filename
from concurrent.futures import ProcessPoolExecutor

def generator(v,w,h):
    nz,ny=v.shape[0],w.shape[1]; index=np.arange(nz*ny).reshape(nz,ny)
    i=np.r_[index[:,:-1].ravel(),index[:-1].ravel()]
    j=np.r_[index[:,1:].ravel(),index[1:].ravel()]
    drift=25*h*np.r_[v.ravel(),w.ravel()]
    forward=.3*h*h+drift; backward=.3*h*h-drift
    assert min(forward.min(),backward.min())>=0
    q=sparse.coo_matrix((np.r_[forward,backward,-forward,-backward],
        (np.r_[i,j,i,j],np.r_[j,i,i,j])),shape=(nz*ny,)*2).tocsc()
    assert np.max(np.abs(q.sum(axis=1)))<1e-9 and np.max(np.abs(q.sum(axis=0)))<1e-8
    return q

def features(case):
    a,r=case;h=32
    with np.load(filename(a,r,h)) as f:
        ux=f['u'][0]; q=generator(f['v'],f['w'],h)
    nz,ny=ux.shape; u=ux.ravel();bulk=u.mean()
    wall=np.arange(0,nz*ny,ny)
    shell=u<bulk
    tau=np.zeros_like(u);tau[shell]=spsolve(-q[shell,:][:,shell],np.ones(np.sum(shell)))
    dt=1/320
    p=np.zeros_like(u);p[wall]=1/nz
    m=np.zeros_like(u); ident=sparse.eye(len(u),format='csc')
    M=q.T.tocsc(); lu=splu(ident-(dt/2)*M);right=ident+(dt/2)*M
    previous=-.5
    for k in range(1,1601):
        p1=lu.solve(right@p)
        m1=lu.solve(right@m+dt*.5*u*(p+p1))
        current=np.dot(u,m1)/np.dot(u,p1)-.5
        if current>=0: break
        p,m=p1,m1;previous=current
    else: raise ValueError('Clock did not cross 1/2')
    assert abs(p1.sum()-1)<1.e-9
    return dict(A=a,R=r,bulk=bulk,mfpt=tau[wall].mean(),clock=(k-1-previous/(current-previous))*dt)

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def freeze():
    dst=ROOT/'results'/'prediction_lock.json'
    if dst.exists() or (ROOT/'results'/'heat').exists(): raise RuntimeError('Use a fresh result directory before predicting.')
    widths=[3.,1.,1.5,2.,4.,6.]
    with ProcessPoolExecutor(2) as p:
        rows=list(p.map(features,[(a,r) for a in widths for r in [-4,4]]))
    refrows=list(csv.DictReader((ROOT/'study'/'reference_velocity_exchange.csv').open()))
    target={int(x['axial_sign'])*4:float(x['tp']) for x in refrows if x['grid']=='192x144x72' and x['axial_sign']==x['secondary_sign']}
    x0,x1=rows[0:2]
    def base(x):return .5/x['bulk']
    def diff(x):return target[x['R']]-base(x)
    slope=(diff(x1)-diff(x0))/(x1['mfpt']-x0['mfpt']);intercept=diff(x0)-slope*x0['mfpt']
    bias=np.mean([target[x['R']]-x['clock'] for x in rows[:2]])
    refb=np.mean([base(x) for x in rows[:2]])
    for x in rows:
        x['primary']=base(x)+intercept+slope*x['mfpt']
        x['secondary']=bias+x['clock']
        x['carry']=target[x['R']]+base(x)-refb
        x['equal']=np.mean(list(target.values()))+base(x)-refb
    scripts={x.name:sha(x) for x in (ROOT/'study').iterdir() if x.is_file() and x.name in ['protocol.md','reference_velocity_exchange.csv','mac.py','flow.py','predict.py','thermal.cpp','direct.py']}
    fields={filename(x['A'],x['R'],32).name:sha(filename(x['A'],x['R'],32)) for x in rows}
    doc=dict(reference=target,slope=slope,intercept=intercept,clock_offset=bias,rows=rows,scripts=scripts,fields=fields)
    with dst.open('x') as f:json.dump(doc,f,indent=2);f.write('\n')
    (ROOT/'results'/'prediction_lock.sha256').write_text(sha(dst)+'  prediction_lock.json\n')
    print('frozen',sha(dst),'slope',slope,'intercept',intercept,'bias',bias)
    for x,y in zip(rows[::2],rows[1::2]):
        print(x['A'],x['primary'],y['primary'],y['primary']-x['primary'],y['secondary']-x['secondary'],flush=True)
if __name__=='__main__':freeze()
