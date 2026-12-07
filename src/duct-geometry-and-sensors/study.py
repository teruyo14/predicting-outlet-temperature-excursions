"""Frozen geometry/Prandtl transfer study. Reference solutions are allowed only after freeze."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
import ctypes as ct
import json, os, sys
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from design import ROOT,OUT,D,sha,pathflow,make_flow
from forecast import basis,extrema
from reference import thermal_inputs,compile_kernel
from scipy.linalg import norm

CASES=list(product([25,75],[.1,.4],[10,40],[-4,4]))
NAMES=('full','split')
GRIDS={'coarse':(96,16,4,1),'medium':(128,24,6,2),'fine':(160,32,8,3)}
HORIZON=8
def key(c):
    length,depth,pr,r=c
    return f'L{length}_Hwall{depth:g}_Pr{pr}_R{r:+d}'
def source(nx):
    x=(np.arange(nx)+.5)/nx
    pattern=np.stack([2*x-1,1-4*abs(x-.5)],axis=1)
    pattern/=np.sqrt(np.mean(pattern**2,axis=0));return pattern
def predict(c,rank):
    length,depth,pr,r=c;nx=128;dt=1/320;chi=length/(10*pr)
    with np.load(pathflow(2.5,10,r,32)) as z:
        speeds,L,b,w,K=basis(z['u'][0],z['v'],z['w'],.8,20,chi,32,rank,True,length,depth)
    adv=sparse.diags([-.5*np.ones(nx-2),np.r_[2.5,np.full(nx-2,2.)],np.r_[-2.,np.full(nx-1,-1.5)]],[-2,-1,0],format='csr')*nx
    lap=sparse.diags([np.ones(nx-1),np.r_[-1.,np.full(nx-2,-2.),-1.],np.ones(nx-1)],[-1,0,1],format='csr')*nx**2
    op=sparse.kron(sparse.eye(nx),L,format='csc')+sparse.kron(adv,sparse.diags(speeds),format='csc')+sparse.kron(lap,K,format='csc')
    eye=sparse.eye(nx*rank,format='csc');plus=eye+dt/2*op;factor=splu(eye-dt/2*op,permc_spec='NATURAL')
    forcing=(source(nx)[:,None,:]*b[None,:,None]).reshape(nx*rank,2)
    y=np.zeros((HORIZON*320+1,2));state=np.zeros_like(forcing)
    for i in range(1,len(y)):
        state=factor.solve(plus@state+dt*forcing)
        y[i]=w@(1.5*state[-rank:]-.5*state[-2*rank:-rank])
    return np.arange(len(y))*dt,y
def freeze_one(c):
    save={};scores={}
    for rank in [32,64]:
        t,y=predict(c,rank);save[f'rank{rank}']=y
        scores[str(rank)]={n:extrema(t,y[:,j]) for j,n in enumerate(NAMES)}
    path=OUT/'predicted'/(key(c)+'.npz');np.savez_compressed(path,t=t,**save)
    spread=abs(scores['64']['split']['ceiling']-scores['32']['split']['ceiling'])
    return dict(case=c,key=key(c),file=path.name,sha=sha(path),scores=scores,guard=max(.001,2*spread))
def freeze():
    path=OUT/'lock.json';assert not path.exists() and not (OUT/'direct').exists()
    with ProcessPoolExecutor(3) as p:rows=list(p.map(freeze_one,CASES))
    files=[*sorted((ROOT/'code').glob('*.py')),*sorted((ROOT/'code').glob('*.cpp')),ROOT/'protocol.md',*sorted((OUT/'flows').glob('*.npz'))]
    with path.open('x') as f:json.dump(dict(rows=rows,files={str(q.relative_to(ROOT)):sha(q) for q in files}),f,indent=2)
    (OUT/'lock.sha256').write_text(sha(path)+'  lock.json\n');print('FROZEN',sha(path),flush=True)
def check():
    f=OUT/'lock.json';lock=sha(f);assert lock==(OUT/'lock.sha256').read_text().split()[0]
    doc=json.loads(f.read_text())
    for k,h in doc['files'].items():assert sha(ROOT/k)==h,k
    for r in doc['rows']:assert sha(OUT/'predicted'/r['file'])==r['sha']
    return lock,doc
def integrate(vectors,a,nx,h,ns,sub,horizon,lag=None):
    ptr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    fn=ct.CDLL(str(compile_kernel())).response
    fn.argtypes=[ct.c_int]*6+[ct.c_double]+[ptr]*10;fn.restype=None
    n=horizon*320;y=np.zeros(n+1);cmd=np.ones(n*sub);dt=1/(320*sub)
    if lag is not None:cmd[round(lag/dt):]=0.
    fn(nx,round(a*h),h+ns,n,sub,2,dt,*vectors,cmd,y)
    assert np.isfinite(y).all()
    return np.arange(n+1)/320,y
def direct(item):
    c,name,grid,lag,lock=item;length,depth,pr,r=c
    out=OUT/'direct'/(key(c)+'_'+name+'_'+grid+'.npz')
    if out.exists():
        with np.load(out) as f:assert str(f['lock'])==lock
        return out.name
    nx,h,ns,sub=GRIDS[grid];chi=length/(10*pr)
    v,div=thermal_inputs(2.5,10,r,.8,20,chi,nx,h,ns,'full' if name=='full' else 'split',48,length,depth)
    t,y=integrate(v,2.5,nx,h,ns,sub,HORIZON,lag)
    # The primary analysis uses a common 8-transit window. Retain a longer direct check when indicated.
    extend=abs(y[-1])>.001*max(abs(y)) or np.argmax(abs(y))>.9*(len(y)-1)
    if extend:t,y=integrate(v,2.5,nx,h,ns,sub,14,lag)
    temp=out.with_suffix('.tmp.npz');np.savez_compressed(temp,t=t,y=y,lock=lock,div=div,extended=extend,lag=np.nan if lag is None else round(lag*320*sub)/(320*sub));temp.replace(out)
    return out.name
def tasks(doc,lock):
    jobs=[]
    for row in doc['rows']:
        c=tuple(row['case'])
        for name in NAMES:
            grids=['coarse','medium']
            if c[:3] in [(25,.4,40),(75,.1,10)]:grids.append('fine')
            jobs.extend([(c,name,g,None,lock) for g in grids])
        jobs.append((c,'return','medium',row['scores']['64']['split']['lag'],lock))
    return jobs
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='flows':
        (OUT/'flows').mkdir(parents=True,exist_ok=True);(OUT/'predicted').mkdir(exist_ok=True)
        with ProcessPoolExecutor(3) as p:list(p.map(make_flow,product([2.5],[10],[-4,4],[32,48])))
    elif mode=='freeze':freeze()
    elif mode=='direct':
        lock,doc=check();jobs=tasks(doc,lock);(OUT/'direct').mkdir(exist_ok=True);compile_kernel()
        with ProcessPoolExecutor(3) as p:
            fs=[p.submit(direct,j) for j in jobs]
            for i,f in enumerate(as_completed(fs),1):print(i,len(fs),f.result(),flush=True)
    else:raise ValueError(mode)

