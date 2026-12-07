from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
import json, sys
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
import forecast, reference
from design import OUT, ROOT, key, pathflow, sha, make_flow

CASES=[(a,12,3,.6,k,.2,'withheld') for a,k in product([2.5,3.5],[10,40])]
PATTERNS=('split','threequarter')
def profile(nx,name):
    x=(np.arange(nx)+.5)/nx; f=.5 if name=='split' else .75
    j=round(f*nx)
    p=np.where(x<f,(2*x/f-1)/np.sqrt(f),-(2*(x-f)/(1-f)-1)/np.sqrt(1-f))
    for part in (p[:j],p[j:]):part/=np.sqrt(2*np.dot(part,part)/nx)
    assert abs(p.mean())<1e-13
    return p
def predict(case,sign,nx=128,dt=1/320,rank=32):
    a,re,r,c,k,alpha,_=case;h=32
    with np.load(pathflow(a,re,sign*r,h)) as f:
        speeds,L,b,w,K=forecast.basis(f['u'][0],f['v'],f['w'],c,k,alpha,h,rank,wall_matrix=True)
    adv=sparse.diags([-.5*np.ones(nx-2),np.r_[2.5,np.full(nx-2,2.)],np.r_[-2.,np.full(nx-1,-1.5)]],[-2,-1,0],format='csr')*nx
    lap=sparse.diags([np.ones(nx-1),np.r_[-1.,np.full(nx-2,-2.),-1.],np.ones(nx-1)],[-1,0,1],format='csr')*nx**2
    eye=sparse.eye(nx*rank,format='csc')
    M=sparse.kron(sparse.eye(nx),L,format='csc')+sparse.kron(adv,sparse.diags(speeds),format='csc')
    source=np.stack([np.outer(profile(nx,name),b).ravel() for name in PATTERNS],axis=-1)
    out={};t=np.arange(round(6/dt)+1)*dt
    for label,op in [('off',M),('on',M+sparse.kron(lap,K,format='csc'))]:
        plus=eye+dt/2*op
        factor=splu(eye-dt/2*op,permc_spec='NATURAL')
        state=np.zeros_like(source);y=np.zeros((len(t),2))
        for i in range(1,len(t)):
            state=factor.solve(plus@state+dt*source)
            y[i]=w@(1.5*state[-rank:]-.5*state[-2*rank:-rank])
        out[label]=y
    return t,out
def forecast_one(item):
    case,sign=item
    t,out=predict(case,sign)
    path=OUT/'predicted'/(key(case)+f'_{sign:+d}.npz')
    np.savez_compressed(path,t=t,**out)
    return dict(case=key(case),sign=sign,file=path.name,sha=sha(path),
        predictions={m:{n:forecast.extrema(t,y[:,j]) for j,n in enumerate(PATTERNS)} for m,y in out.items()})
def freeze():
    assert not (OUT/'direct').exists() and not (OUT/'prediction_lock.json').exists()
    items=list(product(CASES,[-1,1]))
    with ProcessPoolExecutor(3) as workers: rows=list(workers.map(forecast_one,items))
    files=sorted((ROOT/'code').glob('*.py'))+sorted((ROOT/'code').glob('*.cpp'))+[ROOT/'protocol.md']+sorted((OUT/'flows').glob('*.npz'))
    f=OUT/'prediction_lock.json'
    with f.open('x') as sink:json.dump(dict(rows=rows,files={str(p.relative_to(ROOT)):sha(p) for p in files}),sink,indent=2)
    (OUT/'prediction_lock.sha256').write_text(sha(f)+'  prediction_lock.json\n')
    print('FROZEN',sha(f),flush=True)
def inputs(a,re,r,c,k,alpha,nx,h,ns,name,hm=40):
    arrays,div=BASE_INPUTS(a,re,r,c,k,alpha,nx,h,ns,'split',hm)
    arrays[6].reshape(round(a*h),h+ns,nx)[:,0,:]=profile(nx,name)/(c*.2/ns)
    return arrays,div
BASE_INPUTS=reference.thermal_inputs
def one_direct(args):
    case,sign,name,grid,lock=args
    reference.thermal_inputs=inputs
    return reference.direct((case,sign,name,grid,None),lock)
def verify():
    lock,_=reference.check();(OUT/'direct').mkdir(exist_ok=True);reference.compile_kernel()
    jobs=[(c,s,n,g,lock) for c,s,n in product(CASES,[-1,1],PATTERNS)
          for g in (('coarse','medium','fine') if ((c[0],c[4]) in [(2.5,10),(3.5,40)] and n=='threequarter') else ('coarse','medium'))]
    with ProcessPoolExecutor(3) as pool:
        fs=[pool.submit(one_direct,j) for j in jobs]
        for i,f in enumerate(as_completed(fs),1):print(i,len(fs),f.result(),flush=True)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='flows':
        with ProcessPoolExecutor(3) as p:list(p.map(make_flow,product([2.5,3.5],[12],[-3,3],[32,40])))
    elif mode=='freeze':freeze()
    elif mode=='direct':verify()
    else:raise ValueError(mode)

