from pathlib import Path
from itertools import product
from concurrent.futures import ProcessPoolExecutor,as_completed
import sys, json, os, subprocess, ctypes as ct
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;sys.path.insert(0,str(ROOT/'code'));OUT=HERE/'results'
from design import sha,pathflow
from study import key,GRIDS,HORIZON,extrema
from reference import thermal_inputs
from basis import outlet_weights,span_flux
from project import predict
CASES=[(l,d,p,r) for (l,d,p),r in product([(40,.15,15),(70,.30,30)],[-4,4])]
LOADS=('even','odd','mixed')
def project_one(c):
    t,y=predict(c,0);_,z=predict(c,1)
    f=OUT/'predicted'/(key(c)+'.npz');np.savez_compressed(f,t=t,even=y,odd=z)
    return dict(case=c,file=f.name,sha=sha(f),even=extrema(t,y),odd=extrema(t,z),
          local_left=extrema(t,(y+z)/np.sqrt(2)),local_right=extrema(t,(y-z)/np.sqrt(2)))
def freeze():
    assert not (OUT/'lock.json').exists() and not (OUT/'direct').exists()
    (OUT/'predicted').mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(2) as pool:rows=list(pool.map(project_one,CASES))
    fs=[*sorted(HERE.glob('*.py')),*sorted(HERE.glob('*.cpp')),HERE/'protocol.md',*sorted((ROOT/'code').glob('*.py')),*sorted((ROOT/'results/flows').glob('*.npz')),ROOT/'results/lock.json']
    doc=dict(rows=rows,files={str(p.relative_to(ROOT)):sha(p) for p in fs});f=OUT/'lock.json'
    with f.open('x') as out:json.dump(doc,out,indent=2)
    (OUT/'lock.sha256').write_text(sha(f)+'  lock.json\n');print('FROZEN',sha(f),flush=True)
def check():
    f=OUT/'lock.json';lock=sha(f);assert lock==(OUT/'lock.sha256').read_text().split()[0]
    doc=json.loads(f.read_text())
    for p,d in doc['files'].items():assert sha(ROOT/p)==d,p
    for row in doc['rows']:assert sha(OUT/'predicted'/row['file'])==row['sha']
    return lock,doc
def compile():
    src=HERE/'thermal_ports.cpp';lib=OUT/('ports-'+sha(src)[:10]+'.so')
    if not lib.exists():
        tmp=lib.with_suffix('.'+str(os.getpid())+'.so');subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-fPIC','-shared',str(src),'-o',str(tmp)],check=True);tmp.replace(lib)
    return lib
def direct(item):
    c,load,grid,lock=item;length,depth,pr,r=c;nx,h,ns,sub=GRIDS[grid];nz=round(2.5*h)
    p=OUT/'direct'/(key(c)+'_'+load+'_'+grid+'.npz')
    if p.exists():
        with np.load(p) as z:assert str(z['lock'])==lock
        return p.name
    arrays,div=thermal_inputs(2.5,10,r,.8,20,length/(10*pr),nx,h,ns,'split',48,length,depth)
    span=span_flux(nz,1)
    if load=='mixed':span=(1+span)/np.sqrt(2)
    elif load=='even':span=np.ones(nz)
    source=arrays[6].reshape(nz,h+ns,nx);source[:,0,:]*=span[:,None]
    U=arrays[7].reshape(nz,h+ns);beta=U[:nz//2].sum()/U.sum();dw=outlet_weights(U,1).ravel()
    n=320*HORIZON;cmd=np.ones(n*sub);y=np.zeros(n+1);d=y.copy();ptr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');fn=ct.CDLL(str(compile())).response
    fn.argtypes=[ct.c_int]*6+[ct.c_double]+[ptr]*12;fn.restype=None
    fn(nx,nz,h+ns,n,sub,2,1/(320*sub),*arrays,cmd,y,dw,d)
    assert np.isfinite(y).all() and np.isfinite(d).all()
    temp=p.with_suffix('.tmp.npz');np.savez_compressed(temp,t=np.arange(n+1)/320,bulk=y,difference=d,left=y+2*(1-beta)*d,right=y-2*beta*d,beta=beta,div=div,lock=lock);temp.replace(p)
    return p.name
def tasks(doc,lock):
    return [(tuple(row['case']),name,g,lock) for row in doc['rows'] for name in LOADS for g in (['coarse','medium','fine'] if name=='odd' and row['case'][0]==40 else ['coarse','medium'])]
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='direct':
        lock,doc=check();(OUT/'direct').mkdir(exist_ok=True);compile();jobs=tasks(doc,lock)
        with ProcessPoolExecutor(2) as pool:
            for i,f in enumerate(as_completed([pool.submit(direct,j) for j in jobs]),1):print(i,len(jobs),f.result(),flush=True)
    else:raise ValueError(sys.argv[1])
