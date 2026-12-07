"""Blind threshold stress test with unit-RMS mixtures chosen using only the reduced histories."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import sys,json
import numpy as np
from scipy.optimize import brentq
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';sys.path.insert(0,str(ROOT/'code'))
from study import predict,extrema,source,thermal_inputs,integrate,GRIDS,HORIZON,pathflow,D,sha
FRACTIONS=(-.03,-.005,.005,.03)
def rowid(r,i):return f'R{r:+d}_target{i}'
def freeze_one(r):
    c=(40,.30,25,r);t,y=predict(c,64);_,low=predict(c,32)
    angle=np.linspace(0,np.pi,257)
    def curve(z,a):return np.cos(a)*z[:,0]+np.sin(a)*z[:,1]
    def P(a):return extrema(t,curve(y,a))['ceiling']
    vals=np.array([P(x) for x in angle]);rows=[]
    for i,g in enumerate(FRACTIONS):
        target=.23*(1+g);hits=np.flatnonzero((vals[:-1]-target)*(vals[1:]-target)<=0)
        if len(hits):
            j=hits[0];a=brentq(lambda theta:P(theta)-target,angle[j],angle[j+1],xtol=1e-13)
        else:a=angle[np.argmin(abs(vals-target))]
        hi=curve(y,a);lo=curve(low,a);p=extrema(t,hi)['ceiling'];q=extrema(t,lo)['ceiling']
        guard=max(.001,2*abs(p-q));name=rowid(r,i);dest=OUT/'predicted'/(name+'.npz')
        np.savez_compressed(dest,t=t,hi=hi,lo=lo)
        rows.append(dict(id=name,R=r,target=target,achieved=bool(len(hits)),angle=a,P64=p,P32=q,guard=guard,decision=1 if p-guard>.23 else (-1 if p+guard<.23 else 0),file=dest.name,sha=sha(dest)))
    return rows
def freeze():
    assert not (OUT/'lock.json').exists() and not (OUT/'direct').exists();(OUT/'predicted').mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(2) as pool:rows=sum(list(pool.map(freeze_one,[-4,4])),[])
    files=[HERE/'protocol.md',Path(__file__),*sorted((ROOT/'code').glob('*.py')),ROOT/'code/thermal.cpp',*sorted((ROOT/'results/flows').glob('*.npz')),ROOT/'results/lock.json']
    doc=dict(rows=rows,files={str(p.relative_to(ROOT)):sha(p) for p in files});p=OUT/'lock.json'
    with p.open('x') as f:json.dump(doc,f,indent=2)
    (OUT/'lock.sha256').write_text(sha(p)+'  lock.json\n');print('FROZEN',sha(p),[(r['id'],round(r['P64'],6),r['decision'],r['achieved']) for r in rows],flush=True)
def check():
    p=OUT/'lock.json';v=sha(p);doc=json.loads(p.read_text());assert v==(OUT/'lock.sha256').read_text().split()[0]
    for name,h in doc['files'].items():assert sha(ROOT/name)==h
    for r in doc['rows']:assert sha(OUT/'predicted'/r['file'])==r['sha']
    return v,doc
def direct(job):
    row,grid,lock=job;nx,h,ns,sub=GRIDS[grid];path=OUT/'direct'/(row['id']+'_'+grid+'.npz')
    if path.exists():
        with np.load(path) as z:assert str(z['lock'])==lock
        return path.name
    amp=np.array([np.cos(row['angle']),np.sin(row['angle'])]);pat=source(nx)@amp
    assert abs(pat.mean())<1e-13 and abs(np.mean(pat**2)-1)<1e-12
    v,d=thermal_inputs(2.5,10,row['R'],.8,20,40/(10*25),nx,h,ns,'full',48,40,.3)
    v[6].reshape(round(2.5*h),h+ns,nx)[:,0,:]=pat/(.8*.30/ns)
    t,y=integrate(v,2.5,nx,h,ns,sub,HORIZON);tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,t=t,y=y,lock=lock,div=d);tmp.replace(path);return path.name
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='direct':
        v,doc=check();(OUT/'direct').mkdir(exist_ok=True);jobs=[(r,g,v) for r in doc['rows'] for g in ['medium','fine']]
        with ProcessPoolExecutor(2) as p:
            for i,f in enumerate(as_completed([p.submit(direct,j) for j in jobs]),1):print(i,len(jobs),f.result(),flush=True)
    else:raise ValueError(sys.argv[1])
