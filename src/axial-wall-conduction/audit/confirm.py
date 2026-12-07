"""Second prospective panel, testing rank before any reference temperatures at these settings."""
from pathlib import Path
import sys,json
from itertools import product
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
import wall_test as wt,reference,design,forecast
from design import sha,key
EXT=ROOT/'extension'; OUT=EXT/'results'
CASES=[(a,14,5,c,30,2.4/14,'rank_confirmation') for a,c in product([2.,4.],[.4,1.1])]
def setup():
    design.OUT=OUT
    wt.pathflow=design.pathflow
    reference.pathflow=design.pathflow
def make(args):setup();design.make_flow(args)
def predict(args):
    setup();case,s=args;t=None;ys={};res={}
    for rank in [32,64]:
        t,y=wt.predict(case,s,rank=rank)
        ys['rank'+str(rank)]=y['on']
        res[str(rank)]={n:forecast.extrema(t,y['on'][:,j]) for j,n in enumerate(wt.PATTERNS)}
    dest=OUT/'predicted'/(key(case)+f'_{s:+d}.npz');np.savez_compressed(dest,t=t,**ys)
    print(dest.name,flush=True)
    return dict(case=key(case),sign=s,file=dest.name,sha=sha(dest),predictions=res)
def freeze():
    assert not (OUT/'lock.json').exists() and not (OUT/'direct').exists()
    for n in ['flows','predicted']:(OUT/n).mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(3) as pool:list(pool.map(make,product([2.,4.],[14],[-5,5],[32,40])))
    with ProcessPoolExecutor(3) as pool:rows=list(pool.map(predict,product(CASES,[-1,1])))
    files=[*sorted((ROOT/'code').glob('*.py')),*sorted((ROOT/'code').glob('*.cpp')),Path(__file__),EXT/'protocol.md',*sorted((OUT/'flows').glob('*.npz'))]
    p=OUT/'lock.json'
    with p.open('x') as f:json.dump(dict(rows=rows,files={str(f.relative_to(ROOT)):sha(f) for f in files},parent=sha(ROOT/'results/prediction_lock.json')),f,indent=2)
    (OUT/'lock.sha256').write_text(sha(p)+'  lock.json\n');print('FROZEN',sha(p),flush=True)
def check():
    p=OUT/'lock.json';digest=sha(p);doc=json.loads(p.read_text())
    assert digest==(OUT/'lock.sha256').read_text().split()[0]
    assert doc['parent']==sha(ROOT/'results/prediction_lock.json')
    for x,h in doc['files'].items():assert sha(ROOT/x)==h,x
    for row in doc['rows']:assert sha(OUT/'predicted'/row['file'])==row['sha']
    return digest,doc
def solve(args):
    setup();c,s,n,g,lock=args
    reference.thermal_inputs=wt.inputs
    return reference.direct((c,s,n,g,None),lock,directory=OUT/'direct')
def direct():
    digest,_=check(); reference.compile_kernel();(OUT/'direct').mkdir(exist_ok=True)
    jobs=[(c,s,n,g,digest) for c,s,n in product(CASES,[-1,1],wt.PATTERNS)
          for g in (['coarse','medium','fine'] if n=='split' and (c[0],c[3]) in [(2.,.4),(4.,1.1)] else ['coarse','medium'])]
    with ProcessPoolExecutor(3) as pool:
        for i,f in enumerate(as_completed([pool.submit(solve,j) for j in jobs]),1):print(i,len(jobs),f.result(),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='direct':direct()
    else:raise ValueError(sys.argv[1])
