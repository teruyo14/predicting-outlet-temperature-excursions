import json,sys,hashlib
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from flow import ROOT,job,filename
from predict import features,sha
from direct import run, check_lock, compile_kernel, LEVELS
W=[1.25,2.5,8.]
def freeze():
    d=ROOT/'results';p=d/'prediction_lock.json'
    if p.exists() or (d/'heat').exists(): raise RuntimeError('Use fresh replication directory.')
    parent=ROOT.parent/'results/prediction_lock.json'
    assert sha(parent)=='fb57fa77c390dc80247da426f22793654c22a6adb627b58bee0aedb7c9e932ec'
    spec=json.loads(parent.read_text());train=spec['rows'][:2]
    rb=np.mean([.5/x['bulk'] for x in train]); mt=np.mean(list(spec['reference'].values()))
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(job,[(a,r,32) for a in W for r in [-4,0,4]]))
        rows=list(pool.map(features,[(a,r) for a in W for r in [-4,4]]))
    for x in rows:
        b=.5/x['bulk'];x['primary']=b+spec['intercept']+spec['slope']*x['mfpt']
        x['secondary']=spec['clock_offset']+x['clock'];x['equal']=mt+b-rb
        x['carry']=spec['reference'][str(x['R'])]+b-rb
    doc=dict(parent=sha(parent),rows=rows,scripts={f.name:sha(f) for f in (ROOT/'study').iterdir() if f.is_file()},
        fields={filename(x['A'],x['R'],32).name:sha(filename(x['A'],x['R'],32)) for x in rows})
    with p.open('x') as f:json.dump(doc,f,indent=2);f.write('\n')
    (d/'prediction_lock.sha256').write_text(sha(p)+'  prediction_lock.json\n')
    print(sha(p),flush=True)
    for x,y in zip(rows[::2],rows[1::2]):print(x['A'],y['primary']-x['primary'],y['secondary']-x['secondary'],flush=True)
    with ProcessPoolExecutor(2) as pool:list(pool.map(job,[(a,r,48) for a in W for r in [-4,4]]))
def evaluate():
    check_lock();(ROOT/'results/heat').mkdir(exist_ok=True);compile_kernel()
    cases=[(a,r,r,l) for l in LEVELS for a in W for r in [-4,4]]
    with ProcessPoolExecutor(2) as pool:
        for i,f in enumerate(as_completed([pool.submit(run,c) for c in cases]),1):print(f'{i}/{len(cases)}',f.result(),flush=True)
if __name__=='__main__': {'freeze':freeze,'evaluate':evaluate}[sys.argv[1]]()
