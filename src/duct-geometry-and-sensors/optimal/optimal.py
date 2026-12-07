"""Thermal-response diameter in the two-dimensional orthonormal heater space."""
from pathlib import Path
import sys,json,ctypes as ct,csv
from concurrent.futures import ProcessPoolExecutor,as_completed
from itertools import product
import numpy as np
from scipy.spatial import ConvexHull
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';sys.path[:0]=[str(ROOT/'code'),str(ROOT/'near')]
from study import predict,sha,D,HORIZON,thermal_inputs,integrate,GRIDS,source
import stress
def geometry(t,y):
    # Sample histories are linearly interpolated; the convex hull of all segments is the hull of their knots.
    ix=ConvexHull(y).vertices;i,j=np.triu_indices(len(ix),1);i,j=ix[i],ix[j]
    v=y[j]-y[i];rad=np.linalg.norm(v,axis=1);k=int(np.argmax(rad));a=v[k]/rad[k]
    if a[0]<0:a=-a
    P=D*rad[k];level=.23
    mask=D*rad>level;ctr=np.arctan2(v[mask,1],v[mask,0])%np.pi
    half=np.arccos(level/(D*rad[mask]));l=ctr-half;u=ctr+half
    pieces=np.vstack([np.c_[np.maximum(l,0),np.minimum(u,np.pi)],np.c_[l[l<0]+np.pi,np.full(np.sum(l<0),np.pi)],np.c_[np.zeros(np.sum(u>np.pi)),u[u>np.pi]-np.pi]])
    bounds=[]
    for low,high in pieces[np.argsort(pieces[:,0])]:
        if bounds and low<bounds[-1][1]+1e-14:bounds[-1][1]=max(bounds[-1][1],high)
        else:bounds.append([low,high])
    for ab in bounds:
        for x in ab:
            if x>1e-10 and x<np.pi-1e-10:assert abs(D*np.ptp(y@np.array([np.cos(x),np.sin(x)]))-level)<5e-12
    best_pure=D*np.ptp(y,axis=0).max()
    return dict(P=P,pure=best_pure,gain=P/best_pure,weights=a.tolist(),lag=abs(t[i[k]]-t[j[k]]),angle_deg=np.rad2deg(np.arctan2(a[1],a[0])),exceed_intervals_rad=bounds)
def freeze():
    assert not (OUT/'lock.json').exists() and not (OUT/'direct').exists()
    (OUT/'predicted').mkdir(parents=True,exist_ok=True);rows=[]
    _,near=stress.check()
    for r in [-4,4]:
        t,y=predict((40,.30,25,r),64);p=OUT/'predicted'/f'R{r:+d}.npz';np.savez_compressed(p,t=t,y=y)
        for other in [v for v in near['rows'] if v['R']==r]:
            with np.load(stress.OUT/'predicted'/other['file']) as f:assert np.max(abs(y@np.array([np.cos(other['angle']),np.sin(other['angle'])])-f['hi']))<1e-12
        rows.append(dict(R=r,file=p.name,sha=sha(p),**geometry(t,y)))
    fs=[HERE/'protocol.md',Path(__file__),ROOT/'near/results/lock.json',*sorted((ROOT/'code').glob('*.py')),ROOT/'code/thermal.cpp',*sorted((ROOT/'results/flows').glob('*.npz'))]
    f=OUT/'lock.json'
    with f.open('x') as out:json.dump(dict(rows=rows,files={str(p.relative_to(ROOT)):sha(p) for p in fs}),out,indent=2)
    (OUT/'lock.sha256').write_text(sha(f)+'  lock.json\n');print('FROZEN',sha(f),rows,flush=True)
def check():
    p=OUT/'lock.json';d=json.loads(p.read_text());lock=sha(p);assert lock==(OUT/'lock.sha256').read_text().split()[0]
    for k,h in d['files'].items():assert sha(ROOT/k)==h
    for r in d['rows']:assert sha(OUT/'predicted'/r['file'])==r['sha']
    return lock,d
def direct(job):
    row,name,g,lock=job;r=row['R'];nx,h,ns,sub=GRIDS[g];p=OUT/'direct'/f'R{r:+d}_{name}_{g}.npz'
    if p.exists():
        with np.load(p) as z:assert str(z['lock'])==lock
        return p.name
    v,div=thermal_inputs(2.5,10,r,.8,20,.16,nx,h,ns,'full' if name=='full' else 'split',48,40,.3)
    lag=None
    if name=='optimal':
        pat=source(nx)@np.array(row['weights']);assert abs(np.mean(pat**2)-1)<1e-12
        v[6].reshape(round(2.5*h),h+ns,nx)[:,0,:]=pat/(.8*.3/ns);lag=row['lag']
    t,y=integrate(v,2.5,nx,h,ns,sub,HORIZON,lag)
    tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,t=t,y=y,lag=np.nan if lag is None else lag,lock=lock);tmp.replace(p);return p.name
def angdiff(arcs1,arcs2):
    edges=sorted({0.,np.pi,*[x for q in arcs1+arcs2 for x in q]})
    def inside(x,arcs):return any(l<x<h for l,h in arcs)
    return sum((b-a) for a,b in zip(edges,edges[1:]) if inside((a+b)/2,arcs1)!=inside((a+b)/2,arcs2))
def score():
    lock,doc=check();_,near=stress.check();rows=[]
    def read(r,name,g):
        with np.load(OUT/'direct'/f'R{r:+d}_{name}_{g}.npz') as z:
            assert str(z['lock'])==lock
            return z['t'],z['y']
    for row in doc['rows']:
        r=row['R'];x={}
        for g in ['medium','fine']:
            t,f=read(r,'full',g);_,s=read(r,'split',g);v=np.stack([f,s],axis=1);x[g]=geometry(t,v)
            errors=[]
            for a in near['rows']:
                if a['R']!=r:continue
                with np.load(stress.OUT/'direct'/(a['id']+'_'+g+'.npz')) as z:
                    errors.append(np.max(abs(z['y']-v@np.array([np.cos(a['angle']),np.sin(a['angle'])]))))
            x[g]['independent_mixture_max_error']=max(errors)
        _,y=read(r,'optimal','fine');actual=D*max(abs(y));fine=x['fine'];arc=fine['exceed_intervals_rad'];x.update(R=r,model=row,applied_P=actual,attainment=actual/fine['P'],shape_advantage=actual/fine['pure'],sector_disagreement_fraction=angdiff(row['exceed_intervals_rad'],arc)/np.pi,grid_sector_disagreement_fraction=angdiff(x['medium']['exceed_intervals_rad'],arc)/np.pi)
        rows.append(x)
    (OUT/'score.json').write_text(json.dumps(rows,indent=2));print(json.dumps([{k:z[k] for k in ['R','applied_P','attainment','shape_advantage','sector_disagreement_fraction','grid_sector_disagreement_fraction']} for z in rows],indent=2))
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='direct':
        v,d=check();jobs=[(r,n,g,v) for r in d['rows'] for n in ['full','split','optimal'] for g in (['fine'] if n=='optimal' else ['medium','fine'])]
        (OUT/'direct').mkdir(exist_ok=True)
        with ProcessPoolExecutor(2) as pool:
            for i,f in enumerate(as_completed([pool.submit(direct,j) for j in jobs]),1):print(i,len(jobs),f.result(),flush=True)
    elif sys.argv[1]=='score':score()
    else:raise ValueError(sys.argv[1])
