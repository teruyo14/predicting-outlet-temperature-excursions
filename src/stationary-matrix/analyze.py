"""Rebuild production tables and calculate Appendix E diagnostics from the recorded 3-D histories.
Run: python analyze.py <notebook> <extracted GPU result directory> <output directory> <material-transfer code directory>
"""
import argparse,base64,csv,hashlib,io,itertools,json,sys,zipfile
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from collections import Counter

def read(path):
    with path.open() as f:return list(csv.DictReader(f))
def dump(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def parsed(x):
    if x in ('True','False'):return x=='True'
    if x=='':return None
    try:return float(x)
    except ValueError:return x
def same(x,y):
    if x is None or y is None:return x==y
    if isinstance(x,(bool,str)) or isinstance(y,(bool,str)):return x==y
    return np.isclose(x,y,rtol=2e-7,atol=2e-9,equal_nan=True)
def compare(row,other):
    for k,y in other.items():
        if not same(parsed(row[k]),y):raise ValueError((k,row[k],y,row))
def independent_peak(g,q):
    # All breakpoints on either time axis, including the two constant ends.
    t=np.arange(len(g)); knots=np.unique(np.r_[t,t+q])
    return float(np.max(abs(np.interp(knots,t,g)-np.interp(knots-q,t,g))))
def uid(r):
    return (int(r['nx']),int(r['R']),float(r['c']),int(r['k']),float(r['split']),int(r['sub']))
def audit_task(params):
    file,coderoot,case,widths,direct=params
    sys.path.insert(0,str(coderoot))
    from measure import measure
    from experiment import DT,D,GRIDS
    with np.load(file,allow_pickle=False) as z:
        g=z['g'];dt=float(z['dt']);assert g.shape==(1921,) and np.isfinite(g).all() and g[0]==0 and dt==DT
        id=uid(case);nx,r,c,k,f,sub=id
        assert tuple(z['grid'])==GRIDS[nx] and (float(z['R']),float(z['c']),float(z['k']),float(z['split']),int(z['sub']))==(r,c,k,f,sub)
        h,ws=measure(g,dt);compare(case,h)
        assert len(ws)==len(widths)==7
        worst=0.
        for old,new in zip(sorted(widths,key=lambda x:float(x['margin'])),ws):
            compare(old,new);level=np.ptp(g)*(1-new['margin'])
            for edge in (new['left'],new['right']):
                if np.isfinite(edge):worst=max(worst,abs(independent_peak(g,edge/dt)-level))
        expected=2 if nx==192 and sub==2 and c==.9 and (k,f) in ((5,.25),(40,.75)) else 0
        assert len(direct)==expected and ('direct' in z)==bool(expected)
        if expected:
            assert z['direct'].shape==(2,1921) and len(z['lags'])==2
            for lag,y in zip(z['lags'],z['direct']):
                target=D*(g-np.interp(np.arange(len(g))-lag,np.arange(len(g)),g))
                rec=next(a for a in direct if np.isclose(float(a['lag']),lag*dt))
                err=float(np.max(abs(target-y)))
                assert np.isfinite(y).all() and abs(err-float(rec['maxerr']))<3e-15
                assert np.isclose(abs(y).max(),float(rec['peak']),rtol=1e-12)
        return worst
def extract_fingerprint(book):
    import ast
    cells=json.loads(book.read_text())['cells']
    source=next(''.join(c['source']) for c in cells if c['cell_type']=='code' and 'base64.b64decode' in ''.join(c['source']))
    vals=[n.value for n in ast.walk(ast.parse(source)) if isinstance(n,ast.Constant) and isinstance(n.value,str)]
    blob=base64.b64decode(max(vals,key=len)); sig=hashlib.sha256()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for name in sorted(z.namelist()):
            if Path(name).suffix in ('.py','.cpp','.cu','.npz'):sig.update(name.encode());sig.update(z.read(name))
    return sig.hexdigest()
def main():
    ap=argparse.ArgumentParser()
    for key in ('notebook','archive','out','code'):ap.add_argument(key,type=Path)
    ap.add_argument('--workers',type=int,default=3)
    a=ap.parse_args();a.out.mkdir(exist_ok=True,parents=True);sys.path.insert(0,str(a.code.resolve()))
    from experiment import case_path,D
    from predict import score
    from gpu_study import configuration
    study=json.loads((a.archive/'study.json').read_text())
    assert study['finalized'] and extract_fingerprint(a.notebook)==study['source_sha256']
    cases=read(a.archive/'cases.csv');widths=read(a.archive/'widths.csv');direct=read(a.archive/'direct.csv')
    cs={uid(r):r for r in cases};expected={(*c,2) for c in configuration()}
    expected|={(nx,r,c,k,f,4) for nx,r,c,k,f,sub in expected if nx==192 and c==.9 and (k,f) in ((5,.25),(40,.75))}
    assert set(cs)==expected and len(cases)==366 and len(widths)==2562 and len(direct)==12
    folder=a.archive/'results';paths={key:case_path(folder,*key) for key in expected}
    assert set(paths.values())==set(folder.glob('*.npz'))
    tasks=[(paths[k],a.code.resolve(),r,[x for x in widths if uid(x)==k],[x for x in direct if uid(x)==k]) for k,r in cs.items()]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:root_error=max(pool.map(audit_task,tasks))
    assert root_error<1e-8
    def gr(k):
        with np.load(paths[k],allow_pickle=False) as z:return z['g'],float(z['dt'])
    per=[];reg=[];pred=read(a.archive/'gpu_predictions.csv'); assert len(pred)==366
    for idx,x in cs.items():
        nx,r,c,k,f,sub=idx
        if nx!=192 or sub!=2:continue
        g,dt=gr(idx);amp=D*np.ptp(g);floor=D*np.max(abs(g));eta=1-floor/amp
        getclass=lambda m,s:'persistent' if s>.23 else 'finite' if m>.23 else 'within'
        l=cs[(128,r,c,k,f,2)]
        reg.append(dict(R=r,c=c,K=k,f=f,peak=amp,single_peak=floor,weak_fraction=eta,regime=getclass(amp,floor),
                        coarse_regime=getclass(float(l['peak']),float(l['single_peak']))))
        sources={'coarse_grid':gr((128,r,c,k,f,2))[0]}
        if (nx,r,c,k,f,4) in cs:sources['half_time_step']=gr((nx,r,c,k,f,4))[0]
        if k in (10,20):
            w=np.log(k/5)/np.log(8);l,h=[gr((192,r,c,kk,f,2))[0] for kk in (5,40)]
            ig=(1-w)*l+w*h;sources.update(log_interpolation=ig,nearest_endpoint=l if w<.5 else h)
            mixed=D*np.ptp(ig);linear=D*((1-w)*np.ptp(l)+w*np.ptp(h))
            per.append(dict(R=r,c=c,K=k,f=f,target=amp,prediction=mixed,endpoint_peak_chord=linear,
                            negative_bias=amp-mixed,mixing_deficit=linear-mixed,material_remainder=amp-linear))
        for method,guess in sources.items():
            row=next(z for z in pred if z['method']==method and (int(z['R']),float(z['c']),int(z['k']),float(z['split']))==(r,c,k,f))
            s=score(g,guess,dt);compare(row,s)
            assert abs(D*independent_peak(g,abs(int(guess.argmax())-int(guess.argmin())))-s['attained'])<1e-12
    ratios=[]
    for x in widths:
        idx=uid(x);nx,r,c,k,f,sub=idx
        if nx!=192 or sub!=2:continue
        eta=float(cs[idx]['opening_margin']);eps=float(x['margin']);ratios.append(dict(R=r,c=c,K=k,f=f,eps=eps,eta=eta,
            relative_level=eps/eta,bounded=x['bounded']=='True',ratio=float(x['ratio']),prediction=float(x['prediction']),abs_error=abs(float(x['error_percent']))))
    assert len(reg)==180 and len(per)==90 and len(ratios)==1260
    dump(a.out/'regimes.csv',reg);dump(a.out/'transfer_bias.csv',per);dump(a.out/'curvature.csv',ratios)
    result=dict(source_sha256=study['source_sha256'],step_histories=len(cs),direct_histories=len(direct),
       peak_and_width_root_max_abs_error=root_error,regimes=dict(Counter(r['regime'] for r in reg)),matched_classifications=sum(r['regime']==r['coarse_regime'] for r in reg),
       connected_late_agreements=sum((r['eps']>r['eta'])==(not r['bounded']) for r in ratios),strict_boundary_equalities=sum(np.isclose(r['eps'],r['eta'],atol=1e-12,rtol=0) for r in ratios),
       halfstep_tests=6,underestimates=sum(z['negative_bias']>0 for z in per),mixing_share=sum(z['mixing_deficit'] for z in per)/sum(z['negative_bias'] for z in per))
    (a.out/'audit.json').write_text(json.dumps(result,indent=2,default=lambda x:x.item())+'\n');print(result)
if __name__=='__main__':main()
