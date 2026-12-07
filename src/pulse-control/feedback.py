from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,ctypes as ct,csv,hashlib,json,os,subprocess,sys
import numpy as np
from scipy.linalg import toeplitz
ROOT=Path(__file__).resolve().parents[1];INP=ROOT/'inputs';OUT=ROOT/'results'
sys.path.insert(0,str(INP))
import thermofa,delay_audit
R=(-4,-2.5,2.5,4);RATES=(.12,.38);TEST=(727100,929100)
DESIGNS={'I10':(0,10,32),'D10':(2,10,30),'D12':(2,12,30)}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def batch(seed,n,nflows):
    rng=np.random.default_rng(seed);ids=rng.choice(nflows,n);rate=rng.choice(RATES,n)
    changes=rng.random((n,32))<rate[:,None];changes[:,0]=True
    val=rng.choice([-1,1],(n,32))*rng.uniform(.5,1.45,(n,32))
    d=np.zeros((n,52));d[:,:32]=np.take_along_axis(val,np.maximum.accumulate(changes*np.arange(32),axis=1),axis=1)
    return ids.astype(np.int32),d,rng.normal(0,.018,(n,32))
def matrices(h,n):
    return toeplitz(h[:n],np.r_[h[0],np.zeros(9)])
def rows(bank,n):
    result=[]
    for d,u in bank:
        M=matrices(u,n);v=-np.linalg.solve(M.T@M+.04*np.eye(10),M.T)[0]
        past=np.array([[sum(v[i]*h[i+1+r] for i in range(n) if i+1+r<52) for r in range(52)] for h in [d,u]])
        f=sum(v[i]*(d[:i+1]@(.75**np.arange(i,-1,-1))) for i in range(n))
        result.append(np.r_[d,u,f,past[0,:51],past[1],v@(.75**np.arange(n))])
        if n==10:assert np.max(abs(result[-1]-thermofa.forecast_row(np.stack([d,u]))))<2e-13
    return np.array(result)
def bank():return np.load(INP/'bank.npz')['impulses']
def validation():
    out=[]
    for r in [-2.5,0,2.5]:
        with np.load(INP/f'ports_R{r:g}_c0.6.npz') as z:
            y=z['g'];out.append(np.diff([np.interp(np.arange(53)*.2,np.arange(len(y))*float(z['clock']),c,right=0) for c in y.T],axis=1)/.15)
    return np.array(out)
def library():
    src=ROOT/'code/control.cpp';lib=OUT/('control-'+sha(src)[:12]+'.so')
    if not lib.exists():
        tmp=lib.with_suffix(f'.{os.getpid()}.so');subprocess.run(['c++','-O3','-std=c++17','-shared','-fPIC',str(src),'-o',str(tmp)],check=True);tmp.replace(lib)
    ptr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');fn=ct.CDLL(str(lib)).sequential
    fn.argtypes=[ct.c_int,ct.c_int,ct.c_double,np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')]+[ptr]*10;fn.restype=None
    return fn
def replay(fn,ctx,plant,model,cut,gain,details=False):
    ids,d,noise=ctx;n=len(d);Y=np.zeros((n,52));cost=np.empty_like(Y);act=np.zeros((n,32));X=np.zeros((n,32,2))
    fn(n,cut,8.,ids,np.ascontiguousarray(plant),model,d,noise,np.zeros_like(act),np.tile(gain,(n,1)),X,act,Y,cost)
    return (Y,act,X) if details else cost.sum(1)/32
def fit(arg):
    design,seed,radius=arg;lag,n,cut=DESIGNS[design];fn=library()
    plant=delay_audit.delayed(bank(),lag);model=rows(plant,n);vp=delay_audit.delayed(validation(),lag)
    val=batch(67003,192,3);ctx=[batch(710000+seed*100+k,16,6) for k in range(48)]
    def valid(w):return replay(fn,val,vp,model,cut,w).mean()
    def ev(b,w):return [replay(fn,b,plant,model,cut,v).mean() for v in w]
    w,h,_=thermofa.fit_radius(ctx,radius,ev,valid)
    return dict(design=design,seed=seed,radius=radius,theta=w.tolist(),validation=valid(w),checkpoint=min(h,key=lambda x:x[1])[0])
def train():
    assert not (OUT/'test_costs.npz').exists() and not (OUT/'gain_lock.json').exists()
    library()
    with ProcessPoolExecutor(5) as p:fits=list(p.map(fit,[(d,s,r) for d in DESIGNS for s in range(5) for r in (.06,.14)]))
    selected={}
    for d in DESIGNS:
        radius=min((.06,.14),key=lambda r:np.mean([x['validation'] for x in fits if x['design']==d and x['radius']==r]))
        selected[d]=[v['theta'] for v in fits if v['design']==d and v['radius']==radius]
    f=OUT/'gain_lock.json'
    files=[ROOT/'protocol.md',Path(__file__).resolve(),ROOT/'code/control.cpp',*sorted(INP.glob('ports*.npz')),INP/'bank.npz',INP/'delay_audit.py',INP/'thermofa.py']
    with f.open('x') as v:json.dump(dict(fits=fits,selected=selected,files={str(p.relative_to(ROOT)):sha(p) for p in files}),v,indent=2)
    (OUT/'gain_lock.sha256').write_text(sha(f)+'  gain_lock.json\n');print('fit',len(fits),sha(f),flush=True)
def lock():
    f=OUT/'gain_lock.json';assert sha(f)==(OUT/'gain_lock.sha256').read_text().split()[0];doc=json.loads(f.read_text())
    assert all(sha(ROOT/k)==v for k,v in doc['files'].items());return doc
def evaluate(job):
    kind,rot=job;g=lock()['selected'];fn=library()
    with np.load(INP/'plant_impulses.npz') as f:plant=f[kind+str(rot)][None]
    modes=[('I10','I10'),('D10','I10'),('D12','I10'),('D10','D10'),('D12','D12')]
    arr=np.empty((5,5,2,2,320));legacy=[]
    for q,(design,fitname) in enumerate(modes):
        lag,n,cut=DESIGNS[design];model=rows(delay_audit.delayed(bank(),lag),n);p=delay_audit.delayed(plant,lag)
        for i,rate in enumerate(RATES):
            seeds=list(TEST)+([9120] if kind=='DC' and q in (0,1) else [])
            for j,seed in enumerate(seeds):
                d,e=delay_audit.contexts(seed+round(100*rate),320,rate);ctx=(np.zeros(320,dtype=np.int32),d,e)
                gains=g[fitname] if j<2 else json.loads((INP/'weights.json').read_text())['trust']
                vals=np.array([replay(fn,ctx,p,model,cut,w) for w in gains])
                if j<2:arr[q,:,i,j]=vals
                else:legacy.append([q,vals.mean()])
    return kind,rot,arr,legacy
def test():
    lock();jobs=[(k,r) for k in ['DC','RC'] for r in R]
    with ProcessPoolExecutor(5) as p:entries=list(p.map(evaluate,jobs))
    scores={k:np.array([v for s,r,v,l in entries if s==k]) for k in ['DC','RC']}
    np.savez_compressed(OUT/'test_costs.npz',**scores)
    legacy=[np.mean([v for k,r,a,l in entries for m,v in l if k=='DC' and m==i]) for i in (0,1)]
    assert max(abs(np.array(legacy)-[.18651,.19699]))<6e-6,legacy
    report=dict(legacy=legacy);tab=[]
    contrasts={'zero_shot_truncated':(1,0),'extend_only':(2,1),'refit_D10':(3,1),'refit_D12':(4,2),'matched_refit':(4,0),'extend_after_refit':(4,3)}
    for scheme,A in scores.items():
        means=A.mean((0,2,3,4,5));dr={}
        for k,(i,j) in contrasts.items():
            # Average fixed rotations. Resample gain pairs jointly and within-stratum history IDs once for all seeds.
            E=(A[:,i]-A[:,j]).mean(0);rng=np.random.default_rng(712311);bs=[]
            for _ in range(25):
                s=rng.integers(5,size=(160,5));e=E[s].mean(1);history=rng.integers(320,size=(160,2,2,320))
                bs.extend(np.take_along_axis(e,history,axis=-1).mean((1,2,3)))
            dr[k]=[float(E.mean()),*np.quantile(bs,[.025,.975]).tolist()]
        report[scheme]=dict(J=means.tolist(),contrasts=dr)
        for ri,r in enumerate(R):
            for q in range(5):
                for i,rate in enumerate(RATES):
                    for j,seed in enumerate(TEST):tab.append((scheme,r,q,rate,seed,A[ri,q,:,i,j].mean()))
    with (OUT/'test_cells.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['scheme','rotation','policy_index','hazard','test_seed','mean_loss']);w.writerows(tab)
    (OUT/'feedback.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':
    OUT.mkdir(exist_ok=True);{'train':train,'test':test}[sys.argv[1]]()
