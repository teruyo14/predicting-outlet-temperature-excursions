"""TherMoFA's two-coefficient eight-rollout search on a signed two-heater duct model."""
from pathlib import Path
import csv,ctypes,json,os,sys,tempfile,subprocess
from hashlib import sha256
import numpy as np
from pulse import HERE,OUT
sys.path.insert(0,str(HERE.parent/'rl50'))
import experiment as ex
from score import physical_peaks
A=ex.A;T=ex.T
def compile_solver():
    src=HERE/'two_gain.cpp';out=Path(tempfile.gettempdir())/('thermal_two_'+sha256(src.read_bytes()).hexdigest()[:14]+'.so')
    if not out.exists():
        tmp=Path(str(out)+str(os.getpid()));subprocess.run(['c++','-std=c++17','-O3','-shared','-fPIC',str(src),'-o',str(tmp)],check=True);tmp.replace(out)
    fn=ctypes.CDLL(str(out)).sequential;p=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    fn.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_double,np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')]+[p]*10
    fn.restype=None;return fn
FN=compile_solver()
def tables():
    rows=[]
    for key in ex.TRAIN+[ex.NOM]:
        k=ex.kernel(key);table,w=ex.design(k,k,ex.PRED_HAZARD)
        d=table[2*T:2*T+ex.F*T].reshape(ex.F,T)
        u=table[2*T+ex.F*T:2*T+2*ex.F*T].reshape(ex.F,T)
        rows.append(np.r_[k.ravel(),w[:ex.H]@d[:ex.H],w[:ex.H]@u[:ex.H], w[:ex.H]@(.75**np.arange(ex.H))])
    return np.ascontiguousarray([ex.kernel(k) for k in ex.ALL]),np.ascontiguousarray(rows)
PLANT,MODELS=tables()
def roll(b,w,noise=None,mode=0,plant=PLANT):
    ids,q,z=b;n=len(ids)
    if noise is None:noise=np.zeros((n,A))
    if np.asarray(w).ndim==1:w=np.tile(w,(n,1))
    X=np.empty((n,A,2));u=np.empty((n,A));y=np.empty((n,T));loss=np.empty_like(y)
    FN(n,mode,ex.RISK_WEIGHT,ids,plant,MODELS,q,z,np.ascontiguousarray(noise),np.ascontiguousarray(w),X,u,y,loss)
    return X,u,y,loss
def val(w,b):return roll(b,w)[3].sum(1).mean()/A
RUNDIR=OUT/ex.TASK;RUNDIR.mkdir(exist_ok=True)
def train(method,s,par):
    dst=RUNDIR/f'{method}_{s}_{par:g}.json'
    if dst.exists():return
    vbat=ex.batch(np.random.default_rng(67003),192,ex.keys(ex.VAL));w=np.ones(2);weights=[]
    options=[(0,val(w,vbat),list(w))];m=np.zeros(2);v=m.copy();tick=0
    if method=='grid':
        points=np.linspace(.55,1.45,8);grid=np.array([[a,b] for a in points for b in points])
        bg=ex.batch(np.random.default_rng(4521+s),96,ex.keys(ex.TRAIN))
        cost=np.array([val(g,bg) for g in grid]);w=grid[cost.argmin()]
        options.append((48,val(w,vbat),list(w)))
    else:
        radius_pts=np.linspace(-1,1,17)
        probe=np.array([[a,b] for a in radius_pts for b in radius_pts if a*a+b*b<=1])
        directions=np.array([(1,0),(0,1),(1/np.sqrt(2),1/np.sqrt(2))])
        seven=np.vstack([np.zeros(2),directions,-directions])
        for k in range(48):
            rng=np.random.default_rng(510000+s*1000+k)
            batch=ex.batch(rng,128,ex.keys(ex.TRAIN),group=8)
            if method=='trust':
                # For a bounded stencil choose an interior center so all six probes span two dimensions.
                center=w.clip(.55+par,1.45-par)
                z=center+par*seven
                actions=np.tile(np.vstack([z,center]),(16,1))
                first=np.arange(128).reshape(16,8)[:,:7].ravel();bb=tuple(np.ascontiguousarray(a[first]) for a in batch)
                F=roll(bb,actions[first])[3].sum(1).reshape(16,7).mean(0)/A
                slope=(F[1:4]-F[4:7])*.5;curv=F[1:4]+F[4:7]-2*F[0]
                cross=curv[2]-.5*(curv[0]+curv[1])
                model=probe@slope[:2]+.5*(probe**2)@curv[:2]+cross*probe[:,0]*probe[:,1]
                candidate=center+par*probe[model.argmin()]
                bb=tuple(np.ascontiguousarray(a[7::8]) for a in batch)
                w=candidate if val(candidate,bb)<F[0] else center
                weights.append(w.copy())
            else:
                noise=rng.normal(0,.2,(128,A));X,u,y,loss=roll(batch,w,noise)
                mean=X@w;latent=mean+noise
                if method=='grpo':
                    reward=-loss.sum(1).reshape(16,8)/A
                    adv=np.repeat(((reward-reward.mean(1,keepdims=True))/(reward.std(1,keepdims=True)+1e-6)).reshape(-1,1),A,axis=1)
                else:
                    # Same discounted-free GAE as revision 50, using the two causal features and time.
                    reward=-loss[:,:A].copy();reward[:,-1]-=loss[:,A:].sum(1)
                    returns=reward[:,::-1].cumsum(1)[:,::-1];t=np.broadcast_to(np.arange(A)/A,mean.shape)
                    Z=np.stack([np.ones_like(t),t,t*t,X[:,:,0],X[:,:,1],X[:,:,0]**2,X[:,:,1]**2,X.prod(axis=2)],axis=2)
                    flat=Z.reshape(-1,Z.shape[-1]);beta=np.linalg.solve(flat.T@flat+.01*np.eye(flat.shape[1]),flat.T@returns.ravel())
                    value=Z@beta;adv=reward-value;adv[:,:-1]+=value[:,1:]
                    for j in range(A-2,-1,-1):adv[:,j]+=.95*adv[:,j+1]
                    adv=(adv-adv.mean())/(adv.std()+1e-8)
                xx=X.reshape(-1,2);aa=adv.ravel();vv=latent.ravel();old=mean.ravel()
                for _ in range(4):
                    for ix in np.array_split(rng.permutation(len(xx)),4):
                        pred=xx[ix]@w
                        ratio=np.exp(np.clip(((vv[ix]-old[ix])**2-(vv[ix]-pred)**2)/.08,-12,12))
                        keep=~(((aa[ix]>0)&(ratio>1.2))|((aa[ix]<0)&(ratio<.8)))
                        g=xx[ix].T@(keep*aa[ix]*ratio*(vv[ix]-pred)/.04)/len(ix)
                        tick+=1;m=.9*m+.1*g;v=.999*v+.001*g*g
                        w=(w+par*m/(1-.9**tick)/(np.sqrt(v/(1-.999**tick))+1e-8)).clip(.55,1.45)
            if (k+1)%8==0:
                candidate=np.mean(weights[-24:],0) if method=='trust' else w
                options.append((k+1,val(candidate,vbat),list(candidate)))
    dst.write_text(json.dumps(dict(method=method,seed=s,parameter=par,curve=options,best=min(options,key=lambda z:z[1]))))
def picked(m):
    rows=[json.loads(p.read_text()) for p in RUNDIR.glob(m+'_*.json')]
    assert len(rows)==(5 if m=='grid' else 10)
    pars=sorted(set(r['parameter'] for r in rows));p=min(pars,key=lambda a:np.mean([r['best'][1] for r in rows if r['parameter']==a]))
    return np.array([r['best'][2] for r in sorted(rows,key=lambda r:r['seed']) if r['parameter']==p])
def report():
    names=['nominal','equal','bank','trust','ppo','grpo','grid'];methods={m:picked(m) for m in names[3:]}
    (RUNDIR/'weights.json').write_text(json.dumps({m:w.tolist() for m,w in methods.items()}))
    arr=np.zeros((len(names),5,6,320,3));rng=np.random.default_rng(97841)
    for j,h in enumerate((.12,.38)):
        for k,key in enumerate(ex.EXT):
            b=ex.batch(rng,160,ex.keys([key]),rate=h)
            for i,meth in enumerate(names):
                for s in range(5 if meth in methods else 1):
                    w=methods[meth][s] if meth in methods else np.ones(2)
                    _,u,y,loss=roll(b,w,mode={'nominal':2,'equal':1}.get(meth,0))
                    z=np.stack([loss.sum(1)/A,physical_peaks(key,b[1],u),(u*u).mean(1)],axis=1)
                    arr[i,s if meth in methods else slice(None),k,j*160:(j+1)*160]=z
    with np.load(ex.OUT/'results/paired.npz') as f:
        extra=['adjmem','PPO','GRPO','feedbackMPC','calMPC']
        arr=np.concatenate([arr,f['transfer'][[list(f['methods']).index(v) for v in extra]]]);names+=extra
    np.savez_compressed(RUNDIR/'paired.npz',scores=arr,names=names)
    rng=np.random.default_rng(415);ss=rng.integers(0,5,(1800,5))
    ii=np.concatenate([rng.integers(0,160,(1800,6,160)),rng.integers(160,320,(1800,6,160))],axis=2);rows=[]
    for m,z in zip(names,arr):
        diff=arr[names.index('trust'),...,0]-z[...,0]
        bs=[np.take_along_axis(diff[s].mean(0),idx,axis=1).mean() for s,idx in zip(ss,ii)]
        lo,hi=np.quantile(bs,[.025,.975]);rows.append(dict(method=m,J=z[...,0].mean(),cross=(z[...,1]>.12).mean(),action2=z[...,2].mean(),diff=diff.mean(),lo=lo,hi=hi))
    with (RUNDIR/'comparison.csv').open('w',newline='') as f:
        c=csv.DictWriter(f,fieldnames=rows[0]);c.writeheader();c.writerows(rows)
def runseed(seed):
    for m,pars in [('trust',(.06,.14)),('ppo',(.003,.014)),('grpo',(.003,.014)),('grid',(0.,))]:
        for p in pars:train(m,seed,p)
if __name__=='__main__':
    if sys.argv[1]=='report':report()
    else:runseed(int(sys.argv[1]))
