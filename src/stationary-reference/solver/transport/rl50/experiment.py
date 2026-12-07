"""Heat-response policy gradients, clipped Gaussian PPO/GRPO and predictive controls."""
from pathlib import Path
import argparse, ctypes, csv, json, os, subprocess, sys
import numpy as np
from scipy.linalg import toeplitz
HERE=Path(__file__).resolve().parent
A,T,H,F=32,52,10,14
TASK=os.environ.get('TRANSPORT_RL_TASK','heat')
if TASK not in ('heat','risk','momentum'):raise ValueError(TASK)
SCALE=.60 if TASK=='momentum' else .15
RISK_WEIGHT=8. if TASK=='risk' else 0.
OUT=HERE if TASK=='heat' else HERE/TASK
DT=.2
PRED_HAZARD=.25
SIGMA=.20
TRAIN=[(r,c,'') for r in (-2.5,0,2.5) for c in (.3,1.2)]
VAL=[(r,.6,'') for r in (-2.5,0,2.5)]
EXT=[(r,c,'') for r in (-4,4) for c in (.3,.6,1.2)]
FINE=[(r,.6,'_96x64x32') for r in (0,4)]
ALL=TRAIN+VAL+EXT+FINE
if TASK=='momentum':
    # Here the first label is the viscous decay time; there is no rotation or thermal capacity.
    TRAIN=[(t,0,'') for t in (.50,.75,1.25,1.5)]
    VAL=[(t,0,'') for t in (.65,1.,1.35)]
    EXT=[(t,0,'') for t in (.32,1.95)]
    FINE=[]
    ALL=TRAIN+VAL+EXT
NOM=(1.,0,'') if TASK=='momentum' else (0,.6,'')
def step_history(key):
    if TASK=='momentum':
        t=np.arange(T*32+1)*DT/32
        n=np.arange(1,256,2)
        e=np.exp(-t[:,None]*n**2/key[0])
        g=np.column_stack((1-(96/np.pi**4)*(e@(1./n**4)),1-(8/np.pi**2)*(e@(1./n**2))))
        g[0]=0.
        return t,g
    r,c,mesh=key;file=f'ports_R{r:g}_c{c:g}{mesh}.npz'
    path=HERE/'inputs'/file
    if not path.exists():path=HERE.parent/'results/delay'/file
    with np.load(path) as f:return np.arange(len(f['g']))*float(f['clock']),f['g'].copy()
def keys(x):return [ALL.index(k) for k in x]
def kernel(key):
    t,g=step_history(key)
    step=np.array([np.interp(np.arange(T+1)*DT,t,g[:,i],right=g[-1,i] if TASK=='momentum' else 0) for i in (0,1)])
    return np.diff(step,axis=1)/SCALE
def design(plant,nom,hazard):
    kd,ku=plant;nd,nu=nom
    # At decision t, fd[j,0] multiplies d[t], fu[j,0] multiplies u[t-1].
    fd=np.zeros((F,T));fu=np.zeros_like(fd)
    for j in range(H):
        fd[j,0]=nd[:j+1]@(1-hazard)**np.arange(j,-1,-1)
        fd[j,1:T-j]=nd[j+1:];fu[j,:T-j-1]=nu[j+1:]
    fd[H,1:]=(kd-nd)[:-1];fu[H]=ku-nu
    fd[H+1,1:]=fd[H,:-1];fu[H+1,1:]=fu[H,:-1]
    fd[H+2,0]=1;fu[H+3,0]=1
    M=toeplitz(nu[:H],np.r_[nu[0],np.zeros(H-1)])
    G=M.T@M+.04*np.eye(H);rhs=M.T
    w=np.zeros(F);w[:H]=-np.linalg.solve(G,rhs)[0]
    return np.r_[kd,ku,fd.ravel(),fu.ravel(),G.ravel(),rhs.ravel(),RISK_WEIGHT],w
def setup(calibrated=False,hazard=PRED_HAZARD):
    table=[];ws=[]
    nom=kernel(NOM)
    for key in ALL:
        k=kernel(key);row,w=design(k,k if calibrated else nom,hazard);table.append(row);ws.append(w)
    return np.ascontiguousarray(table),np.array(ws)
def compile_solver():
    import tempfile
    from hashlib import sha256
    src=HERE/'closed_loop.cpp'
    path=Path(tempfile.gettempdir())/('thermal_rl_'+sha256(src.read_bytes()).hexdigest()[:16]+'.so')
    if not path.exists():
        import os
        tmp=Path(str(path)+f'.{os.getpid()}.tmp')
        subprocess.run(['c++','-std=c++17','-O3','-fPIC','-shared',str(src),'-o',str(tmp)],check=True)
        tmp.replace(path)
    fn=ctypes.CDLL(str(path)).rollout;ip=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
    fp=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    fn.argtypes=[ctypes.c_int]*3+[ip]+[fp]*12;fn.restype=None
    return fn
RUN=compile_solver()
TABLE,WS=setup();BASE=WS[0]
def batch(rng,count,choices,group=1,rate=None):
    assert count%group==0
    n=count//group
    ids=rng.choice(choices,n)
    h=rng.choice([.12,.38],n) if rate is None else np.full(n,rate)
    renew=rng.random((n,A))<h[:,None];renew[:,0]=True
    values=rng.choice([-1,1],(n,A))*rng.uniform(.5,1.45,(n,A))
    vals=np.take_along_axis(values,np.maximum.accumulate(renew*np.arange(A),axis=1),axis=1)
    q=np.zeros((n,T));q[:,:A]=vals
    # Probe acts only during the operating window. Disturbance and control then return to zero.
    noise=rng.normal(0,.018,(n,A))
    return tuple(np.repeat(a,group,axis=0) for a in (ids.astype(np.int32),q,noise))
def roll(w,bat,ex=None,mode=0,horizon=T,table=TABLE):
    ids,q,noise=bat;n=len(ids)
    if ex is None:ex=np.zeros((n,A))
    x=np.empty((n,A,F));v=np.empty((n,A));u=np.empty_like(v)
    y=np.empty((n,T));cost=np.empty_like(y);grad=np.empty((n,F));diag=np.empty((n,2))
    RUN(n,mode,horizon,ids,table,q,noise,np.ascontiguousarray(ex),np.ascontiguousarray(w),x,v,u,y,cost,grad,diag)
    return x,v,u,y,cost,grad,diag
class Adam:
    def __init__(self):self.m=np.zeros(F);self.v=np.zeros(F);self.t=0
    def step(self,g,lr):
        self.t+=1;self.m=.9*self.m+.1*g;self.v=.999*self.v+.001*g*g
        return lr*self.m/(1-.9**self.t)/(np.sqrt(self.v/(1-.999**self.t))+1e-8)
def advantages(x,cost,method):
    n=len(x)
    if method=='GRPO':
        ret=-cost.sum(1)/A
        a=ret.reshape(-1,4);a=(a-a.mean(1,keepdims=True))/(a.std(1,keepdims=True)+1e-6)
        return np.broadcast_to(a.reshape(-1,1),(n,A))
    reward=-cost[:,:A].copy();reward[:,-1]-=cost[:,A:].sum(1)
    rtg=np.cumsum(reward[:,::-1],axis=1)[:,::-1]
    t=np.broadcast_to(np.arange(A)/A,(n,A))
    phi=np.stack([np.ones_like(t),t,t*t,x[:,:,0],x[:,:,0]**2,x[:,:,3],x[:,:,3]**2,
                  x[:,:,H],x[:,:,H]**2,x[:,:,H+2],x[:,:,H+2]**2,x[:,:,H+3]**2],axis=2)
    Z=phi.reshape(-1,phi.shape[-1])
    beta=np.linalg.solve(Z.T@Z+.01*np.eye(Z.shape[1]),Z.T@rtg.ravel())
    value=phi@beta
    delta=reward-value;delta[:,:-1]+=value[:,1:]
    adv=delta.copy()
    for j in range(A-2,-1,-1):adv[:,j]+=.95*adv[:,j+1]
    return (adv-adv.mean())/(adv.std()+1e-8)
def train(method,seed,lr,path,updates=48):
    rng=np.random.default_rng(500+seed);w=BASE.copy();opt=Adam()
    if method=='adjzero':w[:]=0
    vbatch=batch(np.random.default_rng(67003),192,keys(VAL))
    track=[]
    for k in range(updates):
        bat=batch(rng,128,keys(TRAIN),group=4)
        ex=rng.normal(0,SIGMA,(128,A))
        physical=method.startswith('adj')
        if method!='ES':x,v,u,y,cost,grad,_=roll(w,bat,ex,mode=4 if method=='adjmem' else (2 if physical else 0),horizon=1 if method=='adj1' else T)
        if method=='ES':
            # Two opposite parameter perturbations see identical load and observation noise.
            # Use 32 contexts and two pairs per context: 128 sampled trajectories.
            directions=rng.choice([-1.,1.],(2,F))
            g=np.zeros(F)
            # Two antithetic directions are shared across all contexts in the batch.
            # Per-context pairing: pair each adjacent same-context trajectory.
            for pair in (0,1):
                direction=directions[pair];radius=.04
                paired=tuple(np.ascontiguousarray(z[2*pair::4]) for z in bat)
                cp=roll(w+radius*direction,paired)[4].sum(axis=1)/A
                cm=roll(w-radius*direction,paired)[4].sum(axis=1)/A
                g+=(cp-cm).mean()*direction/(4*radius)
            w-=opt.step(g,lr)
        elif physical:
            g=grad.mean(0)
            if method=='adjopen':g[H:H+2]=0
            w-=opt.step(g,lr)
        else:
            adv=advantages(x,cost,method).ravel()
            xx=x.reshape(-1,F);old=w.copy();vv=v.ravel()
            for epoch in range(4):
                for idx in np.array_split(rng.permutation(len(vv)),4):
                    xm=xx[idx];m=xm@w;m0=xm@old
                    ratio=np.exp(np.clip(((vv[idx]-m0)**2-(vv[idx]-m)**2)/(2*SIGMA**2),-12,12))
                    av=adv[idx];keep=~(((av>0)&(ratio>1.2))|((av<0)&(ratio<.8)))
                    g=xm.T@(keep*ratio*av*(vv[idx]-m)/SIGMA**2)/len(idx)
                    w+=opt.step(g,lr)
            # Independent of minibatch draws on next iteration (paired training histories across methods).
        rng=np.random.default_rng(100000*(seed+1)+k+1)
        if (k+1)%8==0:
            vc=roll(w,vbatch)[4].sum(1).mean()/A
            track.append([k+1,vc,w.copy().tolist()])
    # Select on validation histories only; checkpoint grid includes the common initialization.
    w0=BASE if method!='adjzero' else np.zeros(F)
    init=[0,roll(w0,vbatch)[4].sum(1).mean()/A,w0.tolist()]
    best=min([init]+track,key=lambda r:r[1])
    path.mkdir(exist_ok=True,parents=True)
    (path/f'{method}_{seed}_{lr:g}.json').write_text(json.dumps(dict(method=method,seed=seed,lr=lr,selected=best,curve=track)))
def check():
    batch0=batch(np.random.default_rng(55),16,keys(TRAIN))
    w=BASE+.03*np.arange(F);ex=np.random.default_rng(9).normal(0,.1,(16,A))
    x,v,u,y,c,g,diag=roll(w,batch0,ex,2)
    fd=[]
    for j in range(F):
        e=np.eye(F)[j]*1e-6
        fd.append((roll(w+e,batch0,ex)[4].sum()-roll(w-e,batch0,ex)[4].sum())/(2e-6*len(u)*A))
    err=max(abs(fd-g.mean(0)));assert err<1e-7,err
    for i,k in enumerate(batch0[0]):
        d,a=kernel(ALL[k]);q=batch0[1][i]
        exact=np.convolve(d,q)[:T]+np.convolve(a,u[i])[:T]
        np.testing.assert_allclose(exact,y[i],atol=3e-13)
    b=tuple(a.copy() for a in batch0);b[1][:,15:]*=-1;b[2][:,16:]*=-1
    u2=roll(w,b,ex)[2];np.testing.assert_array_equal(u[:,:15],u2[:,:15])
    print('Central differences',err,'causality and scalar convolution passed',flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode');parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--output',type=Path,default=OUT/'runs');a=parser.parse_args()
    if a.mode=='check':check()
    else:
        for lr in ([.015,.06] if a.mode.startswith('adj') or a.mode=='ES' else [.002,.008]):
            train(a.mode,a.seed,lr,a.output)
