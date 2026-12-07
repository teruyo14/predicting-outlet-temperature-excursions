"""Vary latent action-noise scale, keeping common budgets and validation selection."""
import sys,os,csv,json,io,tempfile
from pathlib import Path
from zipfile import ZipFile
import numpy as np
root=Path(sys.argv[1]).resolve();out=Path(sys.argv[2]).resolve()
os.environ['TRANSPORT_RL_TASK']='risk'
sys.path.insert(0,str(root/'base/solver/transport41/govern51'))
import sequential as seq
ex=seq.ex
def train(method,seed,lr,sigma):
    if sigma==.2:
        old=seq.RUNDIR/f'{method}_{seed}_{lr:g}.json'
        return json.loads(old.read_text())['best']
    valid=ex.batch(np.random.default_rng(67003),192,ex.keys(ex.VAL))
    theta=np.ones(2); m=np.zeros(2);v=np.zeros(2);step=0;best=(0,seq.val(theta,valid),theta.tolist())
    for k in range(48):
        rng=np.random.default_rng(510000+seed*1000+k)
        b=ex.batch(rng,128,ex.keys(ex.TRAIN),group=8)
        noise=rng.normal(0,sigma,(128,32));X,u,y,loss=seq.roll(b,theta,noise)
        mean=X@theta;latent=mean+noise
        if method=='grpo':
            reward=-loss.sum(1).reshape(16,8)/32
            adv=np.repeat(((reward-reward.mean(1,keepdims=True))/(reward.std(1,keepdims=True)+1e-6)).reshape(-1,1),32,axis=1)
        else:
            reward=-loss[:,:32].copy();reward[:,-1]-=loss[:,32:].sum(1)
            returns=reward[:,::-1].cumsum(1)[:,::-1];clock=np.broadcast_to(np.arange(32)/32,mean.shape)
            Z=np.stack([np.ones_like(clock),clock,clock**2,X[:,:,0],X[:,:,1],X[:,:,0]**2,X[:,:,1]**2,X.prod(axis=2)],axis=2)
            design=Z.reshape(-1,8);beta=np.linalg.solve(design.T@design+.01*np.eye(8),design.T@returns.ravel())
            baseline=Z@beta;adv=reward-baseline;adv[:,:-1]+=baseline[:,1:]
            for j in range(30,-1,-1):adv[:,j]+=.95*adv[:,j+1]
            adv=(adv-adv.mean())/(adv.std()+1e-8)
        xx=X.reshape(-1,2);old=mean.ravel();vv=latent.ravel();aa=adv.ravel()
        for _ in range(4):
            for ix in np.array_split(rng.permutation(len(xx)),4):
                pred=xx[ix]@theta
                ratio=np.exp(np.clip(((vv[ix]-old[ix])**2-(vv[ix]-pred)**2)/(2*sigma**2),-12,12))
                keep=~(((aa[ix]>0)&(ratio>1.2))|((aa[ix]<0)&(ratio<.8)))
                grad=xx[ix].T@(keep*aa[ix]*ratio*(vv[ix]-pred)/sigma**2)/len(ix)
                step+=1;m=.9*m+.1*grad;v=.999*v+.001*grad**2
                theta=(theta+lr*m/(1-.9**step)/(np.sqrt(v/(1-.999**step))+1e-8)).clip(.55,1.45)
        if (k+1)%8==0:
            score=seq.val(theta,valid)
            if score<best[1]:best=(k+1,score,theta.tolist())
    return best

def run():
    per=[]
    for method in ['ppo','grpo']:
        fits={}
        for sd in [.05,.10,.20]:
            for lr in [.003,.014]:
                fits[sd,lr]=[train(method,s,lr,sd) for s in range(5)]
        choices={sd:min([.003,.014],key=lambda lr:np.mean([row[1] for row in fits[sd,lr]])) for sd in [.05,.10,.20]}
        optimum=min(choices,key=lambda sd:np.mean([row[1] for row in fits[sd,choices[sd]]]))
        for sd,lr in choices.items():
            with ZipFile(root/'base/gpu/PRFluids_Delay_GPU_results.zip') as archive:
                for r in [-4,-2.5,2.5,4]:
                    for config in ['DC','RC']:
                        g=[]
                        for port in ['up','down']:
                            if config=='DC':
                                a=np.load(io.BytesIO(archive.read(f'160x112x56_R{r:g}_C0.6_{port}_-1.npz')))
                            else:a=np.load(root/'science/ports'/f'R{r:g}_{port}.npz')
                            g.append(np.interp(.2*np.arange(53),a['time'],a['g'],right=0))
                        plant=(np.diff(g)/.15)[None].copy()
                        for rate in [.12,.38]:
                            bat=ex.batch(np.random.default_rng(9120+round(100*rate)),320,[0],rate=rate)
                            for seed,(epoch,valid,w) in enumerate(fits[sd,lr]):
                                J=seq.roll(bat,np.array(w),plant=plant)[3].sum(1).mean()/32
                                per.append(dict(method=method,sigma=sd,lr=lr,chosen=int(sd==optimum),seed=seed,
                                    theta1=w[0],theta2=w[1],epoch=epoch,validation=valid,R=r,rate=rate,flux=config,J=J))
            print(method,sd,lr,sd==optimum,[np.mean([a['J'] for a in per if a['method']==method and a['sigma']==sd and a['flux']==flux]) for flux in ['DC','RC']],flush=True)
    with (out/'exploration.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=per[0]);w.writeheader();w.writerows(per)
if __name__=='__main__': run()
