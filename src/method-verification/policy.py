"""Independent actor/critic fitting and held-out scoring using the original plant and features."""
import csv
import json
import os
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.environ['TRANSPORT_RL_TASK'] = 'risk'
sys.path.insert(0, str(ROOT/'base/solver/transport41/govern51'))
import sequential as seq
from pulse import wave
ex = seq.ex
def batch(rng, n, keys, group=1):
    flow = rng.choice(keys, n)
    rates = rng.choice([.12,.38], n)
    reset = rng.random((n,32)) < rates[:,None]
    reset[:,0] = True
    levels = rng.choice([-1,1], (n,32)) * rng.uniform(.5,1.45,(n,32))
    load = np.zeros((n,52))
    load[:,0] = levels[:,0]
    for k in range(1,32):
        load[:,k] = np.where(reset[:,k],levels[:,k],load[:,k-1])
    sensor = rng.normal(0,.018,(n,32))
    return tuple(np.repeat(x,group,axis=0) for x in (flow.astype(np.int32),load,sensor)),rates

def advantages(features, losses, method):
    if method == 'grpo':
        reward = -losses.sum(axis=1).reshape(-1,8)/32
        standardized = (reward-reward.mean(1,keepdims=True))/(reward.std(1,keepdims=True)+1e-6)
        return np.repeat(standardized.ravel(),32)
    reward = -losses[:,:32].copy()
    reward[:,-1] -= losses[:,32:].sum(axis=1)
    t = np.broadcast_to(np.arange(32)/32.,reward.shape)
    f,g = features.transpose(2,0,1)
    basis = np.stack([np.ones_like(t),t,t*t,f,g,f*f,g*g,f*g],axis=-1)
    mat = basis.reshape(-1,8)
    returns = reward[:,::-1].cumsum(1)[:,::-1]
    coeff = np.linalg.solve(mat.T@mat + .01*np.eye(8),mat.T@returns.ravel())
    values = basis @ coeff
    adv = reward-values
    adv[:,:-1] += values[:,1:]
    for k in range(30,-1,-1):
        adv[:,k] += .95*adv[:,k+1]
    return ((adv-adv.mean())/(adv.std()+1e-8)).ravel()

def fit(method,seed,lr,sigma,valid):
    theta = np.ones(2)
    first = np.zeros(2)
    second = np.zeros(2)
    clock = 0
    checkpoints = [(0,seq.val(theta,valid),theta.copy())]
    for k in range(48):
        rng = np.random.default_rng(510000+1000*seed+k)
        ctx,_ = batch(rng,16,ex.keys(ex.TRAIN),group=8)
        action_noise = rng.normal(0,sigma,(128,32))
        X,u,_,loss = seq.roll(ctx,theta,action_noise)
        mu = (X@theta).ravel()
        latent = mu + action_noise.ravel()
        assert np.array_equal(u.ravel(), np.clip(latent,-1,1)) or np.max(abs(u.ravel()-np.clip(latent,-1,1)))<4e-15
        adv = advantages(X,loss,method)
        X = X.reshape(-1,2)
        for _ in range(4):
            for ix in np.array_split(rng.permutation(len(mu)),4):
                pred = X[ix] @ theta
                ratio = np.exp(np.clip(((latent[ix]-mu[ix])**2-(latent[ix]-pred)**2)/(2*sigma**2),-12,12))
                active = np.where(adv[ix]>=0,ratio<=1.2,ratio>=.8)
                grad = X[ix].T @ (active*adv[ix]*ratio*(latent[ix]-pred)/sigma**2)/len(ix)
                clock += 1
                first = .9*first+.1*grad
                second = .999*second+.001*grad*grad
                theta += lr*(first/(1-.9**clock))/(np.sqrt(second/(1-.999**clock))+1e-8)
                theta = np.clip(theta,.55,1.45)
        if (k+1)%8 == 0:
            checkpoints.append((k+1,seq.val(theta,valid),theta.copy()))
    return checkpoints

def dump(name,rows):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def main():
    valid,rates=batch(np.random.default_rng(67003),192,ex.keys(ex.VAL))
    for x,y in zip(valid,ex.batch(np.random.default_rng(67003),192,ex.keys(ex.VAL))):
        np.testing.assert_array_equal(x,y)
    rates_used=[]
    for s in range(5):
        for k in range(48):
            b,h=batch(np.random.default_rng(510000+1000*s+k),16,ex.keys(ex.TRAIN),group=8)
            nlow=int((h==.12).sum())
            rates_used.append(dict(seed=s,update=k+1,p012=nlow,p038=16-nlow,distinct_flows=len(np.unique(b[0]))))
    dump('training_contexts.csv',rates_used)
    archive=list(csv.DictReader((ROOT/'revision/exploration.csv').open()))
    schemes = [('ppo',.003),('grpo',.014)]
    selected={}; checks=[]
    for method,tuned_lr in schemes:
        for sigma,lr in [(.2,.003),(.2,.014),(.1,tuned_lr)]:
            for s in range(5):
                fits=fit(method,s,lr,sigma,valid)
                best=min(fits,key=lambda x:x[1])
                if sigma==.2:
                    record=json.loads((seq.RUNDIR/f'{method}_{s}_{lr:g}.json').read_text())
                    truth=[(a,b,np.array(c)) for a,b,c in record['curve']]
                    old=record['best']
                else:
                    row=next(a for a in archive if a['method']==method and int(a['seed'])==s and int(a['chosen']))
                    old=(int(row['epoch']),float(row['validation']),[float(row['theta1']),float(row['theta2'])])
                    truth=[old];selected[method,s]=best[2]
                assert best[0]==old[0]
                gd=max(np.max(abs(fits[a//8][2]-c)) for a,b,c in truth)
                jd=max(abs(fits[a//8][1]-b) for a,b,c in truth)
                assert gd<1e-8 and jd<1e-10,(method,s,sigma,lr,gd,jd)
                checks.append(dict(method=method,sigma=sigma,lr=lr,seed=s,epoch=best[0],gain_error=gd,loss_error=jd))
    dump('fit_replay.csv',checks)
    data=json.loads((ROOT/'base/control/weights.json').read_text())
    out=[]
    for cohort,flows,rand in [('six',ex.EXT,97841),('eight',[(r,c,'') for r in (-4,-1.5,1.5,4) for c in (.45,.9)],927125)]:
        rng=np.random.default_rng(rand)
        for rate in (.12,.38):
            for key in flows:
                g=wave(key);times=np.arange(len(g))*.00625
                plant=np.diff([np.interp(np.arange(53)*.2,times,g[:,i],right=0.) for i in range(2)])[None].copy()/.15
                b=ex.batch(rng,160,[0],rate=rate)
                for method,_ in schemes:
                    for s in range(5):
                        for sigma,theta in [(.2,data[method][s]),(.1,selected[method,s])]:
                            loss=seq.roll(b,np.array(theta),plant=plant)[3].sum(1)/32
                            out.append(dict(cohort=cohort,R=key[0],c=key[1],rate=rate,seed=s,method=method,sigma=sigma,J=loss.mean()))
    dump('coarse_transfer.csv',out)
    for co,f in [('six','comparison.csv'),('eight','fresh_comparison.csv')]:
        prior={r['method']:float(r['J']) for r in csv.DictReader((ROOT/'base/control'/f).open())}
        for meth,_ in schemes:
            for sig in [.2,.1]:
                avg=np.mean([r['J'] for r in out if (r['cohort'],r['method'],r['sigma'])==(co,meth,sig)])
                if sig==.2:assert abs(avg-prior[meth])<2e-12,(avg,prior[meth],co,meth)
                print(co,meth,sig,avg)
    print('Validation rate counts',np.unique(rates,return_counts=True),'train',sum(r['p012'] for r in rates_used),'worst gain/loss replay error',max(r['gain_error'] for r in checks),max(r['loss_error'] for r in checks))
if __name__=='__main__':main()
