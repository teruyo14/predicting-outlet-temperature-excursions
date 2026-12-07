"""Independent causal replay. Run from the extracted numerical archive."""
import argparse, csv, io, json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from scipy.signal import lfilter
from scipy.linalg import toeplitz

def contexts(seed,n,rate):
    rng=np.random.default_rng(seed)
    rng.choice([0],n)
    change=rng.random((n,32))<rate
    change[:,0]=True
    val=rng.choice([-1,1],(n,32))*rng.uniform(.5,1.45,(n,32))
    d=np.zeros((n,52))
    d[:,:32]=np.take_along_axis(val,np.maximum.accumulate(change*np.arange(32),axis=1),axis=1)
    return d,rng.normal(0,.018,(n,32))

def delayed(h,lag):
    v=h.copy()
    if lag: v[...,1,:]=np.pad(h[...,1,:],[(0,0)]*(h.ndim-2)+[(lag,0)],mode='constant')[...,:52]
    return v

def rows(bank):
    weights=[]; forecasts=[]
    j=np.arange(10)
    for d,u in bank:
        M=toeplitz(u[:10],np.r_[u[0],np.zeros(9)])
        v=-np.linalg.solve(M.T@M+.04*np.eye(10),M.T)[0]
        pred=np.array([d[:i+1]@(.75**np.arange(i,-1,-1)) for i in j])
        past=np.array([[sum(v[i]*h[i+1+r] for i in j if i+1+r<52) for r in range(52)] for h in [d,u]])
        weights.append(past)
        forecasts.append([v@pred,v@(.75**j)])
    return np.array(weights),np.array(forecasts)

def score_one(d,obs,plant,bank,theta,lag,cut):
    w,f=rows(bank)
    n=len(d); y=np.zeros_like(d); issued=np.zeros_like(d); actual=np.zeros_like(d)
    logs=np.zeros((n,len(bank)))
    for k in range(52):
        if k<cut:
            dp=d[:,:k][:,::-1]; up=issued[:,:k][:,::-1]
            z=(y[:,k-1] if k else 0.)+obs[:,k]
            e=z[:,None]-dp@bank[:,0,:k].T-up@bank[:,1,:k].T
            if k: logs-=.5*(e/.10)**2
            l=np.exp(logs-logs.max(1)[:,None]); l/=l.sum(1)[:,None]
            xd=dp@w[:,0,:k].T+d[:,k,None]*f[:,0]
            xu=up@w[:,1,:k].T+e*f[:,1]
            issued[:,k]=np.clip((l*(theta[0]*xd+theta[1]*xu)).sum(1),-1.,1.)
        if k>=lag:actual[:,k]=issued[:,k-lag]
        y[:,k]=d[:,:k+1][:,::-1]@plant[0,:k+1]+actual[:,:k+1][:,::-1]@plant[1,:k+1]
    direct=lfilter(plant[0],[1],d,axis=1)+lfilter(delayed(plant,lag)[1],[1],issued,axis=1)
    err=np.max(abs(y-direct)); assert err<2e-12
    cost=y*y+8*np.maximum(abs(y)-.8,0)**2
    return y,issued,dict(active=cost[:,:32].sum(1).mean()/32,tail=cost[:,32:].sum(1).mean()/32,
                          effort=.04*np.square(issued).sum(1).mean()/32,queue_error=err)

def main(root,out):
    bank=np.load(root/'base/control/bank.npz')['impulses']
    gains=json.loads((root/'base/control/weights.json').read_text())['trust']; data=[]
    with ZipFile(root/'base/gpu/PRFluids_Delay_GPU_results.zip') as archive:
        for R in [-4,-2.5,2.5,4]:
            gs=[]
            for port in ['up','down']:
                a=np.load(io.BytesIO(archive.read(f'160x112x56_R{R:g}_C0.6_{port}_-1.npz')))
                gs.append(np.interp(.2*np.arange(53),a['time'],a['g'],right=0.))
            plant=np.diff(gs,axis=1)/.15
            for rate in [.12,.38]:
                for seedset,offset in [('original',9120),('new',58100)]:
                    d,obs=contexts(offset+round(100*rate),320,rate)
                    for s,theta in enumerate(gains):
                        for mode,L,Lm,cut in [('instant',0,0,32),('mismatched',2,0,32),('queued',2,2,32),('common_cutoff',2,2,30)]:
                            y,u,values=score_one(d,obs,plant,delayed(bank,Lm),theta,L,cut)
                            if mode=='queued': last=y.copy()
                            if mode=='common_cutoff':
                                assert np.max(abs(y[:,:32]-last[:,:32]))<1e-13
                            data.append(dict(histories=seedset,R=R,rate=rate,gain_seed=s,mode=mode,
                                 J=values['active']+values['tail']+values['effort'],**values))
    with (out/'delay_components.csv').open('w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=data[0]); w.writeheader();w.writerows(data)
    for src in ('original','new'):
        for mode in ('instant','mismatched','queued','common_cutoff'):
            rows_=[x for x in data if x['histories']==src and x['mode']==mode]
            print(src,mode,[round(np.mean([r[key] for r in rows_]),7) for key in ['active','tail','effort','J']],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True);main(args.archive,args.output)
