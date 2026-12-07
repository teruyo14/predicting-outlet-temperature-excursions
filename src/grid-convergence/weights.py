"""Paired diagnostic of model weights on the two published fine-grid panels."""
from pathlib import Path
import sys,json,csv
import numpy as np
root=Path(__file__).resolve().parents[1];inp=root/'inputs';out=root/'results'
sys.path.insert(0,str(inp))
from thermofa import forecast_row,Controller
def contexts(rate):
 rng=np.random.default_rng(9120+round(rate*100))
 ids=rng.choice([0],320);reset=rng.random((320,32))<rate;reset[:,0]=True
 levels=rng.choice([-1,1],(320,32))*rng.uniform(.5,1.45,(320,32))
 d=np.zeros((320,52));d[:,:32]=np.take_along_axis(levels,np.maximum.accumulate(reset*np.arange(32),axis=1),axis=1)
 return d,rng.normal(0,.018,(320,32))
def rollout(h,bank,rate,forget):
 d,noise=contexts(rate);n=len(d);model=np.stack([forecast_row(m) for m in bank])
 kd,ku,fd,fu=np.split(model[:,:-1],4,axis=1);gain=model[:,-1]
 u=np.zeros_like(d);y=np.zeros_like(d);logw=np.zeros((n,7));history=[];previous_d=np.zeros_like(d);previous_u=np.zeros_like(d)
 tester=Controller(bank) if forget==1 else None
 for k in range(52):
    if k<32:
      obs=(y[:,k-1] if k else 0.)+noise[:,k];err=obs[:,None]-previous_d@kd.T-previous_u@ku.T
      if k and forget>=0:logw=forget*logw-.5*(err/.10)**2
      w=np.exp(logw-logw.max(1,keepdims=True));w/=w.sum(1,keepdims=True);history.append(w)
    previous_d=np.roll(previous_d,1,axis=1);previous_d[:,0]=d[:,k]
    if k<32:
      u[:,k]=np.clip(np.sum(w*(previous_d@fd.T+previous_u@fu.T+err*gain),axis=1),-1,1)
      if tester:assert abs(tester.step(d[0,k],obs[0])-u[0,k])<1e-11
    previous_u=np.roll(previous_u,1,axis=1);previous_u[:,0]=u[:,k]
    y[:,k]=previous_d@h[0]+previous_u@h[1]
 z=y*y+8*np.maximum(abs(y)-.8,0)**2;loss=(z+.04*u*u).sum(1)/32
 rew=-(z[:,:32]+.04*(u[:,:32]**2));rew[:,-1]-=z[:,32:].sum(1)
 assert max(abs(rew.sum(1)/32+loss))<2e-14
 return loss,np.transpose(history,(1,0,2))
def main():
 with np.load(inp/'bank.npz') as b:bank=b['impulses']
 with np.load(inp/'plant_impulses.npz') as f:plant=dict(f)
 stat={};hist=[];data={};rat=[.12,.38]
 for kind in ['DC','RC']:
    pack=[];wts=[]
    for r in [-4,-2.5,2.5,4]:
      costs=[];ws=[]
      for rate in rat:
        cs=[];ww=[]
        for factor in [1,.9,-1]:
          loss,w=rollout(plant[kind+str(r)],bank,rate,factor);cs.append(loss);ww.append(w)
        costs.append(cs);ws.append(ww[:2])
      pack.append(costs);wts.append(ws)
    loss=np.array(pack);weight=np.array(wts);data[kind+'_loss']=loss;data[kind+'_weight']=weight
    row={};means=loss.mean(axis=(0,1,3))
    check={'DC':.18977,'RC':.20888}[kind];assert abs(means[0]-check)<6e-6,(kind,means)
    for fac,nam in [(0,'cumulative'),(1,'discounted')]:
      metrics=[]
      for k in [0,4,8,16,31]:
        w=weight[:,:,fac,:,k,:];mx=w.max(-1);neff=1/(w*w).sum(-1);item=dict(k=k,mean_max=mx.mean(),median_max=np.median(mx),frac95=(mx>.95).mean(),mean_ess=neff.mean())
        hist.append(dict(grid=kind,mode=nam,**item));metrics.append(item)
      row[nam]=metrics
    rng=np.random.default_rng(20261203);diff=(loss[:,:,1]-loss[:,:,0]).mean(0)
    draws=np.mean([d[rng.integers(len(d),size=(4000,len(d)))].mean(1) for d in diff],axis=0)
    row.update(J=means.tolist(),diff=float(diff.mean()),paired95=np.quantile(draws,[.025,.975]).tolist())
    stat[kind]=row
 np.savez_compressed(out/'weight_paths.npz',**data)
 with (out/'weight_stats.csv').open('w',newline='') as f:
    cw=csv.DictWriter(f,hist[0]);cw.writeheader();cw.writerows(hist)
 (out/'control.json').write_text(json.dumps(stat,indent=2));print(json.dumps(stat,indent=1))
if __name__=='__main__':main()

