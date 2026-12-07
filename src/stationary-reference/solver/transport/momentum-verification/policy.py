"""Frozen policies on paired MAC/D3Q27 upstream and downstream heater responses, no refitting."""
import os,sys,csv
import numpy as np
from audit import wave,archive
from flow_compare import ROOT,OUT,write
sys.path.insert(0,str(ROOT/'govern51'))
import sequential as seq
def run():
    ex=seq.ex
    if ex.TASK!='risk':raise ValueError('Set TRANSPORT_RL_TASK=risk')
    methods=['trust','ppo','grpo','bank'];sources=['LBM-GPU','LBM-CPU','MAC-CPU']
    weights={m:seq.picked(m) if m!='bank' else np.ones((5,2)) for m in methods}
    gname='160x112x56';t=np.arange(1601)*.00625;rotations=(-4,4);rates=(.12,.38)
    costs=np.empty((3,4,5,2,2,320));stats=[];pairs=[]
    for a,source in enumerate(sources):
        for b,r in enumerate(rotations):
            g=np.array([archive(gname,port,r,.6) if source=='LBM-GPU' else
                        wave(source[:3],64,gname,suffix=f'_R{r}_{port}') for port in ('up','down')])
            ker=np.diff([np.interp(np.arange(ex.T+1)*ex.DT,t,col,right=0.) for col in g])/ex.SCALE
            if a:
                ref=np.array([archive(gname,port,r,.6) for port in ('up','down')])
                for idx,port in enumerate(['up','down']):
                    pairs.append(dict(source=source,R=r,port=port,peak=g[idx].max(),max_error=np.max(abs(g[idx]-ref[idx]))))
            for h,rate in enumerate(rates):
                bat=ex.batch(np.random.default_rng(9120+round(100*rate)),320,[0],rate=rate)
                for m,method in enumerate(methods):
                    for i,w in enumerate(weights[method]):
                        raw=seq.roll(bat,w,plant=ker[None].copy())[3].sum(1)/ex.A
                        costs[a,m,i,b,h]=raw
                        stats.append(dict(source=source,method=method,R=r,rate=rate,seed=i,J=raw.mean()))
    old=list(csv.DictReader((ROOT/'gpu52/results/frozen_risk.csv').open()))
    key={(int(float(v['R'])),float(v['hazard']),int(v['seed']),v['method']):float(v['value']) for v in old if v['task']=='risk' and v['grid']==gname}
    for v in stats:
        if v['source']=='LBM-GPU' and v['method']!='bank':assert abs(key[(v['R'],v['rate'],v['seed'],v['method'])]-v['J'])<2e-12
    # Keep the test flows fixed. Resample matched training seeds and histories,
    # sharing the history indices between rotations and drawing each hazard separately.
    compare=[];rng=np.random.default_rng(540723)
    for k,source in enumerate(sources):
        for j,m in enumerate(methods[1:],1):
            diff=costs[k,0]-costs[k,j]; draws=[]
            for _ in range(3000):
                ids=rng.integers(5,size=5);both=diff[ids].mean((0,1))
                draws.append(np.mean([v[rng.integers(320,size=320)].mean() for v in both]))
            lo,hi=np.quantile(draws,[.025,.975])
            compare.append(dict(source=source,versus=m,mean=diff.mean(),lo=lo,hi=hi))
    write('policy.csv',stats);write('policy_intervals.csv',compare);write('ports.csv',pairs)
    np.savez_compressed(OUT/'policy_paired.npz',source=sources,method=methods,R=rotations,rate=rates,cost=costs)
if __name__=='__main__':run()
