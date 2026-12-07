"""Paired intervals on the two coarse transfer sets with the validation-selected exploration scale."""
import csv,json
import numpy as np
from policy import ROOT,HERE,seq,ex,wave,dump

def run():
    saved=list(csv.DictReader((ROOT/'revision/exploration.csv').open()))
    gains={'TherMoFA':np.array(json.loads((ROOT/'base/control/weights.json').read_text())['trust'])}
    for m in ['ppo','grpo']:
        rows={int(r['seed']):r for r in saved if int(r['chosen']) and r['method']==m}
        gains[m]=np.array([[float(rows[s][j]) for j in ('theta1','theta2')] for s in range(5)])
    results=[]
    for cohort,flows,seed in [('six',ex.EXT,97841),('eight',[(r,c,'') for r in (-4,-1.5,1.5,4) for c in (.45,.9)],927125)]:
        rng=np.random.default_rng(seed)
        loss=np.empty((3,5,len(flows)*2,160))
        for h,rate in enumerate((.12,.38)):
            for i,key in enumerate(flows):
                g=wave(key);t=np.arange(len(g))*.00625
                plant=(np.diff([np.interp(.2*np.arange(53),t,g[:,p],right=0) for p in range(2)])/0.15)[None].copy()
                b=ex.batch(rng,160,[0],rate=rate)
                for m,weights in enumerate(gains.values()):
                    for s,w in enumerate(weights):
                        loss[m,s,i+len(flows)*h]=seq.roll(b,w,plant=plant)[3].sum(1)/32
        rng=np.random.default_rng(611072)
        differences=loss[0][None]-loss[1:]
        bs=[]
        for _ in range(5000):
            sampled=differences[:,rng.integers(5,size=5)].mean(1)
            ix=rng.integers(160,size=(len(flows)*2,160))
            bs.append(np.take_along_axis(sampled,ix[None],axis=2).mean((1,2)))
        for m,name in enumerate(['ppo','grpo']):
            low,high=np.quantile(np.array(bs)[:,m],[.025,.975])
            results.append(dict(cohort=cohort,method=name,thermofa=loss[0].mean(),tuned=loss[m+1].mean(),
                                difference=differences[m].mean(),lower=low,upper=high))
    dump('coarse_intervals.csv',results)
    for r in results:print(r)
if __name__=='__main__':run()
