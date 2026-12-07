"""Score all prescribed cases, requiring a complete pair of independent and reconstructed records."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
from study import CASES, END, PHASES, SAMPLE, HERE, lags, valid

def pulses(steps, times, period):
    waves=np.repeat(steps[:,None,:],len(times),axis=1)
    for j,lag in enumerate(times):
        cut=round(SAMPLE*lag);shift=round(PHASES*lag/period)
        assert np.isclose(shift,PHASES*lag/period) and np.isclose(cut,SAMPLE*lag)
        waves[:,j,cut:] -= np.roll(steps,-shift,axis=0)[:,:-cut]
    return waves

def first_max(values):
    return (values>=values.max(axis=-1,keepdims=True)-1e-12).argmax(axis=-1)

def shortest_max(values, intervals):
    order = np.argsort(intervals)
    return order[first_max(values[..., order])]

def score(raw,destination,pilot=False):
    destination.mkdir(exist_ok=True,parents=True)
    blocks=[];choices=[];checks=[];flows=[]
    design = {"W2_Re9_R-4_F8_B35":CASES["W2_Re9_R-4_F8_B35"]} if pilot else CASES
    for key,c in design.items():
        period=1/c['frequency'];times=lags(c);commands=np.r_[END+1,times]
        with np.load(HERE/'forecasts'/(key+'.npz')) as z:
            preds={m:pulses(z[m],times,period) for m in ('phase32','phase64','discharge')}
            shape=z['profile_deviation'].max();q=z['q'];modulation=(q.max()-q.min())/(2*q.mean())
        gap=abs(preds['phase32'].max(-1)+preds['phase32'].min(-1))
        delta=abs(preds['phase64']-preds['phase32']).max(-1)
        for h in ([12] if pilot else [32,48] if c["fine"] else [32]):
            cases=[];native=[]
            for ph in range(PHASES):
                f=raw/f'h{h}'/key/f'phase{ph:02d}.npz'
                if not valid(f,ph,commands,key,h):raise ValueError(f'Incomplete or incompatible file: {f}')
                with np.load(f) as z:cases.append(z['y']);native.append(float(z['parity']))
            y=np.stack(cases);direct=y[:,1:];peak=abs(direct).max(-1);di=first_max(abs(direct));dsg=np.sign(np.take_along_axis(direct,di[:,:,None],-1)[:,:,0])
            error=abs(pulses(y[:,0],times,period)-direct).max()
            if error>3e-10:raise ValueError(f'Absolute superposition discrepancy {error} at {key}, h{h}.')
            if key==next(iter(CASES)) and not np.isfinite(native[0]):raise ValueError('Missing independent CPU comparison')
            checks.append(dict(case=key,grid=h,identity=error,independent_cpu=max([x for x in native if np.isfinite(x)],default=None)))
            for m,waves in preds.items():
                pred=abs(waves).max(-1);pi=first_max(abs(waves));psg=np.sign(np.take_along_axis(waves,pi[:,:,None],-1)[:,:,0]);idx=shortest_max(pred,times);best=shortest_max(peak,times);phases=np.arange(PHASES)
                regret=1-peak[phases,idx]/peak.max(1)
                for ph in phases:
                    choices.append(dict(case=key,grid=h,method=m,phase=ph,chosen=times[idx[ph]],best=times[best[ph]],regret=regret[ph],exact=int(peak[ph,idx[ph]]>=peak[ph].max()-1e-12),within_one_percent=int(regret[ph]<=.01)))
                    for j,t in enumerate(times):
                        blocks.append(dict(case=key,grid=h,method=m,phase=ph,interval=t,direct=peak[ph,j],forecast=pred[ph,j],peak_time_error=(pi[ph,j]-di[ph,j])/SAMPLE,sign_change=int(psg[ph,j]!=dsg[ph,j]),rank_flag=int(gap[ph,j]<=2*delta[ph,j])))
                flows.append(dict(case=key,grid=h,frequency=c['frequency'],harmonic=c['harmonic'],method=m,
                    mean_regret=regret.mean(),worst_regret=regret.max(),within_one_percent=(regret<=.01).mean(),
                    exact=(peak[phases,idx]>=peak.max(1)-1e-12).mean(),amplitude_mape=100*abs(pred/peak-1).mean(),
                    mean_signed_amplitude_error=100*(pred/peak-1).mean(),false_positive=((pred>.23)&(peak<=.23)).sum(),false_negative=((pred<=.23)&(peak>.23)).sum(),
                    three_transit_choice_changes=(shortest_max(abs(direct[:,:,:3*SAMPLE+1]).max(-1),times)!=best).sum(),
                    max_normalized_profile_change=shape,relative_discharge_half_range=modulation))
    groups=1 if pilot else 72
    assert len(checks)==groups and len(choices)==groups*48 and len(blocks)==groups*432
    for name,records in [('intervals',choices),('pulses',blocks),('verification',checks),('flows',flows)]:
        pd.DataFrame(records).to_csv(destination/(name+'.csv'),index=False)
    df=pd.DataFrame(flows)
    keys=['grid','frequency','harmonic']
    group=df.groupby(keys+['method'])
    cols=['mean_regret','within_one_percent','exact','amplitude_mape']
    bands=group[cols].mean().join(group.worst_regret.max()).reset_index()
    bands.to_csv(destination/'by_frequency.csv', index=False)
    paired=df.pivot(index=['case',*keys],columns='method',values='mean_regret')
    (paired.phase32-paired.discharge).rename('phase32_minus_discharge_regret').groupby(keys).agg(['mean','min','max','size']).to_csv(destination/'paired_regret.csv')
    flagged=pd.DataFrame(blocks).query('method == "phase32"').merge(df[['case','frequency']].drop_duplicates(),on='case',validate='many_to_one')
    flagged.groupby(['grid','frequency','rank_flag','sign_change']).size().rename('pulses').to_csv(destination/'rank_alerts.csv')
    if pilot:
        print("Host-replay pilot only: one 12-cell flow, 160 independent histories.",flush=True)
    else:
        peaks=pd.DataFrame(blocks).query('method == "phase32"')
        fine=peaks[peaks.grid==48].merge(peaks[peaks.grid==32],on=['case','phase','interval'],suffixes=('_48','_32'),validate='one_to_one')
        assert len(fine)==24*16*9
        fine['relative_peak_shift']=fine.direct_48/fine.direct_32-1
        fine['threshold_changed']=(fine.direct_48>.23)!=(fine.direct_32>.23)
        fine.to_csv(destination/'paired_mesh.csv',index=False)
        print("Complete: 48 flows, 72 flow/grid combinations, 11,520 independently integrated responses.",flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path);p.add_argument('output',type=Path);p.add_argument('--pilot',action='store_true',help='Score only the separate 12-cell portability test.')
    a=p.parse_args();score(a.raw,a.output,a.pilot)
