"""Scores the directly switched histories. The pulse identity is an independent diagnostic."""
import csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
from records import ROOT
from design import LAGS

def pulses(y,period,method):
    result=np.repeat(y[:,None,:],len(LAGS),axis=1)
    for j,l in enumerate(LAGS):
        n=round(64*l);shift=round(16*l/period) if method=='phase' else 0
        assert shift==0 or shift==16*l/period
        result[:,j,n:]-=np.roll(y,-shift,axis=0)[:,:-n]
    return result

def trough(y):
    indices=find_peaks(-y)[0]
    return next((int(k) for k in indices if y[k]<0),-1)

def score_case(grid,c,y):
    if y.shape!=(16,10,193) or not np.isfinite(y).all():raise ValueError(c['id'])
    step=y[:,0];direct=y[:,1:];P=np.max(abs(direct),axis=2)
    if P.min()<=0:raise ValueError('Null direct pulse')
    winner=P.argmax(1);loc=abs(direct).argmax(2)
    phases=np.arange(16)
    with np.load(ROOT/'forecasts'/(c['id']+'.npz')) as z:
        full=z['phase'];scaled=z['discharge']
    forecasts=dict(phase=pulses(full,c['period'],'phase'), discharge=pulses(scaled,c['period'],'phase'),
                   shift=pulses(full,c['period'],'shift'),mean=pulses(np.tile(full.mean(0),(16,1)),c['period'],'shift'))
    common=dict(grid=grid,case=c['id'],waveform='two_harmonics' if c['harmonic'] else 'sine')
    ranks=[];errors=[];steps=[];ages=[];offsets=[]
    identity=float(np.max(abs(direct-pulses(step,c['period'],'phase'))))
    for i in phases:
        steps.append(dict(**common,phase=int(i),direct=trough(step[i]),pred=trough(full[i])))
    for model,pred in forecasts.items():
        Ph=np.max(abs(pred),axis=2);choice=Ph.argmax(1);predloc=abs(pred).argmax(2)
        for i in phases:
            best=winner[i];chosen=choice[i]
            ranks.append(dict(**common,phase=int(i),model=model,correct=int(chosen==best),lag=LAGS[chosen],
                              best=LAGS[best],regret=float(1-P[i,chosen]/P[i,best])))
            if model=='phase':
                for d in [-1,1]:
                    proposed=choice[(i+d)%16];offsets.append(dict(**common,phase=int(i),delta=d,
                           correct=int(proposed==best),regret=float(1-P[i,proposed]/P[i,best])))
            for j,l in enumerate(LAGS):
                signed=Ph[i,j]/P[i,j]-1;delta=float(np.max(abs(pred[i,j]-direct[i,j])))
                errors.append(dict(**common,phase=int(i),model=model,lag=l,signed=float(signed),sup=delta/P[i,j]))
                if model=='phase':
                    t=int(loc[i,j]);u=int(predloc[i,j]);ref=direct[i,j];est=pred[i,j]
                    margin=abs(ref.max()+ref.min());flip=int(np.sign(ref[t])!=np.sign(est[u]));stable=margin>2*delta
                    if flip and stable:raise ArithmeticError('inconsistent sign certificate')
                    ages.append(dict(**common,phase=int(i),lag=l,direct_sample=t,pred_sample=u,error_t0=abs(t-u)/64,
                                     sign_flip=flip,margin=margin/P[i,j],certified=int(stable)))
    return dict(rank=ranks,error=errors,first_minimum=steps,peak_age=ages,onset=offsets),identity,P

def save_rows(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def append_rows(a,b):
    for k,rows in b.items():a[k].extend(rows)
def to_groups(rows,keys):
    grouped=defaultdict(list)
    for row in rows:grouped[tuple(row[k] for k in keys)].append(row)
    return grouped
def metrics(rows,curves):
    r=np.array([v['regret'] for v in rows]);e=np.array([v['signed'] for v in curves]);s=np.array([v['sup'] for v in curves])
    return dict(starts=len(rows),hits=sum(v['correct'] for v in rows),regret_mean=r.mean(),regret_max=r.max(),
                within_one_percent=int((r<=.01).sum()),pulses=len(e),peak_mean=np.abs(e).mean(),
                peak_p95=np.quantile(abs(e),.95),peak_max=np.abs(e).max(),bias=e.mean(),wave_sup_mean=s.mean())
def finish(out,rows,cases):
    out.mkdir(parents=True,exist_ok=True)
    for k,v in rows.items():save_rows(out/(k+'.csv'),v)
    summary=[]
    for selection in ['all','quarter']:
        pick=lambda x:selection=='all' or x['phase']%4==0
        for keys in [('grid','model'),('grid','model','waveform'),('grid','model','case')]:
            ranks=to_groups((v for v in rows['rank'] if pick(v)), keys)
            errors=to_groups((v for v in rows['error'] if pick(v)),keys)
            for key,vals in ranks.items():
                item=dict(grid='',model='',waveform='',case='',selection=selection)
                item.update(zip(keys,key))
                summary.append(dict(**item,**metrics(vals,errors[key])))
    save_rows(out/'summary.csv',summary)
    lookup={(s['grid'],s['case'],s['phase']):s for s in rows['first_minimum']};pairs=[]
    for g,c in cases:
        if c['rotation']<0:continue
        neg=c['id'].replace('R+4','R-4')
        for i in range(16):
            a=lookup[g,neg,i];b=lookup[g,c['id'],i]
            def diff(k):return None if min(a[k],b[k])<0 else b[k]-a[k]
            pairs.append(dict(grid=g,positive_case=c['id'],negative_case=neg,phase=i,
                              direct_delta_samples=diff('direct'),pred_delta_samples=diff('pred')))
    if pairs:save_rows(out/'rotation_pairs.csv',pairs)
    return summary
