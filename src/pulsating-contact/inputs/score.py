"""Score independently switched histories and compare matched flow/material cases."""
import csv,json
from pathlib import Path
import numpy as np
from design import LAGS,make_case,phases
from storage import ROOT

TOL=1e-12
def first_max(values):
    """First index within the absolute tie tolerance of the maximum."""
    return (values>=values.max(axis=-1,keepdims=True)-TOL).argmax(axis=-1)

def combine(step,period,translated=False):
    count=step.shape[0];ans=np.repeat(step[:,None,:],len(LAGS),axis=1)
    for j,lag in enumerate(LAGS):
        n=round(lag*64);offset=0 if translated or count==1 else round(16*lag/period)
        assert translated or count==1 or abs(offset-16*lag/period)<1e-12
        ans[:,j,n:]-=np.roll(step,-offset,axis=0)[:,:-n]
    return ans

def forecast(c):
    with np.load(ROOT/'forecasts'/(c['id']+'.npz')) as z:return z['steps']

def predictors(c):
    full=forecast(c);p=c['period']
    yield 'material_phase',combine(full,p)
    if c['anchor']:return
    zero=make_case(c['width'],p,c['rotation'],c['capacity'],0,c['steady'])
    yield 'perfect_contact',combine(forecast(zero),p)
    yield 'initial_phase',combine(full,p,translated=True)
    fixed=make_case(c['width'],1,c['rotation'],c['capacity'],c['resistance'],True)
    yield 'steady',np.repeat(combine(forecast(fixed),1),len(phases(c)),axis=0)

def fields(grid,c):
    return dict(grid=grid,case=c['id'],width=c['width'],period=c['period'],rotation=c['rotation'],
                capacity=c['capacity'],resistance=c['resistance'],steady=c['steady'],anchor=c['anchor'])

def score_case(grid,c,y,table,validation):
    ref=y[:,1:];P=abs(ref).max(axis=-1);steps=y[:,0];m=P.max(axis=-1)
    if np.any(P<=0):raise ValueError('Nonpositive reference amplitude')
    kind=fields(grid,c);ix=np.arange(len(P));best=first_max(P);times=first_max(abs(ref))
    identity=float(abs(combine(steps,c['period'])-ref).max())
    validation.append(dict(**kind,kind='step_identity',error=identity,tolerance=3e-9))
    if c['anchor']:
        with np.load(ROOT/'anchors'/(grid+'.npz')) as z:
            err=float(abs(y[:,:,:193]-z['y']).max())
        validation.append(dict(**kind,kind='published_settings_replay',error=err,tolerance=3e-8))
    a3=abs(ref[:,:,:193]).max(axis=-1);k3=first_max(a3)
    for i in ix:
        vals=sorted(P[i],reverse=True)
        table['window'].append(dict(**kind,phase=int(i),best_3=LAGS[k3[i]],best_6=LAGS[best[i]],
            old_choice_loss=1-P[i,k3[i]]/m[i],peak_gain_3_to_6=m[i]/a3[i].max()-1,
            best_two_relative_gap=(vals[0]-vals[1])/vals[0],last_two_samples=int(np.sum(times[i]>=383)),
            after_3=int(np.sum(times[i]>192))))
    for name,yhat in predictors(c):
        phat=abs(yhat).max(axis=-1);chosen=first_max(phat);tmod=first_max(abs(yhat))
        for i in ix:
            table['choices'].append(dict(**kind,phase=int(i),model=name,best=LAGS[best[i]],selected=LAGS[chosen[i]],
                exact=int(best[i]==chosen[i]),loss=1-P[i,chosen[i]]/m[i],mean_are=float(abs(phat[i]/P[i]-1).mean())))
            for j,lag in enumerate(LAGS):
                table['pulses'].append(dict(**kind,phase=int(i),model=name,lag=lag,direct=P[i,j],predicted=phat[i,j],
                     signed_error=phat[i,j]/P[i,j]-1,time_ref=times[i,j]/64,time_hat=tmod[i,j]/64,
                     waveform_error=float(abs(ref[i,j]-yhat[i,j]).max())))
        if name=='material_phase':full=phat
    return P,full

def interactions(values,pairs,rows):
    coarse={}
    for grid,c in pairs:
        if c['steady'] or c['anchor'] or c['resistance']==0:continue
        w,t,r,cap,rc=(c[k] for k in ('width','period','rotation','capacity','resistance'))
        keys=[c,make_case(w,t,r,cap,0),make_case(w,1,r,cap,rc,True),make_case(w,1,r,cap,0,True)]
        matrices=[values[grid,x['id']] for x in keys]
        for label in ('fixed_0.75','best_tested'):
            effects=[];ratios=[]
            for method in range(2):
                a,b,d,e=[v[method][:,LAGS.index(.75)] if label=='fixed_0.75' else v[method].max(1) for v in matrices]
                effects.append(((a-b)-(d-e))/e)
                ratios.append((a/b,float(d[0]/e[0])))
            direct,pred=effects
            for i,v in enumerate(direct):
                key=(c['id'],label,i);delta=None;resolved=None
                if grid=='gpu32':coarse[key]=v
                else:
                    prior=coarse[key];delta=abs(v-prior)
                    resolved=int(prior*v>0 and abs(v)>.01 and abs(v)>2*delta)
                rows.append(dict(**fields(grid,c),phase=i,observable=label,interaction=v,predicted=pred[i],
                                 pulsatile_retained_fraction=ratios[0][0][i],steady_retained_fraction=ratios[0][1],
                                 fractional_difference=ratios[0][0][i]-ratios[0][1],
                                 predicted_fractional_difference=ratios[1][0][i]-ratios[1][1],
                                 fine_minus_main_abs=delta,resolved_on_two_grids=resolved))

def save_csv(dest,rows):
    if not rows:raise ValueError(f'empty table {dest}')
    with Path(dest).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)

def summary(rows):
    s={}
    for g in ('gpu32','gpu48'):
        out={};s[g]=out
        group=[r for r in rows['choices'] if r['grid']==g and not r['anchor'] and not r['steady'] and r['resistance']>0]
        for name in dict.fromkeys(r['model'] for r in group):
            part=[r for r in group if r['model']==name];loss=np.array([r['loss'] for r in part])
            out[name]=dict(phase_material_cases=len(part),exact=sum(r['exact'] for r in part),
                        within_1pct=int((loss<=.01+1e-12).sum()),worst_loss=float(max(loss)),
                        mean_abs_relative_amplitude_error=float(np.mean([r['mean_are'] for r in part])))
        primary=[r for r in rows['interactions'] if r['observable']=='fixed_0.75' and r['grid']==g]
        out['interaction']=dict(n=len(primary),min=float(min(r['interaction'] for r in primary)),max=float(max(r['interaction'] for r in primary)),
            resolved=sum(r['resolved_on_two_grids'] for r in primary) if g=='gpu48' else None)
    return s
