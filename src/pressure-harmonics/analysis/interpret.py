"""Matched comparisons; no refitting. Run after rescore.py."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent/'derived'
rk=pd.read_csv(P/'rank.csv');err=pd.read_csv(P/'error.csv');ages=pd.read_csv(P/'peak_age.csv')
mesh=pd.read_csv(P/'mesh.csv');rot=pd.read_csv(P/'rotation_pairs.csv');single=pd.read_csv(P/'first_minimum.csv');onset=pd.read_csv(P/'onset.csv')
def to_num(x):
    if isinstance(x,np.generic):return x.item()
    raise ValueError(str(type(x)))
full=rk[rk.model=='phase'];fines=set(full[full.grid=='gpu48'].case)
sets={'cpu12':('cpu12',False),'gpu32':('gpu32',False),'cpu12_matched':('cpu12',True),'gpu32_matched':('gpu32',True),'gpu48':('gpu48',True)}
panels={}
for subset,(grid,restrict) in sets.items():
    use=lambda d:d[(d.grid==grid)&(d.case.isin(fines) if restrict else True)]
    x=use(rk);y=use(err);s=use(single);a=use(ages);o=use(onset)
    v=rot[(rot.grid==grid)&(rot.positive_case.isin(fines) if restrict else True)]
    core=x[x.model=='phase'];miss=core[core.correct==0];byflow=core.groupby('case')
    agebad=a[a.error_t0>1/64];stats={}
    for m,r in x.groupby('model'):
        e=y[y.model==m];ab=abs(e.signed);quarter=r[r.phase%4==0]
        stats[m]=dict(n=len(r),hits=r.correct.sum(),within1=(r.regret<=.01).sum(),mean_loss=r.regret.mean(),worst=r.regret.max(),
          mean_err=ab.mean(),median_err=ab.median(),p95_err=ab.quantile(.95),max_err=ab.max(),signed=e.signed.mean(),low=e.signed.min(),high=e.signed.max(),
          over=(e.signed>0).sum(),sup=e.sup.mean(),quarter_hits=quarter.correct.sum(),quarter_n=len(quarter),quarter_worst=quarter.regret.max())
    paired=x.pivot(index=['case','phase'],columns='model',values='correct')
    flow=c=byflow.correct.sum()
    panels[subset]=dict(models=stats,methods_both=((paired.phase==1)&(paired.discharge==1)).sum(),phase_only=((paired.phase==1)&(paired.discharge==0)).sum(),
        q_only=((paired.phase==0)&(paired.discharge==1)).sum(),neither=((paired.phase==0)&(paired.discharge==0)).sum(),flow_count=len(flow),flow_perfect=(flow==16).sum(),flow_within1=(byflow.regret.max()<=.01).sum(),flow_min=flow.min(),
        miss_count=len(miss),miss_runner_up=(miss.pred_choice_rank==2).sum(),miss_gap_median=miss.gap.median(),miss_gap_max=miss.gap.max(),
        first_n=len(s),first_within=(abs(s.direct-s.pred)<=1).sum(),first_mae=abs(s.direct-s.pred).mean()/64,step_max=abs(s.direct-s.pred).max()/64,
        paired=list(map(int,[(v.direct_delta_samples>0).sum(),(v.direct_delta_samples==0).sum(),(v.direct_delta_samples<0).sum()])),paired_correct=(np.sign(v.direct_delta_samples)==np.sign(v.pred_delta_samples)).sum(),
        pulse_n=len(a),pulse_within=len(a)-len(agebad),pulse_bad_flipped=agebad.sign_flip.sum(),pulse_same=len(agebad)-agebad.sign_flip.sum(),pulse_mae=a.error_t0.mean(),pulse_max=a.error_t0.max(),certified=a.certified.sum(),
        onset={int(d):dict(hits=oo.correct.sum(),worst=oo.regret.max()) for d,oo in o.groupby('delta')})
idx=['phase','paired_case']
r=rk[rk.grid=='gpu32'].copy();r['paired_case']=r.case.str.replace(r'_H(?:0|35)_','_H*_',regex=True)
harm=[];comparison=[]
for name,rr in r.groupby('model'):
    one=rr[rr.waveform=='sine'].set_index(idx).sort_index();two=rr[rr.waveform=='two_harmonics'].set_index(idx).sort_index()
    assert one.index.equals(two.index) and len(one)==512
    actual=one.best!=two.best;pred=one.lag!=two.lag;both=(one.lag==one.best)&(two.lag==two.best)
    harm.append(dict(model=name,pairs=len(one),changed=actual.sum(),unchanged=(~actual).sum(),detected=(pred&actual).sum(),false_alarms=(pred&~actual).sum(),both_lags_correct_when_changed=(both&actual).sum(),
                     both_lags_correct=both.sum(),harmonic_hits=two.correct.sum(),sine_hits=one.correct.sum()))
    if name=='phase':
        comparison=pd.DataFrame(dict(best_sine=one.best,best_harmonic=two.best,pred_sine=one.lag,pred_harmonic=two.lag,changed=actual,detected=pred)).reset_index()
pd.DataFrame(harm).to_csv(P/'harmonic_summary.csv',index=False);comparison.to_csv(P/'harmonic_pairs.csv',index=False)
mstats={}
for (lo,hi),m in mesh.groupby(['low','high']):
    mstats[lo+'_'+hi]=dict(n=len(m),changed=m.winner_changed.sum(),mean=m.mean_relative.mean(),peak=m.max_relative.max(),max_loss=m.loss_on_high.max(),
                         changed_records=m[m.winner_changed==1].to_dict('records'))
pd.DataFrame([{**dict(panel=k,model=m),**ss} for k,vs in panels.items() for m,ss in vs['models'].items()]).to_csv(P/'matched_scores.csv',index=False)
(P/'findings.json').write_text(json.dumps(dict(panels=panels,mesh=mstats,harmonics=harm),default=to_num,indent=2,allow_nan=False))
for k in ['gpu32','gpu32_matched','gpu48']:
 d=panels[k];print(k,{t:d[t] for t in ('phase_only','q_only','miss_runner_up','flow_min','first_within','step_max','pulse_mae','paired_correct')});print(d['models']['phase'])
print('harmonic',harm[:1],next(v for v in harm if v['model']=='phase'))
print('mesh',mstats['gpu32_gpu48'])
