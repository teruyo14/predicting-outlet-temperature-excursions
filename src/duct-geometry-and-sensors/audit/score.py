"""Score signed waveforms, transfer of the maximizing lag, guard decisions and grid differences."""
from pathlib import Path
import csv,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from study import check,OUT,D,NAMES,HORIZON,extrema
def save(name,rows):
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def summarize():
    lock,doc=check();records=[];decisions=[];pairs=[];bounds=[];hist=[];nt=HORIZON*320+1
    def get(row,n,g):
        with np.load(OUT/'direct'/(row['key']+'_'+n+'_'+g+'.npz')) as z:
            assert str(z['lock'])==lock
            return z['t'].copy(),z['y'].copy(),float(z['lag'])
    for item in doc['rows']:
        length,depth,pr,r=item['case'];param=dict(L=length,depth=depth,Pr=pr,R=r)
        with np.load(OUT/'predicted'/item['file']) as z:t=z['t'];a=z['rank32'];b=z['rank64']
        assert len(t)==nt
        for j,name in enumerate(NAMES):
            tr,whole,_=get(item,name,'medium');ref=whole[:nt];assert np.allclose(tr[:nt],t,rtol=0,atol=2e-15)
            tc,co,_=get(item,name,'coarse');co=co[:nt];assert np.allclose(tc[:nt],t,rtol=0,atol=2e-15)
            direct=extrema(t,ref);coarse=extrema(t,co)
            preds=[item['scores'][s][name] for s in ['32','64']]
            row=dict(**param,shape=name,P=direct['ceiling'],lag=direct['lag'],tp=direct['tp'],coarse=coarse['ceiling'],
                fine='',fine_tp='',extended=len(whole)>nt,horizon_change=abs(extrema(tr,whole)['ceiling']-direct['ceiling']))
            if (OUT/'direct'/(item['key']+'_'+name+'_fine.npz')).is_file():
                tf,y,_=get(item,name,'fine');f=extrema(tf[:nt],y[:nt]);row.update(fine=f['ceiling'],fine_tp=f['tp'])
            for i,s in enumerate(['32','64']):
                p=preds[i];row['P'+s]=p['ceiling'];row['lag'+s]=p['lag'];row['tp'+s]=p['tp']
            records.append(row)
            if name=='split':
                guard=item['guard'];P=preds[1]['ceiling']
                for limit in [.18,.20,.23,.26,.30]:
                    decision=1 if P-guard>limit else (-1 if P+guard<limit else 0)
                    decisions.append(dict(**param,limit=limit,guard=guard,P_model=P,P_ref=direct['ceiling'],P_coarse=coarse['ceiling'],decision=decision,truth=int(direct['ceiling']>limit),correct=(decision==1)==(direct['ceiling']>limit) if decision else '',coarse_agrees=(decision==1)==(coarse['ceiling']>limit) if decision else ''))
                rt,yr,lag=get(item,'return','medium');unitpeak=np.max(abs(yr[:nt]));actual=D*unitpeak
                # Score the exact knot-defined optimum and the interpolated curve at its best knot lag.
                q=abs(int(b[:,j].argmax())-int(b[:,j].argmin()));coords=np.arange(nt)
                shifted=np.interp(coords-q,coords,ref,left=0,right=ref[-1])
                tail=ref[-1]-ref[nt-q:] if q else [0.]
                achieved=D*max(np.max(abs(ref-shifted)),np.max(abs(tail)))
                Pref=D*np.ptp(ref);Pmod=D*np.ptp(b[:,j]);oscerr=D*np.ptp(b[:,j]-ref)
                assert abs(Pref-Pmod)<=oscerr+2e-14 and Pref-achieved<=2*oscerr+2e-14
                recon=np.interp(rt,t,ref)-np.interp(rt-lag,t,ref,left=0,right=ref[-1])
                # Compare the primary horizon as actual returns are rounded to the native grid.
                bounds.append(dict(**param,guard=guard,covered=abs(P-direct['ceiling'])<=guard,coarse_covered=abs(P-coarse['ceiling'])<=guard,
                    waveform_bound=oscerr,amplitude_error=abs(Pref-Pmod),knot_lag=q/320,regret=Pref-achieved,
                    direct_lag=lag,return_P=actual,direct_fraction=actual/Pref,reconstruction_error=max(abs(yr[:nt]-recon[:nt])),ref_signed_error=P-direct['ceiling']))
        for n,g in [(n,g) for n in ['full','split','return'] for g in (['medium'] if n=='return' else ['coarse','medium']+(['fine'] if (length,depth,pr) in [(25,.4,40),(75,.1,10)] else []))]:
            th,y,_=get(item,n,g);hist.append(dict(**param,shape=n,grid=g,extended=len(y)>nt,max_after_primary=np.max(abs(y[nt:])) if len(y)>nt else 0.))
    full=[x for x in records if x['shape']=='full'];split=[x for x in records if x['shape']=='split']
    for lo in full:
        if lo['R']>0:continue
        hi=next(x for x in full if (x['L'],x['depth'],x['Pr'],x['R'])==(lo['L'],lo['depth'],lo['Pr'],4))
        pairs.append(dict(L=lo['L'],depth=lo['depth'],Pr=lo['Pr'],gap=hi['tp']-lo['tp'],gap32=hi['tp32']-lo['tp32'],gap64=hi['tp64']-lo['tp64']))
    save('scores.csv',records);save('gaps.csv',pairs);save('decisions.csv',decisions);save('return_and_bound.csv',bounds);save('history_windows.csv',hist)
    rep={}
    for s in ['32','64']:
        e=np.array([v['P'+s]-v['P'] for v in split]);p=np.array([v['P'] for v in split]);eg=np.array([v['gap'+s]-v['gap'] for v in pairs])
        rep[s]=dict(mae=abs(e).mean(),mape=(100*abs(e)/p).mean(),max_ape=max(100*abs(e)/p),positive=int(sum(e>0)),lag_mae=np.mean([abs(v['lag'+s]-v['lag']) for v in split]),tp_mae=np.mean([abs(v['tp'+s]-v['tp']) for v in full]),gap_mae=abs(eg).mean(),gap_sign=sum(np.sign(v['gap'+s])==np.sign(v['gap']) for v in pairs),binary_correct=sum((v['P'+s]>.23)==(v['P']>.23) for v in split))
    def decision_stats(rows):
        classified=[v for v in rows if v['decision']]
        return dict(n=len(rows),declared=len(classified),deferred=len(rows)-len(classified),errors=sum(not v['correct'] for v in classified),coarse_errors=sum(not v['coarse_agrees'] for v in classified))
    floor=[]
    for lo in full:
        if lo['depth']!=.1:continue
        hi=next(x for x in full if (x['L'],x['depth'],x['Pr'],x['R'])==(lo['L'],.4,lo['Pr'],lo['R']))
        floor.append(abs(hi['tp']-lo['tp']))
    fn=[v for v in records if v['fine']!=''];fns=[v for v in fn if v['shape']=='split']
    rep.update(guard=decision_stats(decisions),guard23=decision_stats([v for v in decisions if v['limit']==.23]),covered=sum(v['covered'] for v in bounds),coarse_covered=sum(v['coarse_covered'] for v in bounds),guard_limits=[min(v['guard'] for v in bounds),max(v['guard'] for v in bounds)],gaps=[min(v['gap'] for v in pairs),max(v['gap'] for v in pairs)],positive_gaps=sum(v['gap']>0 for v in pairs),return_min=min(v['direct_fraction'] for v in bounds),return_max=max(v['direct_fraction'] for v in bounds),return_reconstruction_max=max(v['reconstruction_error'] for v in bounds),wave_bound_max=max(v['waveform_bound'] for v in bounds),regret_max=max(v['regret'] for v in bounds),P_range=[min(v['P'] for v in split),max(v['P'] for v in split)],exceed23=sum(v['P']>.23 for v in split),best_improved=sum(abs(v['P64']-v['P'])<abs(v['P32']-v['P']) for v in split),coarse_medium=max(abs(v['P']-v['coarse']) for v in split),medium_fine=max(abs(v['P']-v['fine']) for v in fns),fine_tp=max(abs(v['tp']-v['fine_tp']) for v in fn if v['shape']=='full'),extended=sum(v['extended'] for v in hist),checks=len(hist),extended_P_change=max(v['horizon_change'] for v in records),wall_shift=[min(floor),max(floor)],wall_blind_mae_floor=np.mean(floor)/2)
    out=json.dumps(rep,indent=2,default=lambda v:v.item());(OUT/'score.json').write_text(out);print(out)
if __name__=='__main__':summarize()

