"""Tabulate truncation and wall conduction tests, heater transfer and capacity identifiability."""
from score import *
from shape_transfer import SH
def main():
    lock,records=check();rows=[];shapes=[];widths=[];effects=[]
    for idx in SENTINELS:
        case=cases()[idx]
        for sign in [-1,1]:
            reg=next(r for r in records['rows'] if r['case']==key(case) and r['sign']==sign)
            t,y,_=waveform(case,sign,'split','medium',lock);G=extrema(t,y)
            tt,yy,_=waveform(case,sign,'split','medium',lock,'audit');A=extrema(tt,yy)
            with np.load(OUT/'audit'/(key(case)+f'_{sign:+d}_rank64.npz')) as f:Z=extrema(f['t'],f['y'][:,1])
            B=reg['split32']
            rows.append(dict(case=key(case),sign=sign,P=G['ceiling'],no_axial=A['ceiling'],rank32=B['ceiling'],rank64=Z['ceiling'],lag=G['lag'],no_axial_lag=A['lag'],rank32_lag=B['lag'],rank64_lag=Z['lag'],no_axial_tp=A['tp'],no_axial_tm=A['tm'],tp=G['tp'],tm=G['tm'],rank32_tp=B['tp'],rank32_tm=B['tm'],rank64_tp=Z['tp'],rank64_tm=Z['tm']))
    save('audit.csv',rows)
    p=SH/'prediction_lock.json';h=sha(p);doc=json.loads(p.read_text())
    assert h==(SH/'prediction_lock.sha256').read_text().split()[0] and doc['parent']==lock and sha(SH/'protocol.md')==doc['protocol'] and sha(ROOT/'analysis/shape_transfer.py')==doc['script']
    for r in doc['rows']:
        case=cases()[r['i']];sgn=r['sign'];name=r['profile']
        q=SH/'predicted'/r['path'];assert sha(q)==r['sha']
        with np.load(q) as f:xp,yhat=f['t'],f['y']
        def loadg(level):
            with np.load(SH/'direct'/(key(case)+f'_{sgn:+d}_{name}_{level}.npz')) as f:
                assert str(f['lock'])==h
                return f['t'],f['y']
        t,y=loadg('medium');G=extrema(t,y);tc,yc=loadg('coarse');Gc=extrema(tc,yc)
        hats=bands(xp,yhat)>.23;refs=bands(t,y)>.23;idx=t<=3
        weak=min(G['pos'],G['neg'])/(G['pos']+G['neg'])
        shapes.append(dict(case=key(case),profile=name,sign=sgn,lag=G['lag'],pred_lag=r['lag'],lagerr=abs(G['lag']-r['lag']),P=G['ceiling'],pred_P=r['ceiling'],P_relerr=r['ceiling']/G['ceiling']-1,weak=weak,bilateral=bool(weak>.01 and 0<min(G['tm'],G['tp']) and max(G['tm'],G['tp'])<t[-1]),regime=category(G),pred_regime=category(r),regret=max(0,1-envlag(t,y,r['lag'])/G['ceiling']),lag_mesh=abs(G['lag']-Gc['lag']),P_mesh=abs(G['ceiling']/Gc['ceiling']-1),regime_mesh_changed=category(G)!=category(Gc),NRMSE=np.sqrt(np.mean((np.interp(t[idx],xp,yhat)-y[idx])**2))/np.max(abs(y)),tp=int(sum(hats&refs)),fp=int(sum(hats&~refs)),fn=int(sum(~hats&refs)),tn=int(sum(~hats&~refs))))
    save('shape_scores.csv',shapes)
    individuals=list(csv.DictReader((OUT/'individual.csv').open()))
    factorial=[r for r in individuals if r['group']=='factorial']
    for r in factorial:
        if float(r['c'])!=.15:continue
        high=next(v for v in factorial if all(v[k]==r[k] for k in ['A','Re','R']) and float(v['c'])==.9)
        effects.append(dict(A=r['A'],Re=r['Re'],R=r['R'],clock_difference=float(high['clock'])-float(r['clock']),time_shift=float(high['t_full'])-float(r['t_full']),predicted_shift=float(high['t_full32'])-float(r['t_full32']),P_shift=float(high['ceiling'])-float(r['ceiling'])))
    save('capacity_pairs.csv',effects)
    summary=dict(capacity_absolute_floor=np.mean([abs(r['time_shift'])*.5 for r in effects]),capacity_shift_range=[min(r['time_shift'] for r in effects),max(r['time_shift'] for r in effects)],capacity_shift_mae=np.mean([abs(r['time_shift']-r['predicted_shift']) for r in effects]),audit_P_relmax=max(abs(r['no_axial']/r['P']-1) for r in rows),audit_lag_diffmax=max(abs(r['no_axial_lag']-r['lag']) for r in rows),rank32_P_mae_noax=np.mean([abs(r['rank32']-r['no_axial']) for r in rows]),rank64_P_mae_noax=np.mean([abs(r['rank64']-r['no_axial']) for r in rows]),audit_rank_P_diffmax=max(abs(r['rank64']/r['rank32']-1) for r in rows),shapes_P_pass=sum(abs(r['P_relerr'])<=.05 for r in shapes),shapes_lag_pass=sum(r['lagerr']<=.05 for r in shapes),shape_P_mean=np.mean([abs(r['P_relerr']) for r in shapes]),shape_lag_mean=np.mean([r['lagerr'] for r in shapes]),shape_regime=sum(r['regime']==r['pred_regime'] for r in shapes),shape_binary=sum((r['P']>.23)==(r['pred_P']>.23) for r in shapes),shape_max_regret=max(r['regret'] for r in shapes),shape_weak_count=sum(not r['bilateral'] for r in shapes))
    cs={k:sum(r[k] for r in shapes) for k in ['tp','fp','fn','tn']}
    summary['shape_iou']=cs['tp']/(cs['tp']+cs['fp']+cs['fn'])
    (OUT/'extra_summary.json').write_text(json.dumps(summary,indent=2,default=lambda val:val.item())+'\n');print(json.dumps(summary,indent=2,default=lambda val:val.item()))
if __name__=='__main__':main()

