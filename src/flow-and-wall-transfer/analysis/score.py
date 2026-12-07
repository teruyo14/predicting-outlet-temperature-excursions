"""Score locked predictions against archived three-dimensional waveforms."""
from pathlib import Path
import sys,csv,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from design import *
from forecast import extrema
from reference import check,SENTINELS
def save(name,rows):
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def waveform(case,sign,name,grid,lock,directory='direct'):
    p=OUT/directory/(key(case)+f'_{sign:+d}_{name}_{grid}.npz')
    with np.load(p) as z:
        assert str(z['lock'])==lock and float(z['div'])<1e-8
        return z['t'],z['y'],float(z['lag'])
def category(e):return 'none' if e['ceiling']<=.23 else ('late' if D*max(e['pos'],e['neg'])>.23 else 'bounded')
def envlag(t,y,lag):
    # Include the trailing shifted response, as well as the initial single step.
    tt=np.arange(len(t)+int(np.ceil(lag/(t[1]-t[0])))+1)*(t[1]-t[0])
    return D*np.max(abs(np.interp(tt,t,y)-np.interp(tt-lag,t,y,left=0)))
def bands(t,y):
    scale=round(1/(160*(t[1]-t[0])));assert abs(scale*160*(t[1]-t[0])-1)<1e-8
    result=[0.]
    for i in range(1,641):
        n=i*scale
        result.append(D*max(np.max(abs(y[:n])),np.max(abs(y[n:]-y[:-n])),np.max(abs(y[-1]-y[-n:]))))
    return np.array(result)
def grid_changes(a,b):
    return max(abs(a['tp']-b['tp']),abs(a['tm']-b['tm'])),abs(a['lag']-b['lag']),abs(a['ceiling']-b['ceiling'])/a['ceiling']
def main():
    lock,doc=check();table={(r['case'],r['sign']):r for r in doc['rows']}
    rows=[];pairs=[];returns=[];grids=[];sent=[];bands_rows=[]
    for i,case in enumerate(cases()):
        two=[]
        for sgn in [-1,1]:
            r=table[key(case),sgn]
            with np.load(OUT/'predicted'/r['file']) as nf:t=nf['t'];ys={rank:nf[f'y{rank}'] for rank in [12,32]}
            tf,yf,_=waveform(case,sgn,'full','medium',lock);tg,yg,_=waveform(case,sgn,'split','medium',lock)
            F=extrema(tf,yf);G=extrema(tg,yg)
            assert max(abs(t[-1]-6),abs(tf[0]),abs(tg[0]))<1e-10
            frac=min(G['pos'],G['neg'])/(G['pos']+G['neg']);reference_band=bands(tg,yg)
            row=dict(case=key(case),group=case[-1],A=case[0],Re=case[1],R=sgn*case[2],c=case[3],K=case[4],alpha=case[5],clock=r['clock'],clock_h=r['marker_h'],t_full=F['tp'],split_tpos=G['tp'],split_tneg=G['tm'],lag=G['lag'],ceiling=G['ceiling'],weak=frac,bilateral=bool(frac>.01 and 0<min(G['tm'],G['tp']) and max(G['tm'],G['tp'])<tg[-1]),regime=category(G),full_tail=abs(yf[-1])/np.max(abs(yf)),split_tail=abs(yg[-1])/np.max(abs(yg)),extended=(tf[-1]>6 or tg[-1]>6))
            for rank in [12,32]:
                f=r[f'full{rank}'];g=r[f'split{rank}']
                assert abs(extrema(t,ys[rank][:,1])['ceiling']-g['ceiling'])<1e-12
                pred_band=bands(t,ys[rank][:,1]);ib=pred_band>.23;jb=reference_band>.23
                tag=str(rank);y=ys[rank]
                def nrmse(tt,v,sg):
                    idx=tt<=3;return float(np.sqrt(np.mean((np.interp(tt[idx],t,y[:,sg])-v[idx])**2))/np.max(abs(v)))
                row.update({k+tag:v for k,v in dict(t_full=f['tp'],split_tpos=g['tp'],split_tneg=g['tm'],lag=g['lag'],ceiling=g['ceiling'],regime=category(g),regret=max(0,1-envlag(tg,yg,g['lag'])/G['ceiling']),full_nrmse=nrmse(tf,yf,0),split_nrmse=nrmse(tg,yg,1),tp=int(np.sum(ib&jb)),fp=int(np.sum(ib&~jb)),fn=int(np.sum(~ib&jb)),tn=int(np.sum(~ib&~jb))).items()})
                if rank==32:
                    for j in range(641):bands_rows.append(dict(case=key(case),sign=sgn,lag=j/160,forecast=pred_band[j],direct=reference_band[j]))
            for profile,medium in [('full',F),('split',G)]:
                def compare(level):
                    tt,yy,_=waveform(case,sgn,profile,level,lock);other=extrema(tt,yy)
                    return dict(t_full_diff=abs(other['tp']-medium['tp']),lag_diff=abs(other['lag']-medium['lag']),P_rel_diff=abs(other['ceiling']/medium['ceiling']-1),change_regime=category(other)!=category(medium))
                for lev in (['coarse','fine'] if i in SENTINELS else ['coarse']):
                    grids.append(dict(case=key(case),sign=sgn,profile=profile,level=lev,**compare(lev)))
            if i in SENTINELS:
                tr,yr,l=waveform(case,sgn,'return','medium',lock)
                pred=np.interp(tr,tg,yg)-np.interp(tr-l,tg,yg,left=0)
                returns.append(dict(case=key(case),sign=sgn,rounded_lag=l,wave_error=np.max(abs(yr-pred)),direct_return_P=D*np.max(abs(yr)),oracle=G['ceiling'],regret=1-D*np.max(abs(yr))/G['ceiling']))
            two.append(row);rows.append(row)
        minus,plus=two
        p=dict(case=key(case),group=case[-1],Re=case[1],A=case[0],r=case[2],c=case[3],K=case[4])
        for name in ['t_full','clock','t_full12','t_full32']:p[name]=plus[name]-minus[name]
        p['carry']=.084375;p['tol']=max(.0125,.25*abs(p['t_full']))
        pairs.append(p)
    save('individual.csv',rows);save('pairs.csv',pairs);save('bands.csv',bands_rows);save('mesh.csv',grids);save('forced_returns.csv',returns)
    def fmean(v):return float(np.mean(v))
    stats={}
    for group in ['factorial','controls','all']:
        sel=lambda row:group=='all' or (row['group']=='factorial')==(group=='factorial')
        rs=list(filter(sel,rows));ps=list(filter(sel,pairs));sub={}
        for m in ['clock','t_full12','t_full32','carry']:
            err=np.array([p[m]-p['t_full'] for p in ps])
            sub[m]=dict(npairs=len(ps),gap_mae=fmean(abs(err)),gap_pass=int(np.sum(abs(err)<=[p['tol'] for p in ps])),order=sum(int(np.sign(p[m])==np.sign(p['t_full'])) for p in ps))
            if m!='carry':
                v=np.array([abs(r[m]-r['t_full']) for r in rs]);sub[m].update(time_mae=fmean(v),time_pass=int(np.sum(v<=.025)))
        for n in ['12','32']:
            v=np.array([abs(r['ceiling'+n]/r['ceiling']-1) for r in rs]);lag=np.array([abs(r['lag'+n]-r['lag']) for r in rs]);bil=np.array([r['bilateral'] for r in rs]);cs={k:sum(r[k+n] for r in rs) for k in ['tp','fp','fn','tn']};den=cs['tp']+cs['fp']+cs['fn']
            sub['split'+n]=dict(n=len(rs),P_pass=int((v<=.05).sum()),P_mare=fmean(v),P_max=max(v),lag_mae=fmean(lag),lag_pass=int((lag<=.05).sum()),bilateral=int(bil.sum()),strong_lag_pass=int((lag[bil]<=.05).sum()),strong_lag_mae=fmean(lag[bil]) if bil.any() else None,regime_pass=sum((r['regime']==r['regime'+n]) for r in rs),binary_pass=sum((r['ceiling']>.23)==(r['ceiling'+n]>.23) for r in rs),unsafe_false_safe=sum((r['ceiling']>.23) and (r['ceiling'+n]<=.23) for r in rs),regret_max=max(r['regret'+n] for r in rs),regret_mean=fmean([r['regret'+n] for r in rs]),region_iou=cs['tp']/den if den else None,point_agree=(cs['tp']+cs['tn'])/sum(cs.values()),full_nrmse=fmean([r['full_nrmse'+n] for r in rs]),split_nrmse=fmean([r['split_nrmse'+n] for r in rs]),regime_counts={k:sum(r['regime']==k for r in rs) for k in ['none','bounded','late']},**cs)
        stats[group]=sub
    (OUT/'summary.json').write_text(json.dumps(stats,indent=2,default=lambda val:val.item())+'\n')
    print(json.dumps(stats['all'],indent=2,default=lambda val:val.item()),flush=True)
if __name__=='__main__':main()

