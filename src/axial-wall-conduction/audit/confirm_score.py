from pathlib import Path
import sys,csv,json
import numpy as np
from confirm import check,CASES,OUT,wt,key,forecast
def evaluate():
    lock,doc=check();rows=[]
    for record in doc['rows']:
        c=next(x for x in CASES if key(x)==record['case'])
        for n in wt.PATTERNS:
            direct={}
            for g in ['coarse','medium','fine']:
                f=OUT/'direct'/(key(c)+f"_{record['sign']:+d}_{n}_{g}.npz")
                if not f.exists():
                    assert g=='fine' and not (n=='split' and (c[0],c[3]) in [(2.,.4),(4.,1.1)])
                    continue
                with np.load(f) as z:
                    assert str(z['lock'])==lock,direct
                    direct[g]=forecast.extrema(z['t'],z['y'])
            ref=direct['medium'];r=dict(A=c[0],Re0=c[1],R=record['sign']*c[2],c=c[3],K=c[4],profile=n,
                P=ref['ceiling'],lag=ref['lag'],P_coarse=direct['coarse']['ceiling'],P_fine=direct.get('fine',{}).get('ceiling',''))
            for rank in ['32','64']:
                p=record['predictions'][rank][n];r['rank'+rank]=p['ceiling']
                r['error'+rank]=p['ceiling']-r['P'];r['lagerror'+rank]=abs(p['lag']-ref['lag'])
                r['order'+rank]=bool((p['tp']<p['tm'])==(ref['tp']<ref['tm']))
            rows.append(r)
    assert len(rows)==16
    with (OUT/'scores.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    rep={}
    for k in ['32','64']:
        e=np.array([r['error'+k] for r in rows]);P=np.array([r['P'] for r in rows]);pred=P+e>.23;true=P>.23
        rep[k]=dict(mae=abs(e).mean(),mape=np.mean(abs(e)/P)*100,bias=e.mean(),positive=int((e>0).sum()),lag=np.mean([r['lagerror'+k] for r in rows]),order=sum(r['order'+k] for r in rows),TP=int((pred&true).sum()),TN=int((~pred&~true).sum()),FP=int((pred&~true).sum()),FN=int((~pred&true).sum()))
    rep.update(improved=sum(abs(r['error64'])<abs(r['error32']) for r in rows),range=[min(r['P'] for r in rows),max(r['P'] for r in rows)],coarse_medium=max(abs(r['P_coarse']-r['P']) for r in rows),medium_fine=max(abs(r['P_fine']-r['P']) for r in rows if r['P_fine']!=''),closest=min(abs(r['P']-.23) for r in rows))
    value=json.dumps(rep,indent=2,default=lambda x:x.item());(OUT/'score.json').write_text(value);print(value)
if __name__=='__main__':evaluate()
