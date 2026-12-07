from pathlib import Path
import csv,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from design import OUT,key
from wall_test import CASES,PATTERNS
from forecast import extrema
from reference import check
def score():
    lock,doc=check()
    rows=[]
    for row in doc['rows']:
        case=next(c for c in CASES if key(c)==row['case']);a,re,r,c,k,alpha,_=case
        for name in PATTERNS:
            base=dict(A=a,Re=re,R=row['sign']*r,c=c,K=k,profile=name)
            pred={mode:row['predictions'][mode][name] for mode in ['off','on']}
            direct={}
            for grid in ('coarse','medium','fine'):
                p=OUT/'direct'/(row['case']+f"_{row['sign']:+d}_{name}_{grid}.npz")
                if not p.exists():
                    assert grid=='fine' and not ((a,k) in [(2.5,10),(3.5,40)] and name=='threequarter')
                    continue
                with np.load(p) as z:
                    assert str(z['lock'])==lock
                    direct[grid]=extrema(z['t'],z['y'])
            d=direct['medium']
            result=dict(**base,P_ref=d['ceiling'],lag_ref=d['lag'],P_coarse=direct['coarse']['ceiling'],P_fine=direct.get('fine',{}).get('ceiling',''))
            for m,z in pred.items():
                result.update({m:z['ceiling'],m+'_error':z['ceiling']-d['ceiling'],m+'_lag_error':abs(z['lag']-d['lag']),
                    m+'_order':bool((z['tp']<z['tm'])==(d['tp']<d['tm'])),m+'_decision':bool((z['ceiling']>.23)==(d['ceiling']>.23))})
            rows.append(result)
    assert len(rows)==16
    with (OUT/'scores.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    report={}
    for m in ['off','on']:
        errors=np.array([r[m+'_error'] for r in rows]);p=np.array([r['P_ref'] for r in rows])
        report[m]=dict(MAE=np.abs(errors).mean(),bias=errors.mean(),MAPE=100*np.mean(abs(errors)/p),max_abs=max(abs(errors)),positive=int((errors>0).sum()),MAE_lag=np.mean([r[m+'_lag_error'] for r in rows]),order=sum(r[m+'_order'] for r in rows),decisions=sum(r[m+'_decision'] for r in rows))
    report.update(n=16,medium_exceed=sum(r['P_ref']>.23 for r in rows),improved=sum(abs(r['on_error'])<abs(r['off_error']) for r in rows),P_lower=sum(r['on']<r['off'] for r in rows),coarse_medium=max(abs(r['P_coarse']-r['P_ref']) for r in rows),medium_fine=max(abs(r['P_fine']-r['P_ref']) for r in rows if r['P_fine']!=''),n_fine=sum(r['P_fine']!='' for r in rows),near=min(abs(r['P_ref']-.23) for r in rows),reference_range=[min(r['P_ref'] for r in rows),max(r['P_ref'] for r in rows)])
    (OUT/'score.json').write_text(json.dumps(report,indent=2,default=lambda x:x.item()));print(json.dumps(report,indent=2,default=lambda x:x.item()))
if __name__=='__main__':score()
