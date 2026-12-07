from pathlib import Path
import sys,json,csv
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'parity'),str(ROOT/'near'),str(ROOT/'code')]
import parity_study as ps,stress
from forecast import extrema
from study import key,D
def csvout(p,rows):
    with p.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
def stats(x):return [min(x),max(x)]
def jsonout(p,data):
    txt=json.dumps(data,indent=2,default=lambda a:a.item());p.write_text(txt);print(txt)
def parity():
    lock,doc=ps.check();rows=[];leak=[];mixerr=[];balance=[];finechange=[]
    def field(row,load,grid):
        p=ps.OUT/'direct'/(key(row['case'])+'_'+load+'_'+grid+'.npz')
        with np.load(p) as z:
            assert str(z['lock'])==lock
            return {k:z[k].copy() for k in ('t','bulk','difference','left','right','beta')}
    for row in doc['rows']:
        c=row['case']
        with np.load(ps.OUT/'predicted'/row['file']) as z:t=z['t'];pe=z['even'];po=z['odd']
        fields={l:field(row,l,'medium') for l in ps.LOADS}
        for grid in ['coarse','medium']:
            e,o,m=(field(row,s,grid) for s in ps.LOADS)
            leak.append(max(np.max(abs(e['difference'])),np.max(abs(o['bulk']))))
            balance.append(abs(m['beta']-.5))
            mixerr.append(max(np.max(abs(m[k]-(e[k]+o[k])/np.sqrt(2))) for k in ('left','right','bulk','difference')))
        if c[0]==40:
            f=field(row,'odd','fine');finechange.append(abs(extrema(t,f['difference'])['ceiling']-extrema(t,fields['odd']['difference'])['ceiling']))
        for load,ch,pred in [('even','bulk',pe),('odd','difference',po),('mixed','bulk',pe/np.sqrt(2)),('mixed','left',(pe+po)/np.sqrt(2)),('mixed','right',(pe-po)/np.sqrt(2))]:
            true=fields[load][ch];ref=extrema(t,true);p=extrema(t,pred)
            rows.append(dict(L=c[0],depth=c[1],Pr=c[2],R=c[3],load=load,sensor=ch,P=ref['ceiling'],model=p['ceiling'],ape=100*abs(p['ceiling']-ref['ceiling'])/ref['ceiling'],lag=ref['lag'],lag_error=abs(ref['lag']-p['lag']),linfty=np.max(abs(pred-true))))
    csvout(ps.OUT/'scores.csv',rows)
    odd=[x for x in rows if x['load']=='odd'];bulk=[x for x in rows if x['load']=='mixed' and x['sensor']=='bulk'];left=[x for x in rows if x['sensor']=='left'];right=[x for x in rows if x['sensor']=='right']
    jsonout(ps.OUT/'score.json',dict(odd_P_range=stats([x['P'] for x in odd]),odd_mape=np.mean([x['ape'] for x in odd]),odd_maxape=max(x['ape'] for x in odd),odd_above23=sum(x['P']>.23 for x in odd),odd_fine_max=max(finechange),even_to_odd_or_odd_to_even=max(leak),direct_superposition=max(mixerr),half_discharge_error=max(balance),local_mape=np.mean([x['ape'] for x in left+right]),local_maxape=max(x['ape'] for x in left+right),local_signed_decisions=sum((x['P']>.23)==(x['model']>.23) for x in left+right),bulk_range=stats([x['P'] for x in bulk]),left_range=stats([x['P'] for x in left]),right_range=stats([x['P'] for x in right]),bulk_below_local_above=sum(b['P']<=.23 and max(l['P'],r['P'])>.23 for b,l,r in zip(bulk,left,right)),labels=[dict(L=b['L'],R=b['R'],bulk=b['P'],left=l['P'],right=r['P']) for b,l,r in zip(bulk,left,right)]))
def near():
    lock,d=stress.check();rows=[]
    for row in d['rows']:
        rec={k:row[k] for k in ['id','R','target','achieved','angle','P32','P64','guard','decision']}
        for g in ['medium','fine']:
            with np.load(stress.OUT/'direct'/(row['id']+'_'+g+'.npz')) as z:
                assert str(z['lock'])==lock;rec[g]=extrema(z['t'],z['y'])['ceiling']
        rec['raw_correct']=(rec['P64']>.23)==(rec['fine']>.23)
        rec['covered']=abs(rec['P64']-rec['fine'])<=rec['guard']
        rows.append(rec)
    csvout(stress.OUT/'scores.csv',rows)
    dec=[r for r in rows if r['decision']];wrong=[r for r in rows if not r['raw_correct']]
    jsonout(stress.OUT/'score.json',dict(targets=sum(r['achieved'] for r in rows),ref_above=sum(r['fine']>.23 for r in rows),raw_correct=8-len(wrong),declared=len(dec),deferred=8-len(dec),guarded_errors=sum((r['decision']==1)!=(r['fine']>.23) for r in dec),false_safe=sum(r['P64']<=.23<r['fine'] for r in rows),false_alarm=sum(r['P64']>.23>=r['fine'] for r in rows),grid_flips=sum((r['medium']>.23)!=(r['fine']>.23) for r in rows),coverage=sum(r['covered'] for r in rows),max_amplitude_error=max(abs(r['fine']-r['P64']) for r in rows),fine_range=stats([r['fine'] for r in rows]),wrong_cases=[r['id'] for r in wrong]))
if __name__=='__main__':
    {'parity':parity,'near':near}[sys.argv[1]]()

