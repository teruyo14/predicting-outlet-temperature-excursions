"""Recompute all scores directly from the archived trajectories and frozen predictions."""
import sys,json,csv,hashlib
from pathlib import Path
import numpy as np
from flow import ROOT
MOD=['primary','secondary','carry','equal']
def save(p,rows):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def get(root,a,r,s,level,expected):
    path=root/'results/heat'/f'A{a:g}_R{r:+d}_S{s:+d}_{level}.npz'
    with np.load(path) as z:
        assert str(z['lock'])==expected and abs(z['div'])<1e-8
        g,t=z['g'],z['time'];i=g.argmax()
        q=float(t[i]+(t[1]-t[0])*.5*(g[i-1]-g[i+1])/(g[i-1]-2*g[i]+g[i+1]))
        assert abs(q-z['peak'])<1e-12
        return q,float(z['sampled']),float(z['g'].max()),float(z['end_ratio']),bool(z['extended'])
def main():
    rows=[];mom=[];raw=[];control=[];cal={};res={}
    src=list(csv.DictReader((ROOT/'results/resolution_check.csv').open()))
    sensitivity={(float(x['A']),int(x['R'])):x for x in src}
    for phase,root in [('A',ROOT),('B',ROOT/'replication')]:
        p=root/'results/prediction_lock.json';sha=hashlib.sha256(p.read_bytes()).hexdigest()
        assert sha==(p.parent/'prediction_lock.sha256').read_text().split()[0]
        spec=json.loads(p.read_text());frozen={(x['A'],x['R']):x for x in spec['rows']}
        for name,h in spec['scripts'].items():assert hashlib.sha256((root/'study'/name).read_bytes()).hexdigest()==h
        for name,h in spec['fields'].items():assert hashlib.sha256((root/'results/flows'/name).read_bytes()).hexdigest()==h
        for f in (root/'results/flows').glob('*.npz'):
            with np.load(f) as z:mom.append(json.loads(str(z['metadata'])))
        for a in sorted({a for a,r in frozen}):
            y={}
            for lev in ['coarse','fine','finest']:
                for r in [-4,4]:
                    t,ts,ymax,tail,ex=get(root,a,r,r,lev,sha)
                    y[(lev,r)]=t
                    raw.append(dict(panel=phase,A=a,R=r,level=lev,peak_time=t,sampled=ts,peak_height=ymax,tail=tail,extended=ex))
            delta=lambda l:y[(l,4)]-y[(l,-4)]
            row=dict(panel=phase,A=a,tm=y['finest',-4],tp=y['finest',4],observed=delta('finest'),coarse=delta('coarse'),fine=delta('fine'))
            row['tolerance']=max(.0125,.25*abs(row['observed']))
            row['delta_mesh_change']=abs(row['observed']-row['fine'])
            row['resolved']=bool((row['observed']*row['fine']>0) and abs(row['observed'])>2*row['delta_mesh_change']+1/640)
            for m in MOD:
                xm,xp=frozen[a,-4][m],frozen[a,4][m];dg=xp-xm
                if m=='equal' and abs(dg)<1e-12: dg=0.0  # Equal discharge is a tie to round-off.
                row.update({m:dg,m+'_minus':xm,m+'_plus':xp,m+'_err':dg-row['observed'],m+'_pass':abs(dg-row['observed'])<=row['tolerance']})
                if m in ('primary','secondary'):
                    row[m+'_h48']=float(sensitivity[a,4][m])-float(sensitivity[a,-4][m])
            if a==3:cal=row
            else:rows.append(row)
            if a in [1.,6.]:
                times={(r,s):get(root,a,r,s,'fine',sha)[0] for r in [-4,4] for s in [-4,0,4]}
                sec=np.mean([times[r,4]-times[r,-4] for r in [-4,4]])
                axial=np.mean([times[4,s]-times[-4,s] for s in [-4,4]])
                assert abs(sec+axial-delta('fine'))<1e-9
                control.append(dict(A=a,physical_gap=delta('fine'),transverse=sec,axial=axial,no_cross_gap=times[4,0]-times[-4,0], **{f'ax{r:+}_sec{s:+}':v for (r,s),v in times.items()}))
    rows.sort(key=lambda x:(x['panel'],x['A']))
    for phase in ['A','B','all']:
        rr=[r for r in rows if phase=='all' or r['panel']==phase];n=len(rr)
        res[phase]={}
        for m in MOD:
            errs=np.array([r[m+'_err'] for r in rr])
            ea=np.array([[r[m+'_minus']-r['tm'],r[m+'_plus']-r['tp']] for r in rr])
            res[phase][m]=dict(gap_mae=np.mean(abs(errs)),max_gap_error=max(abs(errs)),absolute_time_mae=np.mean(abs(ea)),max_absolute_time_error=np.max(abs(ea)),pass_count=sum(r[m+'_pass'] for r in rr),order_count=sum(np.sign(r[m])==np.sign(r['observed']) for r in rr).item(),n=n)
    save(ROOT/'results/scores.csv',rows);save(ROOT/'results/peak_grid_check.csv',raw);save(ROOT/'results/exchange.csv',control);save(ROOT/'results/flow_checks.csv',sorted(mom,key=lambda x:(x['aspect'],x['h'],x['rotation'])))
    out=dict(metrics=res,reference=cal,max_grid_gap=max(r['delta_mesh_change'] for r in rows),all_resolved=all(r['resolved'] for r in rows),
             max_sample_refinement=max(abs(r['peak_time']-r['sampled']) for r in raw),max_tail=max(r['tail'] for r in raw),extensions=sum(r['extended'] for r in raw),
             sensitivity={m:max(abs(r[m]-r[m+'_h48']) for r in rows) for m in ['primary','secondary']},exchange=control,
             flow_div_max=max(x['div'] for x in mom),flow_residual_max=max(x['residual'] for x in mom),zero_bulk_error=max(abs(x['bulk']-1) for x in mom if x['rotation']==0))
    (ROOT/'results/summary.json').write_text(json.dumps(out,indent=2)+'\n')
    print('all direction resolved',out['all_resolved'],'grid',out['max_grid_gap'])
    for phase in res:
        print(phase,res[phase])
if __name__=='__main__':main()
