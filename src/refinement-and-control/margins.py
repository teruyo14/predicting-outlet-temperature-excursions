"""Paired mesh margins, periodic operating point, and variation of normalized axial velocity."""
from pathlib import Path
from zipfile import ZipFile
import numpy as np,pandas as pd,sys,json
out=Path(__file__).resolve().parent;r=out.parent
with ZipFile(r/'revision68/build/original/transport-gpu/PRFluids_Transport_GPU_Results.zip') as z:t=pd.read_csv(z.open('cases.csv'))
key=['R','c','k','split'];t=t[t['sub']==2];m=t[t.nx==128].merge(t[t.nx==192],on=key,validate='one_to_one',suffixes=('_c','_f'));assert len(m)==180;report={}
for q in ['peak','single_peak']:
    a=m[q+'_c'];b=m[q+'_f'];g=abs(b-.23);s=abs(b-a);test=g<=s
    report[q]=dict(min_margin=g.min(),within_shift=int(test.sum()),within_twice=int((g<=2*s).sum()),closest=m.loc[g.idxmin(),key+[q+'_c',q+'_f']].to_dict(),closest_shift=float(s.loc[g.idxmin()]),max_shift=s.max())
    m[q+'_margin']=b-.23;m[q+'_mesh_shift']=b-a
    assert ((a>.23)==(b>.23)).all()
m[key+['peak_f','peak_margin','peak_mesh_shift','single_peak_f','single_peak_margin','single_peak_mesh_shift']].to_csv(out/'stationary_margins.csv',index=False)
a=pd.read_csv(r/'revision75/analysis/derived/peak_age.csv');a=a[a.grid=='gpu32'];v=a.direct_value.abs();p=a.pred_value.abs();assert len(v)==9216
report['periodic']=dict(actual=int((v>.23).sum()),fp=int(((p>.23)&(v<=.23)).sum()),fn=int(((p<=.23)&(v>.23)).sum()),over=int((p>v).sum()),bias=100*(p/v-1).mean())
sys.path.insert(0,str(r/'revision74/bundle/code'));from design import CASES
rows=[]
for c in CASES:
 with np.load(next((r/'revision74/build/cache'/c['id']/'orbits').glob('*_h16_n64.npz'))) as f:u=f['u']
 q=u.mean((1,2));shape=u.mean(0)/q.mean();deviation=np.linalg.norm((u/q[:,None,None]-shape).reshape(len(q),-1),axis=1)/np.linalg.norm(shape)
 rows.append(dict(case=c['id'],maximum=float(deviation.max()),rms=float(np.sqrt(np.mean(deviation**2)))))
pd.DataFrame(rows).to_csv(out/'velocity_shape.csv',index=False);report['shape_max']=max(v['maximum'] for v in rows)
s=pd.read_csv(r/'revision67/experiment/results/scores.csv');s=s[s['shape']=='split'].copy()
for n in ['P32','P64']:
    e=100*(s[n]/s.P-1);report[n]=dict(min=e.min(),max=e.max(),worst=s.loc[e.abs().idxmax(),['L','depth','Pr','R']].to_dict())
(out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
