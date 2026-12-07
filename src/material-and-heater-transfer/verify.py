from pathlib import Path
from tempfile import TemporaryDirectory
from itertools import product
import numpy as np,csv,sys,json,io,base64,zipfile
root=Path(__file__).resolve().parent;src=root
sys.path.insert(0,str(src))
from measure import amplitude,causal_peak
from experiment import D
rng=np.random.default_rng(9753)
# Independent knot-union brute force on nonmonotone and tied histories.
for n in (15,113):
 for test in range(6):
  t=np.arange(n);g=np.r_[0,rng.normal(size=n-1)]
  for q in list(rng.uniform(.001,n-1.001,35))+[1.,3.,float(n),float(n+10)]:
   z=np.unique(np.r_[t,t+q,0,n-1,n-1+q])
   exact=np.max(abs(np.interp(z,t,g)-np.interp(z-q,t,g)))
   assert abs(causal_peak(g,q)-exact)<1e-12
read=lambda n:list(csv.DictReader((src/(n+'.csv')).open()))
c,w,p,b,v,h=[read(n) for n in ('cases','widths','predictions','direct','material_direct','clock')]
assert len(c)==144 and len(w)==1008 and len(b)==12 and len(v)==36 and len(h)==126
cc=[x for x in c if x['nx']=='96']
assert sum(x['threshold_exceeded']=='True' for x in cc)==51
assert sum(float(x['single_peak'])>.23 for x in cc)==8
assert max(abs(float(x['endpoint'])) for x in cc)<5.8e-8
assert all(float(x['t_min'])<float(x['t_max']) for x in cc)
assert max(float(x['maxerr']) for x in b+v)<3.6e-15
hold=[x for x in p if x['method']=='log_interpolation'];assert len(hold)==36 and sum(x['peak_class_correct']=='True' for x in hold)==35
assert max(float(x['regret_pct']) for x in hold)<.0071
for x in v:
 y=next(t for t in hold if all(t[k]==x[k] for k in ('R','c','k','split')))
 assert abs(float(y['attained'])-float(x['direct_peak']))<4e-15
assert [sum(x['bounded']=='False' and x['margin']==str(m) and x['nx']=='96' for x in w) for m in (.001,.01,.08)]==[0,2,18]
maps={(x['R'],x['c'],x['split'],x['margin']):x for x in w if x['k']=='40' and x['nx']=='96'}
assert all(x['bounded']==maps[(x['R'],x['c'],x['split'],x['margin'])]['bounded'] for x in h)
books=list(root.glob('*.ipynb'))
if books:
 nb=json.loads(books[0].read_text())
 for cell in nb['cells']:
  if cell['cell_type']=='code':compile(''.join(cell['source']),'cell','exec')
 with TemporaryDirectory() as tmp:
  body=''.join(nb['cells'][3]['source'])
  old=Path.cwd(); import os
  os.chdir(tmp)
  try:exec(body,{'Path':Path,'sys':sys})
  finally:os.chdir(old)
  for f in (Path(tmp)/'prfluids_gpu_source').iterdir():
   assert f.read_bytes()==(src/f.name).read_bytes(),f.name
 from gpu_study import configuration
 assert len(configuration())==360 and len(set(configuration()))==360
print('Verified CPU tables, independent interpolation at every knot, concentration counts, GPU notebook integrity and its design.')
