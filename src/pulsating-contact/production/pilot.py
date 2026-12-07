from pathlib import Path
import json,csv,sys,subprocess
from concurrent.futures import ThreadPoolExecutor
p=Path(__file__).resolve().parents[1];root=p/'bundle';sys.path.insert(0,str(root/'code'))
from design import make_case,configure
from storage import sha
lock=root/'FORECASTS.json';meta=json.loads(lock.read_text())
if len(sys.argv)>1:
    grid,regime,rc=sys.argv[1:];steady=regime=='steady';c=make_case(2,1,-4,1.2,float(rc),steady)
    flow=configure(c,p/'build/pilot_cache')
    import numpy as np
    from reference import coefficients,cpu_trace
    file='forecasts/'+c['id']+'.npz';assert sha(root/file)==meta['files'][file]
    with np.load(root/file) as z:pred=z['steps']
    cf=coefficients(flow,grid);src=np.array([7,.25,.75,1.50]);checks=[]
    for i in ([0] if steady else [0,8]):
        direct=np.stack([cpu_trace(flow,grid,cf,i,lag) for lag in src])
        np.savez_compressed(p/'build'/f'pilot_{grid}_{c["id"]}_{i:02d}.npz',y=direct)
        for j,lag in enumerate(src[1:],1):
            first=pred[i].copy();offset=round(64*lag)
            first[offset:]-=pred[0 if steady else (i+round(16*lag))%16,:-offset]
            checks.append(dict(grid=grid,regime=regime,resistance=rc,phase=i,lag=lag,
                      direct=float(abs(direct[j]).max()),forecast=float(abs(first).max()),
                      error_pct=100*float(abs(first).max()/abs(direct[j]).max()-1),
                      late=int(abs(direct[j]).argmax()>192)))
    out=p/'build'/f'pilot_{grid}_{c["id"]}.csv'
    with out.open('w') as f:
        w=csv.DictWriter(f,fieldnames=checks[0]);w.writeheader();w.writerows(checks)
    print(grid,c['id'],flush=True)
else:
    jobs=[(g,s,r) for g in ['coarse','medium'] for s in ['steady','pulse'] for r in ['0','.5']]
    with ThreadPoolExecutor(4) as ex:list(ex.map(lambda a:subprocess.run([sys.executable,__file__,*a],check=True),jobs))
