"""Post-hoc grid check of the only negative sampled rotation delay on the h12 panel."""
from pathlib import Path
import sys,os,json,subprocess
from concurrent.futures import ThreadPoolExecutor
r=Path(__file__).resolve().parents[1];sys.path.insert(0,str(r/'bundle/code'))
from design import BY_ID
from records import check_lock,commit
from context74 import configure
from score74 import trough
import numpy as np
out=r/'build/dense';out.mkdir(exist_ok=True)
if len(sys.argv)==3:
    grid,rotation=sys.argv[1:];c=BY_ID['A4_P2_Re9_E45_H0_R'+rotation]
    flow=configure(c,r/'build/cache');from reference import coefficients,cpu_trace
    import reference
    reference.SAMPLE=reference.GRIDS[grid][5]
    y=cpu_trace(flow,grid,coefficients(flow,grid),1,4.)
    commit(out/(grid+'_'+rotation+'.npz'),y=y,phase=1,case=c['id'],index=trough(y),grid=grid,rate=reference.SAMPLE)
    print(grid,c['id'],trough(y),flush=True)
else:
    check_lock()
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda pair:subprocess.run([sys.executable,__file__,*pair],check=True),
                      [(g,s) for g in ('gpu32','gpu48') for s in ('-4','+4')]))
