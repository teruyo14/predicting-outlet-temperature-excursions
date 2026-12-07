"""Post-pilot check on the same medium mesh, with one directly imposed interval at all 16 phases."""
from pathlib import Path
import sys, subprocess
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'bundle/code'))
from design import make_case,configure
from storage import verify
if len(sys.argv)>1:
    rc=float(sys.argv[1]);c=make_case(2,1,-4,1.2,rc);flow=configure(c,root/'build/pilot_cache')
    import numpy as np
    from reference import coefficients,cpu_trace
    cf=coefficients(flow,'medium');out=[]
    for i in range(16):
        if i in (0,8):
            with np.load(root/'build'/f'pilot_medium_{c["id"]}_{i:02d}.npz') as z:out.append(z['y'][2])
        else:out.append(cpu_trace(flow,'medium',cf,i,.75))
    np.savez_compressed(root/'build'/f'sweep_rc{rc}.npz',y=np.stack(out))
else:
    verify()
    with ThreadPoolExecutor(2) as pool:list(pool.map(lambda v:subprocess.run([sys.executable,__file__,v],check=True),['0','.5']))
