"""Run each parameter set in a fresh interpreter to isolate fixed material/forcing parameters."""
import json, os, sys, hashlib, subprocess, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
r=Path(__file__).resolve().parents[1];base=r/'bundle';sys.path.insert(0,str(base/'code'))
from design import CASES,BY_ID
from context74 import configure
if len(sys.argv)==2:
    case=BY_ID[sys.argv[1]];flow=configure(case,r/'build/cache')
    import numpy as np
    from unittest.mock import patch
    import predict
    predict.orbit(flow,16,64)
    basis=predict.modes(flow)
    with np.load(predict.path(flow,16,64)) as f:q=f['u'].mean(axis=(1,2))
    lam,ax,b,U,C,W=basis;scale=(q/q.mean())[:,None,None]
    avg=(lam,ax,b,scale*U.mean(0),scale*C.mean(0),np.broadcast_to(np.average(W,axis=0,weights=q),W.shape))
    with patch.object(predict,'modes',return_value=basis):full=predict.flowtrace(flow)
    with patch.object(predict,'modes',return_value=avg):dis=predict.flowtrace(flow)
    predict.atomic(base/'forecasts'/(case['id']+'.npz'),phase=full,discharge=dis)
else:
    def run(c):
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',MKL_NUM_THREADS='1')
        subprocess.run([sys.executable,__file__,c['id']],env=env,check=True)
        return c['id']
    with ThreadPoolExecutor(4) as pool:
        for n,tag in enumerate(pool.map(run,CASES)):print(n+1,'/64',tag,flush=True)
