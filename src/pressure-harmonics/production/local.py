"""Physical coarse-grid pilot. The numerical grid is the existing R72 'coarse' discretisation."""
import os,sys,json,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib,numpy as np
r=Path(__file__).resolve().parents[1];sys.path.insert(0,str(r/'bundle/code'))
from design import CASES,BY_ID,COMMANDS
from records import check_lock,commit
from context74 import configure
out=r/'build/cpu12';out.mkdir(exist_ok=True)
if len(sys.argv)>1:
    case=BY_ID[sys.argv[1]];token=sys.argv[2];cf_id=case['id'];p=out/(cf_id+'.npz');flow=configure(case,r/'build/cache')
    if p.exists():
        with np.load(p) as z:
            if str(z['lock'])==token and z['y'].shape==(16,10,193) and str(z['sha'])==hashlib.sha256(z['y'].tobytes()).hexdigest():sys.exit(0)
    from reference import coefficients,cpu_trace
    cf=coefficients(flow,'coarse')
    y=np.array([[cpu_trace(flow,'coarse',cf,phase,cmd) for cmd in COMMANDS] for phase in range(16)])
    commit(p,lock=token,y=y,sha=hashlib.sha256(y.tobytes()).hexdigest())
else:
    identity=check_lock()
    def run(case):
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',MKL_NUM_THREADS='1')
        subprocess.run([sys.executable,__file__,case['id'],identity],env=env,check=True)
        return case['id']
    with ThreadPoolExecutor(6) as pool:
        jobs=[pool.submit(run,c) for c in CASES]
        for n,j in enumerate(as_completed(jobs),1):print(n*160,'/10240',j.result(),flush=True)
