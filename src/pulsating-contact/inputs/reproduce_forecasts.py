"""Optional independent recalculation of the archived reduced predictions on CPU."""
import argparse,os,subprocess,sys,tempfile
from pathlib import Path
from design import CASES,BY_ID,configure
from storage import ROOT
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--cache',type=Path,required=True);ap.add_argument('--case',choices=list(BY_ID))
    a=ap.parse_args()
    if a.case:
        c=BY_ID[a.case];flow=configure(c,a.cache)
        import predict,numpy as np
        predict.orbit(flow,16,64)
        y=predict.flowtrace(flow)
        with np.load(ROOT/'forecasts'/(a.case+'.npz')) as z:err=float(abs(y-z['steps']).max())
        print(c['id'],err,flush=True)
        if err>3e-8:raise ValueError('Forecast discrepancy')
    else:
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OMP_NUM_THREADS='1')
        for c in CASES:
            subprocess.run([sys.executable,__file__,'--case',c['id'],'--cache',str(a.cache)],env=env,check=True)
