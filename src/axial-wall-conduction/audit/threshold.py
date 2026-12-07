from pathlib import Path
import sys,json,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
import wall_test as test,reference,forecast
from design import OUT
if __name__=='__main__':
    lock,_=reference.check();case=test.CASES[-1];where=OUT/'posthoc';where.mkdir(exist_ok=True)
    reference.thermal_inputs=test.inputs
    name=reference.direct((case,-1,'split','fine',None),lock,directory=where)
    with np.load(where/name) as f:ref=forecast.extrema(f['t'],f['y'])['ceiling']
    t,ys=test.predict(case,-1,nx=128,dt=1/320,rank=64)
    np.savez_compressed(where/'rank64.npz',t=t,**ys)
    report=dict(fine=ref,**{m:forecast.extrema(t,y[:,0])['ceiling'] for m,y in ys.items()})
    (where/'case.json').write_text(json.dumps(report,indent=2));print(report)

