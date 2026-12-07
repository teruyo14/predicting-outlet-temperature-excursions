"""Two post-score refinements of the unique second-panel case straddling 0.23 on its first grids."""
from pathlib import Path
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import confirm
from confirm import OUT,wt,reference,forecast
def refine(args):
    grid,lock=args;confirm.setup()
    reference.thermal_inputs=wt.inputs
    reference.LEVELS['finer']=(192,40,10,4)
    dest=OUT/'posthoc'
    f=reference.direct((confirm.CASES[1],1,'split',grid,None),lock,directory=dest)
    with np.load(dest/f) as z:return grid,forecast.extrema(z['t'],z['y'])
if __name__=='__main__':
    lock,_=confirm.check();(OUT/'posthoc').mkdir(exist_ok=True)
    with ProcessPoolExecutor(2) as pool:res=dict(pool.map(refine,[(s,lock) for s in ['fine','finer']]))
    (OUT/'posthoc/peak.json').write_text(json.dumps(res,indent=2));print(res)

