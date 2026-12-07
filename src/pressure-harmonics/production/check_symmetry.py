import sys,time,json
from pathlib import Path
r=Path(__file__).resolve().parents[1];sys.path.insert(0,str(r/'bundle/code'))
from design import BY_ID
from records import check_lock,ANCHORS
from context74 import configure
t=time.monotonic();run=check_lock();grid=sys.argv[1];case=BY_ID[ANCHORS[0 if grid=='gpu32' else -1]];flow=configure(case,r/'build/cache')
from gpu import Backend,coefficients,cpu_trace
import numpy as np
cf=coefficients(flow,grid);eng=Backend(replay=True)
y=eng.traces(flow,grid,eng.prepared(cf),[3],[.75])[0];ref=cpu_trace(flow,grid,cf,3,.75);delta=float(np.max(abs(y-ref)))
assert delta<3e-8
print(json.dumps(dict(grid=grid,id=case['id'],phase=3,lag=.75,sample_count=len(y),max_abs=delta,seconds=time.monotonic()-t)),flush=True)
