"""An actual GPU kernel run against precomputed native 3-D CPU traces."""
import argparse
import json
from pathlib import Path
import numpy as np
from design import make_case,configure
from storage import ROOT

def check(cache,replay=False):
    case=make_case(2,1,-4,1.2,.5);flow=configure(case,cache)
    from reference import coefficients
    from gpu import Backend
    cf=coefficients(flow,'coarse');engine=Backend(replay=replay)
    with np.load(ROOT/'anchors/cpu_preflight.npz') as ref:
        y=engine.traces(flow,'coarse',engine.prepared(cf),[0,8],[.75,1.5])
        err=float(np.max(abs(y-ref['y'])))
    return dict(kind='host_kernel_replay' if replay else 'gpu_preflight',max_error=err,tolerance=3e-8,passed=err<=3e-8)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('cache',type=Path);ap.add_argument('destination',type=Path);ap.add_argument('--replay',action='store_true')
    a=ap.parse_args();s=check(a.cache,a.replay);a.destination.write_text(json.dumps(s,indent=2))
    print(s,flush=True)
    if not s['passed']:raise SystemExit('CPU基準との初期照合に失敗')
