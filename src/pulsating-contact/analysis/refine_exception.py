"""Post hoc 48-cell CPU refinement of the sole 32-cell amplitude increase among nine intervals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'bundle/code'))
from design import make_case,configure

def run(args):
    resistance,cache,output=args
    flow=configure(make_case(2,1,4,.4,resistance),cache)
    from reference import coefficients,cpu_trace
    y=cpu_trace(flow,'gpu48',coefficients(flow,'gpu48'),14,1.25)
    print('Completed',resistance,flush=True)
    return y

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cache',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    flow=configure(make_case(2,1,4,.4,0),args.cache)
    from orbit import orbit
    orbit(flow,48,192)
    print('48-cell velocity field ready',flush=True)
    with ProcessPoolExecutor(2) as pool:
        a,b=pool.map(run,[(v,args.cache,args.output) for v in (0,.25)])
    assert len(a)==len(b)==385
    np.savez_compressed(args.output,t=np.arange(385)/64,rc0=a,rc025=b)
    for y in [a,b]:print('peak and time',y[np.argmax(abs(y))],np.argmax(abs(y))/64,flush=True)
    print('ratio',max(abs(b))/max(abs(a)),flush=True)
