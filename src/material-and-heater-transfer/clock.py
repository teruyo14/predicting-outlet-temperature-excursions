"""Resolve the local peak geometry on a four-times finer output clock at K=40."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import csv,numpy as np
from experiment import arguments,model,DT,HORIZON
from measure import measure

def run(case):
    out,r,c,f=case;shape,args=arguments(96,r,c,40,f)
    h=DT/4;n=round(HORIZON/h);file=out/f'R{r}_c{c:g}_f{f:g}.npz'
    if file.exists():
        with np.load(file) as z:g=z['g']
    else:
        g=np.zeros(n+1);model()(*shape,n,1,2,h,*args,np.ones(n),g)
        assert np.isfinite(g).all()
        np.savez_compressed(file,g=g,dt=h)
    head,rows=measure(g,h)
    return [dict(R=r,c=c,k=40,split=f,dt=h,gap=head['gap'],peak=head['peak'],**z) for z in rows]
if __name__=='__main__':
    import sys
    out=Path(sys.argv[1]);out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[row for group in pool.map(run,[(out,*x) for x in product((-4,0,4),(.3,.9),(.25,.5,.75))]) for row in group]
    with (out.parent/'clock.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
