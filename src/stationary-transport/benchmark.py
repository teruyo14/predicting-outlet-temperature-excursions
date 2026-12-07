"""Prescribed source in plug flow: isolate the spatial operator and outlet flux."""
from pathlib import Path
import csv
import numpy as np
from compute import model
rows=[]; fn=model(); record=.0015625
for nx in (16,32,64,128,256):
    edge=np.arange(nx+1)/nx
    # Cell averages of x^2. Zero initial data, zero inlet, no transverse flux.
    strength=np.diff(edge**3)*nx/3
    samples=480; sub=2; dt=record/sub
    times=np.arange(samples+1)*record;exact=(1-(1-times)**3)/3
    zeros=np.zeros(1);speed=np.array([float(nx)])
    for scheme in (1,2):
        y=np.zeros(samples+1)
        fn(nx,1,1,samples,sub,scheme,dt,zeros,zeros,zeros,zeros,speed,zeros,strength,
           np.ones(1),np.ones(samples*sub),y)
        err=np.max(abs(y[times>=.25]-exact[times>=.25]))
        rows.append(dict(nx=nx,scheme=scheme,max_abs=err))
out=Path(__file__).with_name('plug_check.csv')
with out.open('w',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
for r in rows:print(r)
