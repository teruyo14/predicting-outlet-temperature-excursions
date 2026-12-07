"""Score fixed port pulses and frozen two-gain controllers on the new heat discretization."""
import csv
import json
import os
from pathlib import Path
import sys
import numpy as np

here = Path(__file__).resolve().parent
base = Path(os.environ.get("THERMAL_BASE_DATA", here.parent / "base"))
sys.path.insert(0, str(base / "solver/transport41/govern51"))
os.environ["TRANSPORT_RL_TASK"] = "risk"
from pulse import DT, D, GAPS, interval
import sequential as seq
rotations = [-4, -2.5, 2.5, 4]
weights = json.loads((base / "control/weights.json").read_text())
rows, costs = [], []
def feasible(b, pulse):
    lo, hi, valid = interval(b, pulse, .23, .35)
    return bool(valid and lo <= hi)
for r in rotations:
    gs = []
    for port in ["up", "down"]:
        with np.load(here / "ports" / f"R{r:g}_{port}.npz") as f:
            gs.append(f["g"][::2])
    g = np.stack(gs, axis=1)
    net = D * (gs[0]-gs[1])/np.sqrt(2)
    pulse = np.pad(g, ((0,64),(0,0))) - np.pad(g, ((64,0),(0,0)))
    lead = int(np.argmax(pulse[:,0])-np.argmax(pulse[:,1]))
    ratio = pulse[:,1].max()/pulse[:,0].max()
    for lag in GAPS:
        b = np.pad(net,(0,lag+64))-np.pad(net,(lag,64))
        def response(port, advance):
            i=max(0,lag-advance)
            return np.pad(pulse[:,port],(i,len(b)-i-len(pulse)))
        if abs(b).max() <= .23: continue
        at=np.argmax(abs(b))
        first=np.nan
        for pre in range(lag+1):
            h=response(0,pre)
            if abs(b[at])-.35*abs(h[at])<=.23 and feasible(b,h):
                first=pre*DT
                break
        rows.append(dict(R=r,lag=lag*DT,peak=abs(b).max(),up=feasible(b,response(0,0)),
                         down=feasible(b,response(1,0)),up_scaled=feasible(b,ratio*response(0,0)),
                         early=feasible(b,response(0,lead)),minimum_advance=first))
    t = np.arange(len(g))*DT
    ex=seq.ex
    plant=np.diff([np.interp(np.arange(seq.T+1)*ex.DT,t,col,right=0) for col in gs])[None].copy()/ex.SCALE
    for hazard in [.12,.38]:
        batch=ex.batch(np.random.default_rng(9120+round(100*hazard)),320,[0],rate=hazard)
        for name, gains in {**weights,'bank':[[1,1]],'equal':[[1,1]]}.items():
            for s,w in enumerate(gains):
                loss=seq.roll(batch,np.asarray(w,dtype=float),mode=1 if name=='equal' else 0,plant=plant)[3].sum(1)/seq.A
                costs.append(dict(R=r,hazard=hazard,method=name,seed=s,loss=loss.mean()))
for name,records in [('port_feasibility',rows),('port_policy',costs)]:
    with (here/'tables'/(name+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0]);writer.writeheader();writer.writerows(records)
print(len(rows), [(k,sum(r[k] for r in rows)) for k in ['up','down','up_scaled','early']], np.nanmedian([r['minimum_advance'] for r in rows]), np.nanmax([r['minimum_advance'] for r in rows]), flush=True)
print({k:np.mean([row['loss'] for row in costs if row['method']==k]) for k in sorted({row['method'] for row in costs})})
