from pathlib import Path
import csv,json,sys
import numpy as np
r=Path(__file__).resolve().parents[1];root=r/'bundle';sys.path.insert(0,str(root/'code'))
from design import make_case
from storage import sha
c=make_case(2,1,-4,1.2,.5)
ys=[]
for i,j in [(0,2),(8,3)]:
    with np.load(r/'build'/f'pilot_coarse_{c["id"]}_{i:02d}.npz') as f:ys.append(f['y'][j])
np.savez_compressed(root/'anchors/cpu_preflight.npz',y=ys)
rows=[x for f in sorted((r/'build').glob('pilot_*.csv')) for x in csv.DictReader(f.open())]
assert len(rows)==36
def measurements(s,rc,phase):
    return [x for x in rows if x['regime']==s and float(x['resistance'])==rc and int(x['phase'])==phase and x['lag']=='0.75']
data=[]
for grid in ['coarse','medium']:
    for phase in (0,8):
        def val(s,r):
            return next(x for x in measurements(s,r,0 if s=='steady' else phase) if x['grid']==grid)
        p,b,d,e=val('pulse',.5),val('pulse',0),val('steady',.5),val('steady',0)
        item=dict(grid=grid,phase=phase)
        for k in ['direct','forecast']:
            a,b0,f,f0=[float(z[k]) for z in [p,b,d,e]]
            item[k]=dict(P_steady_0=f0,P_steady_resistive=f,P_pulse_0=b0,P_pulse_resistive=a,interaction=((a-b0)-(f-f0))/f0,
                      attenuation_steady=1-f/f0,attenuation_pulsatile=1-a/b0)
        data.append(item)
out=r/'build/pilot_summary.json';out.write_text(json.dumps(dict(forecast_lock=sha(root/'FORECASTS.json'),histories=48,
    pulse_comparisons=36,groups=data),indent=2))
print([(x['phase'],x['direct']['attenuation_pulsatile'],x['direct']['attenuation_steady']) for x in data if x['grid']=='medium'])
