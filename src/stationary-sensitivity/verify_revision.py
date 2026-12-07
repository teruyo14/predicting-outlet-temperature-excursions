"""Check the published numerical comparisons against the archived individual evaluations."""
from pathlib import Path
import csv
import numpy as np
root=Path(__file__).parent
def records(file):
    with (root/file).open() as f:return list(csv.DictReader(f))
def mean(rows,k):return np.mean([float(r[k]) for r in rows])
raw=records('delay_components.csv')
assert len(raw)==320 and max(float(r['queue_error']) for r in raw)<1e-13
for group,totals in [('original',[.18651,10.84089,.06768,.19699]),('new',[.19242,10.99182,.06726,.20292])]:
    for mode,number in zip(['instant','mismatched','queued','common_cutoff'],totals):
        sub=[r for r in raw if r['mode']==mode and r['histories']==group]
        assert len(sub)==40 and abs(mean(sub,'J')-number)<.000005
        assert abs(sum(mean(sub,k) for k in ['active','tail','effort'])-mean(sub,'J'))<1e-12
decisions=records('selected_paired.csv')
assert len(decisions)==4 and all(float(r['low'])<0<float(r['high']) for r in decisions)
fits=records('exploration.csv')
assert len(fits)==480 and all(float(r['sigma'])==.1 for r in fits if r['chosen']=='1')
for i,j in [('ppo',(.18686,.20716)),('grpo',(.18689,.20664))]:
    for flux,val in zip(['DC','RC'],j):
        assert abs(mean([r for r in fits if (r['method'],r['flux'],r['chosen'])==(i,flux,'1')],'J')-val)<.000005
rise=records('rise_boundaries.csv')
assert len(rise)==6
for r in rise: assert 0<float(r['split'])<float(r['left_closes']) and abs(float(r['left_closes'])-float(r['right_closes']))<2e-7
t=np.load(root.parent/'extended/transport41/results/volume/traces_medium.npz')
y=t['outlet'];p=y[:,0].max()
np.testing.assert_allclose(abs(y[:,4:]).max(0)/p,[1.91651564,1.74228604,2.61343037],atol=6e-9,rtol=0)
print('Verified delay accounting, tuned paired comparisons, rise transitions and three direct duct traces.')
