"""Cross-check the saved raw histories, flux sections and reported higher-order diagnostics."""
import csv
from pathlib import Path
import numpy as np
from analysis import here, data, waveform, metrics, limit, lag

def records(name):
    with (here/'tables'/name).open() as f:
        return list(csv.DictReader(f))
for sign in [-1,1]:
    suffix='' if sign==-1 else '_flow1_1'
    def read_run(tag):
        return data(here/'histories'/('192x144x72_wall8_ax2_cross1_sub2_'+tag+suffix+'.npz'))
    t, g=read_run('end10_direct0')
    times, direct=read_run('end17.5_direct1')
    wave, seg=waveform(t,g)
    np.testing.assert_allclose(direct,wave(times,lag),rtol=0,atol=1e-14)
    stats=metrics(seg,limit)
    all_knots=np.arange(round((16.35+10+lag)/t[1])+2)*t[1]
    global_peak=np.max(abs(wave(all_knots,lag)))
    np.testing.assert_allclose(global_peak,stats['peak'],atol=3e-14,rtol=0)
    with np.load(here/'fields'/f'R{4*sign}.npz') as f:
        weights=f['weights'];face=f['outlet_face'];n=int(f['ns'])
        np.testing.assert_allclose(weights.sum(),1)
        np.testing.assert_allclose((weights*face).sum(),direct.min(),atol=5e-14,rtol=0)
        mask=face < -limit
        print('R, peak, width, duration, ratio',sign*4,global_peak,stats['width'],stats['duration'],stats['ratio'])
        print('outlet extrema, cold area, cold discharge, means',face[:,n:].min(),face[:,n:].max(),mask[:,n:].mean(),weights[mask].sum(),np.average(face[mask],weights=weights[mask]),np.average(face[~mask],weights=weights[~mask]))
    saved=next(r for r in records('bands.csv') if r['grid']=='192x144x72' and r['axial_sign']==r['secondary_sign']==str(sign))
    np.testing.assert_allclose([stats[k] for k in ('peak','width','duration','ratio')],[float(saved[k]) for k in ('peak','width','duration','ratio')],rtol=1e-12)
cases=records('port_feasibility.csv')
assert len(cases)==164
assert [sum(r[k]=='True' for r in cases) for k in ['up','down','up_scaled','early']]==[3,164,3,164]
lead=np.array([float(r['minimum_advance']) for r in cases])
np.testing.assert_allclose([np.median(lead),max(lead)],[.259375,.41875])
cost=records('port_policy.csv')
for k,target in {'equal':.22752,'bank':.20888,'grid':.21022,'trust':.20699,'ppo':.20787,'grpo':.20662}.items():
    mean=np.mean([float(r['loss']) for r in cost if r['method']==k])
    assert abs(mean-target)<.000005
    print(k,mean)
print('All higher-order checks passed.')
