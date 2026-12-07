"""Recompute article quantities. Run from any directory with Python and NumPy."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import csv
import hashlib
import json
import sys
import numpy as np

root = Path(__file__).resolve().parent
limit = .6259196744110879
jump = 2*np.sin(.55)
taps = np.array([-2, 5, -4, 6, -4])/6
starts = np.array([0, 4, 8, 12, 16.35])
grids = ['176x128x64', '192x144x72']

def rows(name):
    with (root/name).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))

def cross(x, y, i):
    return x[i] - y[i]*(x[i+1]-x[i])/(y[i+1]-y[i])

def root_between(fn, lo, hi):
    initial_sign = np.sign(fn(lo))
    assert initial_sign*np.sign(fn(hi)) == -1
    for _ in range(52):
        mid = (lo+hi)/2
        if np.sign(fn(mid)) == initial_sign:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2

with ZipFile(root/'gpu/PRFluids_LongInterval_GPU_results.zip') as z:
    for line in z.read('SHA256SUMS.txt').decode().splitlines():
        digest, name = line.split('  ',1)
        assert hashlib.sha256(z.read(name)).hexdigest() == digest
    for i,grid in enumerate(grids):
        base = grid+'_R-4_C0.3_'
        def data(suffix):
            with np.load(BytesIO(z.read(base+suffix+'.npz'))) as d:
                return {k:d[k] for k in d.files}
        step, direct = data('tilt_-1'), data('remote_-1')
        t, g = step['time'], step['g']
        td, yd = direct['time'], direct['g']
        dt = t[1]-t[0]
        # Put the sampled step copies on the exact common clock.
        shifts = np.rint(starts/dt).astype(int)
        G = np.zeros(len(g)+shifts[-1]+1)
        for k,c in zip(shifts,taps):
            G[k:k+len(g)] += c*g
        knots = np.arange(len(G))*dt
        def sample(x):
            return np.interp(x,knots,G,left=0,right=0)
        def wave(times,lag):
            return jump*(sample(times)-sample(times-lag))
        error = np.max(np.abs(wave(td,12.35)-yd))
        assert error < 4e-12
        def local_margin(lag):
            low, high = 16.35, 17.5
            fixed = knots[(knots>=low)&(knots<=high)]
            shifted = knots[(knots>=low-lag)&(knots<=high-lag)]+lag
            return abs(wave(np.r_[low, fixed, shifted, high],lag)).max()-limit
        left = root_between(local_margin,12.2,12.35)
        right = root_between(local_margin,12.35,12.5)
        excess = -yd-limit
        passes = np.where((td>=16.35)&(td<=17.5)&(excess>0))[0]
        duration = cross(td,excess,passes[-1])-cross(td,excess,passes[0]-1)
        ratio = (right-left)/duration
        np.testing.assert_allclose(ratio,[2.0092570,2.0054718][i],atol=2e-7,rtol=0)
        frame = data('remote_-1_frame_2706')
        outlet, weights = frame['field'][-1].astype(float), frame['flux_weights']
        assert outlet[:,2:].max()<0 and abs(np.sum(outlet*weights)-yd[2706])<2e-8
        print(f'{grid}: direct Y={yd[2706]:.7f}, interval width={right-left:.7f}, '
              f'duration={duration:.7f}, ratio={ratio:.6f}, '
              f'flow below local limit={weights[outlet < -limit].sum():.4%}')

cases = rows('long53/moments.csv')
assert len(cases)==840
assert all(c['predicted_exists']==c['actual_exists'] for c in cases)
assert sum(int(c['actual_exists']) for c in cases)==600
positive = [c for c in cases if c['actual_exists']=='1']
assert max(abs(float(c['actual_center'])-float(c['pred_center'])) for c in positive)<.00049
assert max(abs(float(c['actual_half'])-float(c['pred_half'])) for c in positive)<.00198

fine = [c for c in rows('gpu52/timing.csv') if c['grid']=='160x112x56']
outside = [c for c in fine if float(c['off'])>.23+1e-10]
counts = [sum(float(c[k])<=.23+1e-10 for c in outside) for k in ('down','up','up_scaled','up_early')]
assert len(fine)==628 and len(outside)==144 and counts==[144,2,3,144]
assert abs(np.median([float(c['min_lead']) for c in outside])-.23125)<1e-10
print('Correction: 144 baseline excursions. Restored (down, up, gain-matched, advanced):',counts)
for source in ['LBM-CPU','MAC-CPU']:
    sub = [c for c in rows('mac54/bands.csv') if c['method']==source]
    assert [float(c['margin'])>0 for c in sub]==[False,True,True,True]
    print(source,'interval widths:',*[f"{float(c['width']):.5f}" for c in sub])
with np.load(root/'gpu52/risk_paired.npz') as z:
    labels=list(z['names'])
    raw=z['values'][:,:,list(z['grids']).index('160x112x56'),:,:,:,0]
    gen=np.random.default_rng(5202)
    seed_weights=gen.multinomial(5,[.2]*5,size=5000)/5
    count=raw.shape[-1]
    history_weights=[gen.multinomial(count,np.full(count,1/count),size=5000)/count for _ in range(2)]
    for label,ref in [('ppo',[-.00235,-.00014]),('grpo',[-.00190,.00071])]:
        delta=(raw[labels.index('trust')]-raw[labels.index(label)]).mean(axis=1)
        draws=sum(((w@delta[:,h].T)*seed_weights).sum(axis=1) for h,w in enumerate(history_weights))/2
        interval=np.quantile(draws,[.025,.975])
        np.testing.assert_allclose(interval,ref,atol=5.1e-6,rtol=0)
        print('Paired 95% interval against',label,interval)

fine_scores = {r['method']:float(r['J']) for r in rows('gpu52/risk_summary.csv')
               if r['grid']=='160x112x56' and r['group']=='all'}
np.testing.assert_allclose([fine_scores[k] for k in ('trust','ppo','grpo')],
                           [.18651,.18766,.18705],atol=5e-6,rtol=0)
sys.path.insert(0,str(root/'control'))
from thermofa import Controller
with np.load(root/'control/bank.npz') as z:
    kernels=z['impulses']
theta=json.loads((root/'control/weights.json').read_text())['trust'][0]
policy=Controller(kernels,theta=theta)
actions=[policy.step(1.,0.) for _ in range(4)]
assert np.isfinite(actions).all() and np.max(np.abs(actions))<=1.
print('Four example bounded commands from zero history:',np.round(actions,5))
print('Verification passed.')
