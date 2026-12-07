"""Compare retained and extended forecast output windows at a common physical deadline."""
from pathlib import Path
import sys,json,csv
import numpy as np
from scipy.linalg import toeplitz
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'inputs'))
import delay_audit as original
from thermofa import forecast_row
def forecast(bank,ny):
    rows=[];future=[];nu=10
    for load,act in bank:
        M=toeplitz(act[:ny],np.r_[act[0],np.zeros(nu-1)])
        assert M.shape==(ny,nu) and not M[:2].any()
        assert np.count_nonzero(np.any(M!=0,axis=0))==ny-2
        v=-np.linalg.solve(M.T@M+.04*np.eye(nu),M.T)[0]
        assert max(abs(v[:2]))<1e-14
        ages=np.arange(ny)
        past=np.array([[sum(v[i]*h[i+1+r] for i in ages if i+1+r<52) for r in range(52)] for h in [load,act]])
        reset=np.array([load[:i+1]@(.75**np.arange(i,-1,-1)) for i in ages])
        rows.append(past);future.append([v@reset,v@(.75**ages)])
        if ny==10:
            actual=forecast_row(np.stack([load,act]))
            assert np.allclose(actual[104:156],np.r_[future[-1][0],past[0,:51]],atol=2e-14)
            assert np.allclose(actual[156:208],past[1],atol=2e-14)
    return np.array(rows),np.array(future)
def main():
    bank=np.load(ROOT/'inputs/bank.npz')['impulses']
    plant=np.load(ROOT/'inputs/plant_impulses.npz')
    delayed=original.delayed(bank,2);records=[];saved={};old=original.rows
    try:
        for scheme in ['DC','RC']:
            stack=[]
            for rotation in [-4,-2.5,2.5,4]:
                pair=[]
                for rate in [.12,.38]:
                    by_seed=[]
                    for seed in [9120,58100]:
                        d,eps=original.contexts(seed+round(100*rate),320,rate);costs=[]
                        for ny in [10,12]:
                            original.rows=lambda bank:forecast(bank,ny)
                            y,u,a=original.score_one(d,eps,plant[scheme+str(rotation)],delayed,[1.,1.],2,30)
                            costs.append((y*y+8*np.maximum(abs(y)-.8,0)**2+.04*u*u).sum(1)/32)
                            assert abs(costs[-1].mean()-sum(a[k] for k in ['active','tail','effort']))<1e-12
                            records.append((scheme,rotation,rate,seed,ny,costs[-1].mean(),a['queue_error']))
                        by_seed.append(costs)
                    pair.append(by_seed)
                stack.append(pair)
            saved[scheme]=np.array(stack)
    finally:original.rows=old
    result={}
    for scheme,costs in saved.items():
        diff=(costs[:,:,:,1]-costs[:,:,:,0]).mean(0)
        rng=np.random.default_rng(69020)
        bootstrap=np.mean([group[rng.integers(320,size=(5000,320))].mean(1) for group in diff.reshape(4,320)],0)
        result[scheme]=dict(J=costs.mean((0,1,2,4)).tolist(),delta=diff.mean(),paired95=np.quantile(bootstrap,[.025,.975]).tolist(),seedwise=costs.mean((0,1,4)).tolist())
    with (ROOT/'results/horizon_cells.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['scheme','rotation','hazard','seed','forecast_outputs','J','queue_error']);w.writerows(records)
    np.savez_compressed(ROOT/'results/horizon_pairs.npz',**saved)
    (ROOT/'results/horizon.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':main()

