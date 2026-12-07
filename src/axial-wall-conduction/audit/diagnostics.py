"""Post-lock diagnostics. Historical false alarm and one prospective discretisation sentinel."""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
import wall_test as test, forecast
from design import OUT
def main():
    actual=test.pathflow
    case=(4.5,16,6,.9,20,.15,'old')
    test.pathflow=lambda *args:ROOT/'inputs'/'A4.5_Re16_R-6_h32.npz'
    source=next((ROOT/'inputs').glob('*threequarter_fine.npz'))
    with np.load(source) as f:reference=forecast.extrema(f['t'],f['y'])['ceiling']
    rows=[]
    for rank,nx,dt in [(32,128,1/320),(32,192,1/480),(64,128,1/320)]:
        t,ys=test.predict(case,-1,nx=nx,dt=dt,rank=rank)
        row=dict(rank=rank,nx=nx,dt=dt,reference=reference)
        for mode,y in ys.items():row[mode]=forecast.extrema(t,y[:,1])['ceiling']
        rows.append(row);print(row,flush=True)
    test.pathflow=actual
    case=test.CASES[-1]; t,ys=test.predict(case,1,nx=192,dt=1/480)
    check={mode:[forecast.extrema(t,y[:,j])['ceiling'] for j in [0,1]] for mode,y in ys.items()}
    (OUT/'retrospective.json').write_text(json.dumps(dict(old=rows,new_refinement=check),indent=2))
if __name__=='__main__':main()
