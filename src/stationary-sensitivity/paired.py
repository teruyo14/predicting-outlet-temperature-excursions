"""Paired post-selection comparisons with the response search; fixed rotation set."""
import numpy as np
import csv,json,sys,io
from pathlib import Path
from zipfile import ZipFile
from exploration import ex,seq,root,out
def main():
    with (out/'exploration.csv').open() as f: selected=[r for r in csv.DictReader(f) if r['chosen']=='1']
    methods=['trust','ppo','grpo']
    gains=[json.loads((root/'base/control/weights.json').read_text())['trust']]
    for m in methods[1:]:
        gains.append([[float(z['theta1']),float(z['theta2'])] for s in range(5) for z in [next(r for r in selected if r['method']==m and int(r['seed'])==s)]])
    rows=[]
    for flux in ['DC','RC']:
        cost=np.zeros((3,5,2,320))
        rng=np.random.default_rng(5202);sw=rng.multinomial(5,[.2]*5,size=5000)/5
        ix=[rng.multinomial(320,[1/320]*320,size=5000)/320 for _ in range(2)]
        with ZipFile(root/'base/gpu/PRFluids_Delay_GPU_results.zip') as archive:
            for r in [-4,-2.5,2.5,4]:
                kernels=[]
                for tag in ['up','down']:
                    f=np.load(io.BytesIO(archive.read(f'160x112x56_R{r:g}_C0.6_{tag}_-1.npz'))) if flux=='DC' else np.load(root/'science/ports'/f'R{r:g}_{tag}.npz')
                    kernels.append(np.interp(np.arange(53)*.2,f['time'],f['g'],right=0))
                plant=(np.diff(kernels)/.15)[None].copy()
                for h,rate in enumerate([.12,.38]):
                    b=ex.batch(np.random.default_rng(9120+round(rate*100)),320,[0],rate=rate)
                    for m,gg in enumerate(gains):
                        for s,w in enumerate(gg):
                            cost[m,s,h]+=seq.roll(b,np.array(w),plant=plant)[3].sum(1)/128
        for m in [1,2]:
            delta=cost[0]-cost[m]
            dist=sum(((ix[h]@delta[:,h].T)*sw).sum(1) for h in (0,1))*.5
            lo,hi=np.quantile(dist,[.025,.975])
            rows.append(dict(flux=flux,against=methods[m],difference=delta.mean(),low=lo,high=hi))
    with (out/'selected_paired.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(rows)
if __name__=='__main__':main()
