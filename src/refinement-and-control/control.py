"""Rescore validation-selected policies separately at the two fixed rotation pairs."""
import csv,io,json,os,sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
out=Path(__file__).resolve().parent
root=out.parent/'revision68/build/original'
os.environ['TRANSPORT_RL_TASK']='risk'
sys.path.insert(0,str(root/'base/solver/transport41/govern51'))
import sequential as seq
ex=seq.ex
def read(p):return list(csv.DictReader(p.open()))
def dump(name,rows):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
expl=[r for r in read(root/'revision/exploration.csv') if r['chosen']=='1']
gains={'trust':json.loads((root/'base/control/weights.json').read_text())['trust']}
for m in ['ppo','grpo']:
    gains[m]=[]
    for i in range(5):
        pars={(float(r['theta1']),float(r['theta2'])) for r in expl if r['method']==m and int(r['seed'])==i and float(r['sigma'])==.1}
        assert len(pars)==1;gains[m].append(next(iter(pars)))
fits=[json.loads(f.read_text()) for f in seq.RUNDIR.glob('trust_*.json')];radii=sorted({e['parameter'] for e in fits})
best=min(radii,key=lambda p:np.mean([e['best'][1] for e in fits if e['parameter']==p]))
np.testing.assert_allclose(gains['trust'],[e['best'][2] for e in sorted(fits,key=lambda e:e['seed']) if e['parameter']==best])
print('selected radius',best,flush=True)
table=[];contrasts=[];rots=[-4,-2.5,2.5,4];methods=list(gains)
with ZipFile(root/'base/gpu/PRFluids_Delay_GPU_results.zip') as arc:
 for flux in ('DC','RC'):
    cost=np.empty((3,4,5,2,320))
    for i,rot in enumerate(rots):
        ks=[]
        for port in ('up','down'):
            path=f'160x112x56_R{rot:g}_C0.6_{port}_-1.npz'
            with np.load(io.BytesIO(arc.read(path)) if flux=='DC' else root/'science/ports'/f'R{rot:g}_{port}.npz') as f:
                ks.append(np.interp(.2*np.arange(53),f['time'],f['g'],right=0))
        plant=(np.diff(ks)/.15)[None].copy()
        for j,rate in enumerate([.12,.38]):
            batch=ex.batch(np.random.default_rng(9120+round(rate*100)),320,[0],rate=rate)
            for m,name in enumerate(methods):
                for s,theta in enumerate(gains[name]):
                    cost[m,i,s,j]=seq.roll(batch,np.asarray(theta),plant=plant)[3].sum(1)/32
    rng=np.random.default_rng(5202);sw=rng.multinomial(5,[.2]*5,size=5000)/5
    ix=[rng.multinomial(320,[1/320]*320,size=5000)/320 for _ in range(2)]
    for group,indices in [('matched',[1,2]),('unseen',[0,3]),('all',[0,1,2,3])]:
        pooled=cost[:,indices].mean(1)
        for m,name in enumerate(methods):
            table.append(dict(flux=flux,group=group,method=name,cost=pooled[m].mean()))
            if m==0:continue
            delta=pooled[0]-pooled[m]
            bs=.5*sum(((ix[h]@delta[:,h].T)*sw).sum(1) for h in [0,1])
            lo,hi=np.quantile(bs,[.025,.975]);row=dict(flux=flux,group=group,against=name,difference=delta.mean(),low=lo,high=hi)
            if group=='all':
                old=next(x for x in read(root/'revision/selected_paired.csv') if x['flux']==flux and x['against']==name)
                np.testing.assert_allclose([row[k] for k in ['difference','low','high']],[float(old[k]) for k in ['difference','low','high']],atol=1e-12,rtol=1e-9)
            contrasts.append(row)
dump('costs.csv',table);dump('contrasts.csv',contrasts);print('pooled matches both flux archives',flush=True)
