"""Common and partially shared training contexts at a matched trajectory budget."""
from pathlib import Path
import ctypes as ct,itertools,subprocess,csv,json,sys
import numpy as np
from weights import contexts,forecast_row,root,inp,out
def batch(seed,n,keys):
 rng=np.random.default_rng(seed);id=rng.choice(keys,n);rate=rng.choice([.12,.38],n);res=rng.random((n,32))<rate[:,None];res[:,0]=True
 a=rng.choice([-1,1],(n,32))*rng.uniform(.5,1.45,(n,32));d=np.zeros((n,52));d[:,:32]=np.take_along_axis(a,np.maximum.accumulate(res*np.arange(32),axis=1),axis=1)
 return id.astype(np.int32),d,rng.normal(0,.018,(n,32))
def main():
 src=root/'code/two_gain.cpp';lib=out/'two_gain68.so';subprocess.run(['c++','-O3','-std=c++17','-shared','-fPIC',str(src),'-o',str(lib)],check=True)
 ptr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');fn=ct.CDLL(str(lib)).sequential;fn.argtypes=[ct.c_int]*2+[ct.c_double,np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')]+[ptr]*10;fn.restype=None
 with np.load(inp/'bank.npz') as z:bank=z['impulses']
 model=np.ascontiguousarray([forecast_row(h) for h in bank]);vplant=[]
 for r in [-2.5,0,2.5]:
    with np.load(inp/f'ports_R{r:g}_c0.6.npz') as z:
      y=z['g'];vplant.append(np.diff([np.interp(np.arange(53)*.2,np.arange(len(y))*float(z['clock']),c,right=0) for c in y.T],axis=1)/.15)
 vplant=np.ascontiguousarray(vplant);vals=batch(67003,192,[0,1,2])
 def losses(b,w,plant):
    ids,d,noise=b;n=len(d);X=np.empty((n,32,2));u=np.empty((n,32));y=np.empty((n,52));cost=np.empty_like(y)
    fn(n,0,8.,ids,plant,model,d,noise,np.zeros_like(u),np.tile(w,(n,1)),X,u,y,cost);return cost.sum(1)/32
 grid=np.array(list(itertools.product(np.linspace(.55,1.45,8),repeat=2)));unit=np.ones(2);base=losses(vals,unit,vplant).mean()
 p=np.load(inp/'plant_impulses.npz');rows=[]
 for seed in range(5):
    ctx=[batch(4521+seed,96,np.arange(6))]+[batch(680000+seed*100+j,96,np.arange(6)) for j in range(1,8)]
    contexts768=tuple(np.concatenate(arr) for arr in zip(*ctx));loss=np.array([losses(contexts768,w,bank) for w in grid])
    # Every candidate sees 96 contexts. Each of 768 contexts serves eight candidates.
    mask=np.zeros_like(loss,dtype=bool);rng=np.random.default_rng(68400+seed)
    for j in range(0,768,8):
      perm=rng.permutation(64).reshape(8,8)
      for k,group in enumerate(perm):mask[group,j+k]=True
    assert np.all(mask.sum(0)==8) and np.all(mask.sum(1)==96)
    for name,m in [('shared96',loss[:,:96].mean(1)),('partial768',(loss*mask).sum(1)/96),('shared768',loss.mean(1))]:
      w=grid[m.argmin()];v=losses(vals,w,vplant).mean();g=w if v<base else unit
      row=dict(seed=seed,design=name,train=float(m.min()),valid=min(v,base),theta1=g[0],theta2=g[1],selected_unit=bool(v>=base))
      for kind in ['DC','RC']:
        scores=[]
        for r in [-4,-2.5,2.5,4]:
          plant=np.ascontiguousarray(p[kind+str(r)][None])
          for rate in [.12,.38]:
            d,noise=contexts(rate);scores.append(losses((np.zeros(len(d),dtype=np.int32),d,noise),g,plant).mean())
        row[kind]=np.mean(scores)
      rows.append(row)
 with (out/'grid_seeds.csv').open('w',newline='') as f:c=csv.DictWriter(f,rows[0]);c.writeheader();c.writerows(rows)
 stats={n:{g:float(np.mean([r[g] for r in rows if r['design']==n])) for g in ['DC','RC','selected_unit']} for n in ['shared96','partial768','shared768']}
 assert abs(stats['shared96']['DC']-.18983)<6e-6 and abs(stats['shared96']['RC']-.21022)<6e-6,stats
 (out/'grid.json').write_text(json.dumps(stats,indent=2));print(stats)
if __name__=='__main__':main()

