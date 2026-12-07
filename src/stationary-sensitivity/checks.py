"""Cross-check heater reconstruction, inlet stencil, curvature and single-pulse decisions."""
from pathlib import Path
import sys,csv,json,io
from zipfile import ZipFile
import numpy as np
root=Path(sys.argv[1]).resolve();out=Path(sys.argv[2])
sys.path[:0]=[str(root/'science'),str(root/'base/solver/transport41/govern51')]
from pulse import GAPS,TRAIN,NOM,TEST,FINE,wave,fit,samples,response,D
from compute import model
def save(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
base=root/'extended/transport41/results/volume'
v=np.load(base/'traces_medium.npz');y=v['outlet'];p=y[:,0].max();h=v['coded_step'];ang=1.1
m2=np.maximum(D*np.ptp(h,axis=1),2*np.sin(ang)*np.max(abs(h),axis=1))/p
print('3D',p,'direct',np.max(abs(y[:,4:]),axis=0)/p,'two ceilings',m2)
rows=[]
for f in sorted((root/'science/histories').glob('*.npz')):
    if 'direct1' in f.name or '_flow' in f.name:continue
    v=np.load(f);g=v['g'];t=v['time'];j=g.argmax()
    rows.append(dict(filename=f.name,peak=g[j],peak_time=t[j],curvature=(2*g[j]-g[j-1]-g[j+1])/t[1]**2))
save('curvature.csv',rows)
# Independent inlet-curvature case. Source x produces a steady quadratic profile near the inlet.
rows=[];fn=model();sub=2;dt=.0015625/sub;zeros=np.zeros(1)
for n in [16,32,64,128,256]:
    strength=(np.arange(n)+.5)/n;t=np.arange(481)*.0015625;exact=(1-(1-t)**2)/2
    for scheme in (1,2):
        f=np.zeros_like(t);fn(n,1,1,480,sub,scheme,dt,zeros,zeros,zeros,zeros,np.array([float(n)]),zeros,
                               strength,np.ones(1),np.ones(960),f)
        rows.append(dict(grid=n,scheme=scheme,max_error=max(abs(f[t>=.25]-exact[t>=.25]))))
save('linear_source.csv',rows)
lib=np.array([wave(k) for k in TRAIN+[NOM]])
rows=[]; fresh=[(r,c,'') for r in [-4,-1.5,1.5,4] for c in [.45,.90]]
for label,keys,offset in [('six',TEST,0),('eight',fresh,8100),('medium',FINE,len(TEST))]:
    count=quiet=0; under=[]; missed=0
    for k,key in enumerate(keys):
        truth=wave(key);rng=np.random.default_rng(8317+k+offset)
        for lag in GAPS:
            obsix=samples(lag);obs=D*(truth[obsix,0]-truth[obsix,1])/np.sqrt(2)+rng.normal(0,.0027,(32,len(obsix)))
            B,H,pre=response(truth,lag,64,1);true_peak=max(pre,max(abs(B)))
            if true_peak<=.23+1e-10:continue
            weights=fit(obs,lag,lib,'templates')[1]
            Bs=np.stack([response(g,lag,64,1)[0] for g in lib])
            preds=abs(weights@Bs).max(1);count+=len(preds);quiet+=sum(preds<=.22);under.extend(true_peak-preds)
    rows.append(dict(set=label,n=count,predicted_within_work_target=int(quiet),fraction=quiet/count,mean_underprediction=np.mean(under)))
save('template_diagnosis.csv',rows)
print(rows)
