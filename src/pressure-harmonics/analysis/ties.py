"""Co-maximising commands, and a physical check for a common extremum before switch-off."""
from pathlib import Path
import numpy as np,pandas as pd,zipfile,io,json
D=Path(__file__).resolve().parent;O=D/'derived'
ranks=pd.read_csv(O/'rank.csv');cases=ranks[ranks.model=='phase'].set_index(['grid','case','phase']).sort_index()
lags=np.array([.25,.375,.5,.625,.75,.875,1.,1.25,1.5]);rows=[]
with zipfile.ZipFile(D/'Rotating_Duct_R74_GPU_Results.zip') as z,zipfile.ZipFile(D/'R74_CPU_reference.zip') as cpu:
 for (g,c),ss in cases.groupby(level=[0,1]):
    if g=='cpu12':
        with np.load(io.BytesIO(cpu.read('cpu12/'+c+'.npz'))) as v:ys=v['y']
    for i in range(16):
        if g=='cpu12':y=ys[i]
        else:
            with np.load(io.BytesIO(z.read(f'raw/{g}/{c}/phase{i:02d}.npz'))) as v:y=v['y']
        Y=y[1:];P=abs(Y).max(1);M=P.max();time=abs(Y).argmax(1);stop=np.round(64*lags).astype(int)
        j=np.argmax(P);k=np.where(lags==ss.loc[(g,c,i),'lag'])[0].item()
        eq=np.flatnonzero(P==M);eqnum=np.flatnonzero((M-P)/M<=1e-12)
        E=(M-P[k])/M
        prefix=np.max([np.max(abs(row[:n+1]-y[0,:n+1])) for row,n in zip(Y,stop)])
        common=int(len(eqnum)>1 and np.max(abs(y[0,:min(stop[eqnum])+1])) >= M*(1-1e-12))
        rows.append(dict(grid=g,case=c,phase=i,earliest=lags[j],pred=lags[k],exact_ties=len(eq),numeric_ties=len(eqnum),common_step=common,
            prefix_sup=prefix,exact_match=int(k==j),same_maximum=int(P[k]==M),same_numerical_max=int(E<=1e-12),earliest_numeric=float(lags[eqnum[0]]),
            winner_time=time[j]/64,alt_time=time[k]/64,equal_lags=' '.join(map(str,lags[eqnum])),
            amplitude_loss=E,lag075_peak=P[4],lag150_peak=P[8],lag075_time=time[4]/64,lag150_time=time[8]/64))
d=pd.DataFrame(rows);d.to_csv(O/'ties.csv',index=False)
for g,b in d.groupby('grid'):
 print(g,'starts',len(b),'multiple_exact',sum(b.exact_ties>1),'multiple_numeric',sum(b.numeric_ties>1),'pre-return-explained',b.common_step.sum(),'argmax',b.exact_match.sum(),'exact_amp',b.same_maximum.sum(),'numerical_amp',b.same_numerical_max.sum(),'prefix error',b.prefix_sup.max())
print(d[(d.case=='A4_P1_Re9_E45_H0_R+4') & (d.phase==15)].to_string(index=False))
