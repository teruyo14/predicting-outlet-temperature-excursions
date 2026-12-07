"""Extract local bands from the full composite step record and independent direct runs."""
from pathlib import Path
from itertools import product
import csv
import numpy as np
from scipy.optimize import brentq
here=Path(__file__).resolve().parent
saved=here/'histories'; results=here/'tables';results.mkdir(exist_ok=True)
limit=.6259196744110879; lag=12.35; d=2*np.sin(.55)
def write(name,rows):
    with (results/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def data(path):
    with np.load(path) as f:return f['time'],f['g']
def waveform(t,g,a=5/6,b=4/6):
    dt=t[1]; shifts=np.rint(np.array([0,4,8,12,16.35])/dt).astype(int)
    G=np.zeros(len(t)+shifts[-1]+1)
    for j,c in zip(shifts,[-2/6,a,-4/6,6/6,-b]):
        G[j:j+len(g)]+=c*g
    time=np.arange(len(G))*dt
    def y(x,l):
        return d*(np.interp(x,time,G,left=0,right=0)-np.interp(x-l,time,G,left=0,right=0))
    def segment(l):
        # Fixed window isolates the pulse pair from all other scheduled starts.
        lo,hi=16.35,17.5
        fixed=time[(time>=lo)&(time<=hi)]
        moved=time[(time>=lo-l)&(time<=hi-l)]+l
        x=np.unique(np.r_[lo,fixed,moved,hi]);return x,-y(x,l)
    return y,segment
def metrics(segment,threshold):
    x,h=segment(lag);j=np.argmax(h); m=h[j]-threshold
    if m<=0:return dict(peak=h[j],time=x[j],margin=m,left=np.nan,right=np.nan,width=0.,duration=0.,ratio=np.nan)
    # Find connected components containing the central maximum.
    k1,k2=j,j
    while k1>0 and h[k1-1]>threshold:k1-=1
    while k2<len(h)-1 and h[k2+1]>threshold:k2+=1
    def crossing(i):
        return x[i]+(x[i+1]-x[i])*(threshold-h[i])/(h[i+1]-h[i])
    duration=crossing(k2)-crossing(k1-1)
    def margin(l):return segment(l)[1].max()-threshold
    roots=[]
    for sign in [-1,1]:
        inner=lag
        for distance in np.arange(.01,.901,.01):
            outer=lag+sign*distance
            if margin(outer)<0:break
            inner=outer
        else:raise ValueError('Isolated gap root was not bracketed')
        roots.append(brentq(margin,*sorted([inner,outer]),xtol=2e-13))
    left,right=roots
    return dict(peak=h[j],time=x[j],margin=m,left=left,right=right,width=right-left,
                duration=duration,ratio=(right-left)/duration)
def analyze():
    bands=[];wall=[];rotation=[];geometry=[]
    for f in sorted(saved.glob('*.npz')):
        prefix=f.stem.split('_');grid=prefix[0]; ns=int(prefix[1][4:]);order=int(prefix[2][2:]);cross=int(prefix[3][5:])
        sub=int(prefix[4][3:]);end=float(prefix[5][3:]);direct=int(prefix[6][-1])
        axes=[-1,-1] if len(prefix)==7 else [int(prefix[7][4:]),int(prefix[8])]
        t,g=data(f)
        common=dict(grid=grid,solid=ns,axial_order=order,centered=cross,sub=sub,axial_sign=axes[0],secondary_sign=axes[1])
        if end==1.25:
            j=np.argmax(g)
            rotation.append(dict(**common,p=g[j],tp=t[j]))
        if end==1:
            j=np.argmax(g)
            wall.append(dict(**common,p=g[j],tp=t[j]))
        if end==10:
            wave,seg=waveform(t,g);meta=metrics(seg,limit)
            direct_file=f.with_name(f.name.replace('end10_direct0','end17.5_direct1'))
            err=''; peak_direct=''
            if direct_file.is_file():
                td,yd=data(direct_file)
                err=np.max(abs(wave(td,lag)-yd))
                peak_direct=min(yd[(td>=16.35)&(td<=17.5)])
            bands.append(dict(**common,p=max(g),tail=g[-1],**meta,direct=peak_direct,maxerr=err))
            if axes==[-1,-1] and grid=='192x144x72':
                for r in [1,1.25,2,4,9,16]:
                    a,b=1.5*r/(1+r),1.5/(1+r)
                    wave,seg=waveform(t,g,a,b)
                    p=seg(lag)[1].max()
                    for frac in [.0005,.001,.002,.004]:
                        row=metrics(seg,p*(1-frac))
                        geometry.append(dict(a=a,b=b,r=r,relative_margin=frac,pred=(r+1)/np.sqrt(r),**row))
    for name,group in [('bands',bands),('refinement',wall),('velocity_exchange',rotation),('weight_sweep',geometry)]:
        if group:write(name+'.csv',group)
if __name__=='__main__':analyze()
