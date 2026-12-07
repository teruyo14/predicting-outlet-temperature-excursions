"""Two-event excursion probabilities for a uniformly sampled step response.
Times are uniform on [0,26] conditional on two jumps. Phase is integrated analytically.
"""
import argparse
from pathlib import Path
import csv
import numpy as np
from numpy.polynomial.legendre import leggauss

WINDOW=26.
ANGLE=1.1
D=2*np.sin(ANGLE/2)
COS=np.cos(ANGLE)

def code_d(g,dt):
    stride=round(4/dt)
    assert np.isclose(stride*dt,4)
    samples=round(WINDOW/dt)
    result=np.zeros(samples+1)
    for i,c in enumerate((-2,5,-4,6,-4)):
        count=min(len(g),len(result)-i*stride)
        result[i*stride:i*stride+count]+=c/6*g[:count]
    return result

def size2(a,b,same):
    if same:return D**2*(a*a+b*b+2*COS*a*b)
    return D**2*(a-b)**2

def upper(left,right,low,high,same):
    return np.maximum.reduce([size2(a,b,same) for a in (left,right) for b in (low,high)])

def masses(h,dt,cut,order,block=1):
    # Keep the extrema of *all* samples in each quadrature block, including the last endpoint.
    start=np.arange(0,len(h)-1,block)
    stop=np.minimum(start+block,len(h)-1)
    lo=np.minimum(np.minimum.reduceat(h,start),h[stop])
    hi=np.maximum(np.maximum.reduceat(h,start),h[stop])
    nodes,weights=leggauss(order);nodes=(nodes+1)/2;weights=weights/2
    totals=[];cut2=cut*cut
    for same in (True,False):
        active=np.flatnonzero(upper(lo,hi,lo.min(),hi.max(),same)>cut2)
        aa,bb=lo[active],hi[active]
        jj,kk=np.nonzero(np.triu(upper(aa[:,None],bb[:,None],aa,bb,same)>cut2))
        points=start[active,None]+(stop-start)[active,None]*nodes
        k=points.astype(int);part=points-k
        values=h[k]*(1-part)+h[k+1]*part
        duration=(stop-start)[active]*dt
        total=0.
        for offset in range(0,len(jj),128):
            j=jj[offset:offset+128];k=kk[offset:offset+128]
            a2=size2(values[j,:,None],values[k,None,:],same)
            allowed=a2>cut2
            phase=np.zeros_like(a2)
            phase[allowed]=(2/np.pi)*np.arctan2(np.sqrt(a2[allowed]-cut2),cut)
            cell=(phase@weights)@weights
            total+=np.sum(cell*duration[j]*duration[k]*np.where(j==k,1,2))
        totals.append(total/(2*WINDOW**2))
    return totals

def run(root,output):
    from thermal import save_csv
    rows=[];onset=[]
    device=1.87*np.load(root/'single_center_R0.npz')['g'].max()
    absolute=.6070689677136517
    for mode in ('sampled','dense','half_step'):
        if mode=='sampled':
            base=.0125;ref=device;rs=(-4,-2.5,-2,-1.5,0,1.5,2,2.5,4)
        else:
            den=1 if mode=='dense' else 2
            path=output/f'dense_R0_div{den}.npz'
            if not path.exists() or not (output/f'dense_R-2_div{den}.npz').exists():continue
            a=np.load(path);base=float(a['dt']);ref=1.87*a['g'].max();rs=(-2,)
        for r in rs:
            f=(root/f'single_center_R{r:g}.npz') if mode=='sampled' else (output/f'dense_R{r}_div{den}.npz')
            g=np.load(f)['g'];h=code_d(g,base);peak=np.max(abs(h))
            limit=max(2*np.sin(ANGLE)*peak,D*np.ptp(h))
            specs={'within_grid':ref,'cpu_absolute':absolute,'per_rotation':1.87*g.max()}
            if mode!='sampled':specs['frozen_L4_sample']=device
            for name,cut in specs.items():
                # Use smaller bins for narrow margins and verify at two quadrature orders.
                block=1 if mode=='sampled' else round(.00125/base) if name in ('within_grid','frozen_L4_sample') else round(.00625/base)
                v=masses(h,base,cut,12,block);w=masses(h,base,cut,24,block)
                rows.append(dict(series=mode,R=r,threshold=name,y=cut,M2=limit,ratio=limit/cut,
                                 P2=sum(w),P2_order12=sum(v),same_sign=w[0],opposite_sign=w[1]))
            if r!=-2:continue
            # For a nondegenerate, unique maximum in |h| the same-sign branch controls near onset.
            j=np.argmax(abs(h));h0=abs(h[j])
            hlocal=np.sign(h[j])*h
            curvature=(2*hlocal[j]-hlocal[j-1]-hlocal[j+1])/base**2
            coeff=8*np.sqrt(2)*h0/(3*curvature*WINDOW**2)
            for eps in (.01,.003,.001,.0003,.0001,.00003):
                cut=(1-eps)*limit
                block=1 if mode=='sampled' else max(1,round(.00125/base))
                a,b=masses(h,base,cut,24,block)
                onset.append(dict(series=mode,R=r,eps=eps,P2=a+b,normalized=(a+b)/eps**1.5,
                                  same_sign=a,opposite_sign=b,curvature=curvature,
                                  local_smooth_coefficient=coeff if mode!='sampled' else ''))
    save_csv(output/'two_event.csv',rows);save_csv(output/'onset_l4.csv',onset)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args();run(a.input,a.output)
