"""Exact projection of threshold-crossing histories onto the gap between the two commands."""
import argparse
from pathlib import Path
import numpy as np
from excursion_shape import roots
from l4_probability import size2, upper
from spacing import FROZEN, TAPS, Feasible, coded
from thermal import save_csv

def merge(parts):
    parts.sort()
    combined=[]
    for left,right in parts:
        if combined and left<=combined[-1][1]+1e-13:
            combined[-1]=(combined[-1][0],max(combined[-1][1],right))
        else:combined.append((left,right))
    return combined

def bands(h,dt,y,same):
    # Along any fixed gap, the norm is convex between consecutive breakpoints
    # of G(t) and G(t+gap). A feasible gap thus occurs with at least one knot.
    parts=[]
    lo=np.minimum(h[:-1],h[1:]);hi=np.maximum(h[:-1],h[1:])
    active=np.flatnonzero(upper(h,h,h.min(),h.max(),same)>y**2)
    for i in active:
        a=h[i]
        critical=roots(a,y,same)
        for j in np.flatnonzero(upper(a,a,lo,hi,same)>y**2):
            b0,b1=h[j],h[j+1]
            cuts=[0.,1.]
            if b0!=b1:
                cuts+=[(x-b0)/(b1-b0) for x in critical if lo[j]<x<hi[j]]
            split=sorted(cuts)
            for l,r in zip(split,split[1:]):
                if size2(a,b0+.5*(l+r)*(b1-b0),same)<=y**2:continue
                x,z=(j-i+l)*dt,(j-i+r)*dt
                parts.append((0. if x<=0<=z else min(abs(x),abs(z)),max(abs(x),abs(z))))
    return merge(parts) # interval endpoints are reported as limiting spacings

def run(root,out):
    rows=[]
    for r in (-4,-2.5,-2,-1.5,0,1.5,2,2.5,4):
        h=coded(np.load(root/f'single_center_R{r:g}.npz')['g'],.0125,TAPS)
        for s in (True,False):
            parts=bands(h,.0125,FROZEN,s)
            other=Feasible(h,.0125,FROZEN,(s,)).critical()
            assert abs(max((b for a,b in parts),default=0)-other)<1e-8
            for a,b in parts:
                rows.append(dict(R=r,direction='same' if s else 'return',inf_gap=a,sup_gap=b))
    save_csv(out/'gap_bands.csv',rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input',type=Path)
    p.add_argument('out',type=Path);a=p.parse_args();run(a.input,a.out)
