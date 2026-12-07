"""Exceedance at the end of a finite window with exactly two separated commands."""
import argparse
from itertools import permutations
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import leggauss
from excursion_shape import CODES, coded, tent_probability
from l4_probability import D, size2, upper, masses
from thermal import save_csv

ROOT = Path(__file__).resolve().parents[1]
FROZEN = .6259196744110879
TAPS = np.array(CODES['D'])/6

class Feasible:
    """Exact strict threshold test on a gap-clipped piecewise linear time record."""
    def __init__(self, h, dt, cut, branches=(False,True)):
        self.h, self.dt, self.cut2 = h, dt, cut**2
        self.lo, self.hi = np.minimum.accumulate(h), np.maximum.accumulate(h)
        # An eligible point has at least one knot on a horizontal or vertical edge.
        self.branches = branches
        self.active = [np.flatnonzero(upper(h,h,self.lo[-1],self.hi[-1],s)>self.cut2)
                       for s in branches]

    def __call__(self, gap):
        h, dt, n = self.h, self.dt, len(self.h)
        k, frac = divmod(gap/dt, 1.)
        k = int(k)
        for s, active in zip(self.branches,self.active):
            lag = k+int(frac>0)
            j = active[active>=lag]
            if len(j) and np.any(upper(h[j],h[j],self.lo[j-lag],self.hi[j-lag],s)>self.cut2):
                return True
            if frac:
                i = active[active+k+1<n]
                if np.any(size2(h[i],h[i+k]*(1-frac)+frac*h[i+k+1],s)>self.cut2):
                    return True
                j = active[active>=k+1]
                if np.any(size2(h[j],h[j-k]*(1-frac)+frac*h[j-k-1],s)>self.cut2):
                    return True
        return False

    def critical(self):
        if not self(0): return 0.
        low,high=0.,(len(self.h)-1)*self.dt
        for _ in range(39):
            mid=(low+high)/2
            if self(mid):low=mid
            else: high=mid
        return (low+high)/2

def extrema(h, block):
    start=np.arange(0,len(h)-1,block)
    stop=np.minimum(start+block,len(h)-1)
    lo=np.minimum(np.minimum.reduceat(h,start),h[stop])
    hi=np.maximum(np.maximum.reduceat(h,start),h[stop])
    return start,stop,lo,hi

def integrate(h, dt, cut, gap, order, block):
    """Integrate phase analytically, then ordered times on clipped block rectangles."""
    W=(len(h)-1)*dt
    start,stop,lo,hi=extrema(h,block)
    nodes,w=leggauss(order); nodes=(nodes+1)/2;w=w/2
    def sample(t):
        idx=np.clip(t/dt,0,len(h)-1)
        k=np.minimum(idx.astype(int),len(h)-2)
        return h[k]+(idx-k)*(h[k+1]-h[k])
    totals=[]
    for same in (True,False):
        sel=np.flatnonzero(upper(lo,hi,lo.min(),hi.max(),same)>cut**2)
        l,r=lo[sel],hi[sel]
        jj,kk=np.nonzero(np.triu(upper(l[:,None],r[:,None],l,r,same)>cut**2))
        j,k=sel[jj],sel[kk]
        use=(stop[k]-start[j])*dt>gap
        j,k=j[use],k[use]
        total=0.
        for off in range(0,len(j),80):
            i=j[off:off+80]; m=k[off:off+80]
            a,b=start[i]*dt,stop[i]*dt
            c,d=start[m]*dt,stop[m]*dt
            for triangular in (False,True):
                left,right=(np.maximum(a,c-gap),np.minimum(b,d-gap)) if triangular else (a,np.minimum(b,c-gap))
                ok=right>left
                if not ok.any():continue
                width=(right-left)[ok,None]
                x=left[ok,None]+width*nodes
                bot=x+gap if triangular else c[ok,None]
                height=d[ok,None]-bot
                y=bot[:,:,None]+height[:,:,None]*nodes
                A2=size2(sample(x)[:,:,None],sample(y),same)
                phase=2/np.pi*np.arctan2(np.sqrt(np.maximum(0.,A2-cut**2)),cut)
                total+=np.sum(width[:,0]*(((phase@w)*height)@w))
        totals.append(total/(W-gap)**2)
    return totals

def bounds(h,dt,cut,gap):
    """Enclose the integral from cellwise amplitude bounds and exact allowed area."""
    from l4_probability_bounds import phase
    W=(len(h)-1)*dt
    left=np.minimum(h[:-1],h[1:]);right=np.maximum(h[:-1],h[1:])
    totals=np.zeros(2)
    for same in (False,True):
        active=np.flatnonzero(upper(left,right,left.min(),right.max(),same)>cut**2)
        lo=left[active];hi=right[active];mid=(lo+hi)/2;rad=(hi-lo)/2
        for off in range(0,len(active),64):
            sl=slice(off,off+64)
            z=gap/dt-(active-active[sl,None])
            f=np.where(z<0,1-.5*np.clip(1+z,0,1)**2,.5*np.clip(1-z,0,1)**2)
            top=np.sqrt(upper(lo[sl,None],hi[sl,None],lo,hi,same))
            bot=np.maximum(0,np.sqrt(size2(mid[sl,None],mid,same))-D*(rad[sl,None]+rad))
            totals+=np.array([(phase(a,cut)*f).sum() for a in (bot,top)])
    return totals*(dt/(W-gap))**2

def local(h,dt):
    j=np.argmax(abs(h)); sig=np.sign(h[j]); H=abs(h[j])
    curvature=sig*(2*h[j]-h[j-1]-h[j+1])/dt**2
    return 2*np.sin(1.1)*H,H,curvature

def law(q):
    return (1-q)**2*(1+q/2) if q<1 else 0.

def ideal(out):
    p=tent_probability(np.array(CODES['C'])/6,1.87,32)
    rows=[]
    for v in permutations(CODES['C']):
        h=np.zeros(11);h[1::2]=np.array(v)/6
        k=abs(v.index(-6)-v.index(5))
        test=Feasible(h,.1,1.87)
        assert test(0) and test(.5)==(k>=3)
        # Only the -6 and +5 peaks can cross. All crossing ages lie within
        # (1+5/6-y/D)/(10*5/6) of their center separation.
        slop=(1+5/6-1.87/D)/(10*5/6)
        assert (k/5-slop>.5 if k>=3 else k/5+slop<.5)
        rows.append(dict(taps=' '.join(map(str,v)),bins=k,unrestricted=p,
                         min_gap_half=int(test(.5)),conditional_half=4*p if k>=3 else 0,
                         critical_gap=test.critical()))
    save_csv(out/'gap_permutations.csv',rows)

def checks():
    # Flat waveform has gap-independent conditional probability; diagonal cuts are exact.
    h=np.full(38,.8);dt=.1;cut=.5
    ref=np.arccos(cut/np.sqrt(size2(.8,.8,True)))/np.pi
    for gap in (0,.24,1.2,3.61):
        assert abs(sum(integrate(h,dt,cut,gap,12,4))-ref)<1e-13
    # Compare clipped-polygon vertex test against exhaustive cell clipping on an
    # irregular oscillatory record; this does not use active sets or prefix extrema.
    rng=np.random.default_rng(70299)
    for _ in range(35):
        h=rng.normal(size=10);gap=rng.uniform(0,8.2);points=[]
        for i in range(9):
            for j in range(i,9):
                for x in (i,i+1):
                    for z in (j,j+1):
                        if z-x>=gap:points.append((x,z))
                    if j<=x+gap<=j+1:points.append((x,x+gap))
                for z in (j,j+1):
                    if i<=z-gap<=i+1:points.append((z-gap,z))
        a,b=np.interp(np.array(points).T,np.arange(10),h)
        peak=np.sqrt(max(size2(a,b,s).max() for s in (False,True)))
        assert Feasible(h,1,peak*(1-1e-8))(gap)
        assert not Feasible(h,1,peak*(1+1e-8))(gap)

def run(root,series,out):
    checks();ideal(out)
    fixed=[];shapes=[];checksums=[];pulses=[]
    def cap(h,dt,r,grid,pulse_peak):
        test=Feasible(h,dt,FROZEN)
        m,H,k=local(h,dt)
        eps=1-FROZEN/m
        resolved=grid=='L4' or (r in (-2.5,2.5) and grid in ('112x80x40','128x96x48'))
        at_one=integrate(h,dt,FROZEN,1.,28,max(1,round(.003/dt))) if resolved else ('','')
        p0=sum(masses(h,dt,FROZEN,32,max(1,round(.0011/dt)))) if r==-2 else ''
        fixed.append(dict(R=r,grid=grid,dt=dt,M_same=m,M_opposite=D*np.ptp(h),P0_marginal=p0,
                          pulse_peak=pulse_peak,return_isolated=D*(5/3)*pulse_peak,
                          cut=FROZEN,exceeds=int(test(0)),gap_critical=test.critical(),
                          gap_same_local_estimate=np.sqrt(8*H*eps/k) if grid!='L4' and eps>0 else '',
                          P_gap_one_same=at_one[0],P_gap_one_opposite=at_one[1],
                          gap_same=Feasible(h,dt,FROZEN,(True,)).critical(),
                          gap_opposite=Feasible(h,dt,FROZEN,(False,)).critical(),
                          exceeds_gap_point1=int(test(.1)),exceeds_gap_one=int(test(1.))))
        return m,H,k
    for r in (-4,-2.5,-2,-1.5,0,1.5,2,2.5,4):
        with np.load(root/f'single_center_R{r:g}.npz') as f:
            g=f['g'];h=coded(g,.0125,TAPS)
            if abs(r)==2.5:
                pulses.extend(dict(R=r,grid='L4',time=i*.0125,g=g[i]) for i in range(32,73))
        cap(h,.0125,r,'L4',g.max())
    grids=['64x32x16','80x48x24','96x64x32','96x80x40','112x64x32','112x80x40','128x96x48']
    for grid in grids:
        for r in ((-2,0,-2.5,2.5) if grid in ('112x80x40','128x96x48') else (-2,0)):
            tag='dense' if grid=='96x64x32' else 'mesh_'+grid
            path=series/f'{tag}_R{r}_div2.npz'
            if not path.exists(): raise FileNotFoundError(path)
            with np.load(path) as f:dt=float(f['dt']);g=f['g'];h=coded(g,dt,TAPS)
            m,H,k=cap(h,dt,r,grid,g.max())
            if abs(r)==2.5:
                pulses.extend(dict(R=r,grid=grid,time=i*.0125,g=g[round(i*.0125/dt)]) for i in range(32,73))
            if r not in (-2,0) or grid not in ('64x32x16','96x64x32','112x80x40','128x96x48'):continue
            for eps in (.001,.0003,.0001):
                cut=m*(1-eps);dist=np.sqrt(8*H*eps/k)
                block=max(1,round(.0011/dt))
                ref=sum(masses(h,dt,cut,32,block))
                for q in (0,.25,.5,.75,.9,1.,1.1):
                    gap=q*dist
                    v,w=[sum(integrate(h,dt,cut,gap,o,block)) for o in (14,28)]
                    retained=w*(1-gap/26)**2/ref
                    if grid in ('112x80x40','128x96x48') and r==-2 and eps==.0001 and q in (.5,.9):
                        low,high=bounds(h,dt,cut,gap)
                        assert low<w<high
                        checksums.append(dict(grid=grid,R=r,eps=eps,q=q,P_cond=w,lower=low,upper=high))
                    shapes.append(dict(grid=grid,R=r,eps=eps,q=q,dt=dt,cut=cut,
                                       gap=gap,gap_scale=dist,P0=ref,P_cond=w,order14=v,
                                       retained=retained,prediction=law(q)))
        print('computed',grid,flush=True)
    save_csv(out/'gap_pulses.csv',pulses)
    save_csv(out/'gap_bounds.csv',checksums)
    save_csv(out/'gap_fixed.csv',fixed);save_csv(out/'gap_shape.csv',shapes)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input',type=Path)
    p.add_argument('--series',type=Path,default=ROOT/'results/l4')
    p.add_argument('--out',type=Path,default=ROOT/'results/focused')
    args=p.parse_args();run(args.input,args.series,args.out)
