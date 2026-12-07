"""Two-jump probabilities from signed temperature occupation and local peak geometry."""
from pathlib import Path
import argparse
from itertools import permutations, product, combinations_with_replacement
import numpy as np
from numpy.polynomial.legendre import leggauss
from l4_probability import ANGLE, D, COS, masses, size2
from thermal import save_csv

CODES = {'C':(2,-6,5,-4,4), 'D':(-2,5,-4,6,-4), 'E':(2,4,5,-6,-4)}
EPS = (.01,.003,.001,.0003,.0001,.00003)
ROOT = Path(__file__).resolve().parents[1]
S = ROOT/'results/l4'

def third_limit(sequence):
    # On each ordered knot cell the phasor is affine and its norm is convex.
    knots = np.zeros(11)
    knots[1::2] = np.array(sequence)/6
    ages = np.array(list(combinations_with_replacement(range(len(knots)),3)))[:,::-1]
    directions = np.array(list(product([-1,1], repeat=3)))
    angles = np.c_[np.zeros(8), ANGLE*np.cumsum(directions,axis=1)]
    increments = np.diff(np.exp(1j*angles),axis=1)
    amplitudes = np.abs(knots[ages] @ increments.T)
    i,j = np.unravel_index(np.argmax(amplitudes),amplitudes.shape)
    return amplitudes[i,j], tuple(ages[i]/10), tuple(directions[j])

def roots(x, cut, same):
    if not same:
        return (x-cut/D,x+cut/D)
    disc=(cut/D)**2-(1-COS**2)*x*x
    if disc<0: return ()
    off=np.sqrt(disc)
    return (-COS*x-off,-COS*x+off)

def tent_probability(taps,cut,order):
    """Push forward each tent exactly, then integrate on clipped amplitude intervals."""
    nodes,weights=leggauss(order)
    angle=(nodes+1)*np.pi/4
    unit=np.sin(angle)**2
    weights=weights*np.sin(2*angle)*np.pi/4
    result=0.
    for a in taps:
        a0,a1=sorted((0.,a))
        for b in taps:
            b0,b1=sorted((0.,b))
            for same in (False,True):
                if max(size2(x,z,same) for x in (a0,a1) for z in (b0,b1))<=cut**2:continue
                split=[v for z in (b0,b1) for v in roots(z,cut,same)]
                if same:split.extend([-cut/(D*np.sin(ANGLE)),cut/(D*np.sin(ANGLE))])
                split=sorted({a0,a1,*[v for v in split if a0<v<a1]})
                prob=0.
                for lo,hi in zip(split,split[1:]):
                    for x,wx in zip(lo+(hi-lo)*unit,weights*(hi-lo)):
                        limits=sorted({b0,b1,*[v for v in roots(x,cut,same) if b0<v<b1]})
                        for low,high in zip(limits,limits[1:]):
                            if size2(x,(low+high)/2,same)<=cut**2:continue
                            y=low+(high-low)*unit
                            reduced=np.maximum(0,size2(x,y,same)-cut**2)
                            phase=2/np.pi*np.arctan2(np.sqrt(reduced),cut)
                            prob+=wx*(high-low)*np.dot(weights,phase)
                result+=.5*prob/(abs(a*b)*len(taps)**2)
    return result

def ceiling(maximum,minimum):
    same=2*np.sin(ANGLE)*max(maximum,-minimum)
    opposite=D*(maximum-minimum)
    return max(same,opposite), 'same' if same>opposite else 'opposite'

def sharp_coefficient(taps,branch):
    # Each tent is 1/5 of the time window wide and the two sides have equal slope.
    if branch=='same':
        a=b=5.; multiplicity=1
    else:
        span=np.ptp(taps)
        a=10*max(taps)/span; b=10*abs(min(taps))/span; multiplicity=2
    return multiplicity*16*np.sqrt(2)/(15*np.pi*a*b)

def coded(g,dt,taps):
    stride=round(4/dt);h=np.zeros(round(26/dt)+1)
    for i,c in enumerate(taps):h[i*stride:i*stride+len(g)]+=c*g
    return h

def smooth_coefficient(h,dt,branch):
    jp,jm=np.argmax(h),np.argmin(h)
    kp=(2*h[jp]-h[jp-1]-h[jp+1])/dt**2
    km=(h[jm-1]+h[jm+1]-2*h[jm])/dt**2
    if branch=='same':
        peak,curv=(h[jp],kp) if h[jp]>-h[jm] else (-h[jm],km)
        return 8*np.sqrt(2)*peak/(3*curv*26**2)
    return 8*np.sqrt(2)*(h[jp]-h[jm])/(3*np.sqrt(kp*km)*26**2)

def main(output):
    output.mkdir(exist_ok=True,parents=True)
    pairs=[];edge=[];tests=[]
    ideal={}
    for code,values in CODES.items():
        taps=np.array(values)/6
        limit,branch=ceiling(max(taps),min(taps))
        p=tent_probability(taps,1.87,32)
        ideal[code]=p
        corr=np.correlate(values,values,'full')[4:]
        m3, ages, signs=third_limit(values)
        pairs.append(dict(code=code,taps=str(values),autocorrelation=' '.join(map(str,corr)),M2=limit,branch=branch,p2=p,M3=m3,witness_ages=' '.join(map(str,ages)),witness_signs=' '.join(map(str,signs))))
        if code=='E':continue
        coef=sharp_coefficient(taps,branch)
        for eps in EPS:
            q,w=[tent_probability(taps,limit*(1-eps),order) for order in (20,40)]
            edge.append(dict(series='ideal',grid='analytic',R='',code=code,branch=branch,eps=eps,M2=limit,power=2.5,coefficient=coef,prediction=coef*eps**2.5,prob=w,lower_order=q))
    ref=3.5836001315590744e-6
    assert abs(ideal['C']-ref)<1e-14 and abs(ideal['C']-ideal['E'])<1e-16 and ideal['D']==0
    grids=['64x32x16','80x48x24','96x64x32','112x80x40']
    for grid in grids:
        tag='dense' if grid=='96x64x32' else 'mesh_'+grid
        for r in [0,-2]:
            with np.load(S/f'{tag}_R{r}_div2.npz') as f:
                dt=float(f['dt']);g=f['g']
            for code,values in list(CODES.items())[:2]:
                h=coded(g,dt,np.array(values)/6)
                limit,branch=ceiling(max(h),min(h))
                coef=smooth_coefficient(h,dt,branch)
                for eps in EPS:
                    cut=limit*(1-eps)
                    block=max(1,round(.0006/dt))
                    q,w=[sum(masses(h,dt,cut,order,block)) for order in (16,32)]
                    edge.append(dict(series='duct',grid=grid,R=r,code=code,branch=branch,eps=eps,M2=limit,power=1.5,coefficient=coef,prediction=coef*eps**1.5,prob=w,lower_order=q))
    # Every permutation retains signed occupation, while integer autocorrelations need not agree.
    sequences=set(permutations(CODES['C']))
    spectra={tuple(np.correlate(q,q,'full')[4:]) for q in sequences}
    aligned=sum(tuple(np.correlate(q,q,'full')[4:])==tuple(np.correlate(CODES['C'],CODES['C'],'full')[4:]) for q in sequences)
    ceilings=[dict(taps=' '.join(map(str,q)),M3=third_limit(q)[0]) for q in sorted(sequences)]
    save_csv(output/'ordered_ceilings.csv',ceilings)
    tests.append(dict(permutations=len(sequences),distinct_spectra=len(spectra),with_C_spectrum=aligned,common_p2=ideal['C']))
    save_csv(output/'twins.csv',pairs);save_csv(output/'shape.csv',edge);save_csv(output/'permutations.csv',tests)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('output',type=Path);main(ap.parse_args().output)
