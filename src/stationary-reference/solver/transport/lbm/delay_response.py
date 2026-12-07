"""Admissible return-command spacings for delayed, actuator-filtered heater responses."""
import numpy as np
from scipy.signal import lfilter
from spacing import D,FROZEN,TAPS

def filtered(g,dt,kind,sd):
    """Piecewise-linear input, exact filter output at the common clock; sd is lag std."""
    if sd==0:return g.copy()
    # Keep a common long window for the first-order tail; the box has finite support.
    if kind=='box':
        width=np.sqrt(12)*sd
        x=np.r_[g,np.zeros(int(np.ceil(width/dt))+2)]
        edges=np.arange(len(x))*dt
        mass=np.r_[0,np.cumsum((x[:-1]+x[1:])*.5*dt)]
        at=np.maximum(0,edges-width);i=np.minimum((at/dt).astype(int),len(x)-2)
        off=at-i*dt
        previous=mass[i]+x[i]*off+(x[i+1]-x[i])*off**2/(2*dt)
        return (mass-previous)/width
    if kind!='exponential':raise ValueError(kind)
    x=np.r_[g,np.zeros(int(np.ceil(36*sd/dt))+2)]
    a=np.exp(-dt/sd);b=-np.expm1(-dt/sd);f=1-b/(dt/sd)
    return lfilter([f,b-f],[1,-a],x)

def train(g,dt,command,taps=TAPS):
    q=np.asarray(command)/dt;i=np.rint(q).astype(int)
    if np.max(abs(q-i))>1e-7:raise ValueError('Delay off clock')
    out=np.zeros(len(g)+i.max()+1)
    for k,c in zip(i,taps,strict=True):out[k:k+len(g)]+=c*g
    return out

def projection(h,dt,cut):
    """Continuous gap projection of the linearly interpolated signed record, return branch.
    For a fixed knot value its feasible partners form a union of open intervals.
    Interval closure endpoints agree with the exact threshold roots."""
    from spacing_bands import merge
    high=h.max();low=h.min();b=cut/D
    indices=np.flatnonzero((h-low>b)|(high-h>b))
    pieces=[]
    for i in indices:
        for sign in [1,-1]:
            direction=sign*(h[i]-h)-b
            yes=direction>0
            if not yes.any():continue
            runs=np.diff(np.r_[False,yes,False].astype(np.int8))
            for j,k in zip(np.flatnonzero(runs==1),np.flatnonzero(runs==-1)-1):
                left=j if j==0 else j-direction[j]/(direction[j]-direction[j-1])
                right=k if k==len(h)-1 else k+direction[k]/(direction[k]-direction[k+1])
                a,z=left-i,right-i
                pieces.append((0. if a<=0<=z else min(abs(a),abs(z))*dt,max(abs(a),abs(z))*dt))
    return merge(pieces)

def pulse_source(root,r):
    return np.load(root/f'single_center_R{r:g}.npz')['g']

def clock(detune,spacing=4):
    return np.arange(5)*spacing+np.array([0,0,0,0,detune])

def twins(alpha,b_times,design):
    """Common two-tap factor convolved with a three-delay factor or its reflection."""
    b_times=np.asarray(b_times,dtype=float)
    b=np.array([2.,-2.,1.,-2.])
    if design=='D':b_times=b_times[-1]-b_times
    elif design!='C':raise ValueError(design)
    t=np.r_[b_times,alpha+b_times];c=np.r_[b,-2*b]/6
    return t,c
