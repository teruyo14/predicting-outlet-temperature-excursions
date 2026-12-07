"""Independent sign-resolved pointwise probabilities and Fourier transforms."""
from pathlib import Path
import csv, itertools, json
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results'
CODES = {k: np.array(v)/6 for k,v in {'C':[2,-6,5,-4,4], 'D':[-2,5,-4,6,-4], 'E':[2,4,5,-6,-4]}.items()}
D = 2*np.sin(.55)
def jumps(signs):
    return np.diff(np.exp(1j*1.1*np.r_[0,np.cumsum(signs)]))
def waveform(s,taps):
    return np.interp(s,np.arange(11)/10,np.r_[np.column_stack((np.zeros(5),taps)).ravel(),0])
def power(f,taps):
    center=(np.arange(5)+.5)/5
    return 2j*np.pi*f*.1*np.sinc(f/10)**2*(np.exp(-2j*np.pi*f[:,None]*center)@taps)
def from_segments(f,taps):
    slope=np.column_stack((10*taps,-10*taps)).ravel()
    return .1*np.sinc(f/10)*(np.exp(-2j*np.pi*f[:,None]*(np.arange(10)+.5)/10)@slope)
def integrate_signs(taps,cut):
    from scipy.stats import qmc
    # All 55 ordered time cells and all four chronological sign pairs.
    # A phasor is affine within each cell; its norm reaches a maximum at a vertex.
    active={}; bounds={}
    for s in itertools.product((-1,1),repeat=2):
        inc=jumps(s)
        cells=[]
        for j in range(10):
            for k in range(j,10):
                vertices=np.array([(a,b) for a in [j,j+1] for b in [k,k+1] if a<=b])/10
                vmax=np.max(np.abs(waveform(vertices[:,::-1],taps)@inc))
                if vmax>cut:cells.append((j,k))
                bounds[s]=max(bounds.get(s,0),vmax)
        active[s]=cells
    replicates=[]
    for rep in range(16):
        uv=qmc.Sobol(2,scramble=True,seed=69001+rep).random_base2(16)
        row=[]
        for s,cells in active.items():
            inc=jumps(s);value=0.
            for j,k in cells:
                age=(uv+np.array([j,k]))/10
                rad=abs(waveform(age[:,::-1],taps)@inc)
                phase=2/np.pi*np.arccos(np.minimum(1,cut/np.maximum(rad,1e-30)))
                value+=.02*np.mean(phase*(age[:,0]<=age[:,1])) # density 2, area .01
            row.append(value)
        replicates.append(row)
    return np.array(replicates),list(active),[len(cells) for cells in active.values()],list(bounds.values())
def polygon_check(taps, threshold, order=24):
    """Integrate directly inside the surviving ordered-cell triangles using phasor values."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    (z, v) = np.meshgrid((nodes+1)/2, (nodes+1)/2, indexing='ij')
    quadrature = weights[:,None]*weights[None,:]/4
    out = []
    for directions in itertools.product((-1,1),repeat=2):
        inc = jumps(directions)
        prob = 0.
        for j in range(10):
            for k in range(j,10):
                corners=np.array([(j+a,k+b) for a,b in itertools.product((0,1), repeat=2) if j+a<=k+b])/10
                spectrum=waveform(corners[:,::-1],taps)@inc
                radii=abs(spectrum)
                if max(radii)<=threshold:continue
                # For these test levels only one corner per surviving rectangle is above the level.
                assert j<k and sum(radii>threshold)==1 and directions[0]!=directions[1]
                which=np.argmax(radii);corner=corners[which]
                near=np.where(np.isclose(np.abs(corners-corner).sum(1),.1))[0]
                # Opposite signs give a collinear phasor. The contour inside each cell is straight.
                signed=np.real(spectrum*np.conj(spectrum[which])/radii[which])
                edges=(corners[near]-corner)*((radii[which]-threshold)/(radii[which]-signed[near]))[:,None]
                assert np.all(np.abs(edges).sum(1)<.1)
                ages=corner+(1-z*z)[...,None]*edges[0]+(z*z*(1-v*v))[...,None]*edges[1]
                actual=np.abs(waveform(ages[...,::-1],taps)@inc)
                phase=2/np.pi*np.arccos(np.minimum(1,threshold/actual))
                jac=4*z**3*v*abs(np.linalg.det(edges))
                prob+=2*np.sum(quadrature*jac*phase)
        out.append(float(prob))
    return out

def main():
    from scipy.integrate import quad
    OUT.mkdir(exist_ok=True)
    cuts=[1.84,1.87,1.90];result={};rows=[]
    for name,taps in CODES.items():
        result[name]={}
        for y in cuts:
            reps,signs,active,maxima=integrate_signs(taps,y)
            M=11*D/6
            integral=quad(lambda v:(M-v)*np.arccos(y/v),y,M,epsabs=1e-19,epsrel=1e-12)[0]
            opposite=96*integral/(5*np.pi*(10*D)**2) if name!='D' else 0.
            all_signs=opposite/2
            polygon=polygon_check(taps,y)
            assert abs(np.mean(polygon)-all_signs)<1e-15
            avg=reps.mean(axis=1)
            assert abs(avg.mean()-all_signs)<max(6*avg.std(ddof=1)/4,2e-10)
            for idx,ss in enumerate(signs):
                for rep,p in enumerate(reps[:,idx]):
                    rows.append((name,y,*ss,rep,p))
            result[name][str(y)]=dict(exact=all_signs,opposite=opposite,all_qmc=avg.mean(),all_polygon=np.mean(polygon),polygon_by_sign=polygon,qmc_se=avg.std(ddof=1)/4,active=active,maxima=maxima,conditional=reps.mean(0).tolist())
    f=np.unique(np.r_[np.linspace(0,18,1401),5.,10.,15.])
    scale=max(abs(power(np.linspace(0,18,1401),CODES['C']))**2)
    out={}
    for name,taps in CODES.items():
        arr=power(f,taps);direct=from_segments(f,taps)
        err=abs(arr-direct).max();assert err<1e-13
        out[name]=dict(max_complex_error=err,relative=(abs(power(np.array([0.,5,10,15]),taps))**2/scale).tolist(),power_5=abs(power(np.array([5.]),taps)[0])**2)
    p2=result['C']['1.87']['exact']
    with (ROOT/'inputs/poisson_terms.csv').open() as z: old=list(csv.DictReader(z))
    totals={n:sum((p2 if n=='C' else 0.)*float(v['weight']) if v['n']=='2' else float(v['contribution']) for v in old if v['code']==n) for n in 'CD'}
    data=dict(cuts=result,frequency=out,scale=scale,stationary=totals)
    with (OUT/'phase_replicates.csv').open('w') as z:
        writer=csv.writer(z);writer.writerow(['design','level','sign1','sign2','rep','conditional']);writer.writerows(rows)
    (OUT/'phase_spectrum.json').write_text(json.dumps(data,indent=2))
    print(result['C']['1.87'],out['C'],totals)
if __name__=='__main__':main()

