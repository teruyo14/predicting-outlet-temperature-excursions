"""Post-outcome checks at the difficult high-Re corner of the new heater panel."""
from shape_transfer import *
from forecast import extrema
from concurrent.futures import ProcessPoolExecutor
def check_one(item):
    sign,n=item;case=cases()[15];a,re,r,c,k,alpha,_=case;h=sha(SH/'prediction_lock.json')
    standard=forecast.profiles;forecast.profiles=lambda x:np.stack([standard(x)[:,0],shape(x,n)],axis=1)
    try:
        with np.load(pathflow(a,re,r*sign,32)) as z:t,y=forecast.trace(z['u'][0],z['v'],z['w'],c,k,alpha,32,64)
        np.savez_compressed(SH/'audit'/(key(case)+f'_{sign:+d}_{n}_rank64.npz'),t=t,y=y[:,1])
    finally:forecast.profiles=standard
    directs((15,sign,n,'fine',h))
    if n!='cosine':
        orig=reference.direct
        def noax(item,lock,directory):
            saved=reference.thermal_inputs
            def suppress(*args):
                arrays,div=saved(*args);arrays[5].fill(0);return arrays,div
            try:
                reference.thermal_inputs=suppress
                return orig(item,lock,SH/'audit')
            finally:reference.thermal_inputs=saved
        try:
            reference.direct=noax
            directs((15,sign,n,'medium',h))
        finally:reference.direct=orig
    print(sign,n,flush=True)
if __name__=='__main__':
    (SH/'audit').mkdir(exist_ok=True)
    with ProcessPoolExecutor(2) as p:list(p.map(check_one,[(s,n) for s in [-1,1] for n in NAMES]))

