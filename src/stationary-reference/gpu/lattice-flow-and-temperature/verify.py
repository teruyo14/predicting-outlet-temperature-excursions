from flow import *
from explicit_heat import explicit,response
def parity(engine):
    xp,run=engine;cpu=cpu_engine()[1];rng=np.random.default_rng(4403);res={}
    for q in (19,27):
        c,w,l=velocities(q); d=Domain(5,7,13,q,1.27,.83,.00013,-.007)
        # Three nonzero varying components and density perturbations exercise oblique and all wall links.
        f=w[:,None]*(1+rng.uniform(-.015,.015,(q,5*7*13)))
        a=f.copy();b=np.empty_like(a);cpu(7,d,l,a,b)
        aa=xp.asarray(f.copy());bb=xp.empty_like(aa);run(7,d,l,aa,bb)
        actual=bb if xp is np else xp.asnumpy(bb);err=np.max(abs(b-actual))
        assert err<2e-13 and abs(b.sum()-f.sum())<1e-9
        res[f'q{q}_population_error']=float(err)
    u,info=solve(27,8,3,4,engine,perturb=.015)
    g,cc=explicit(u,(12,8,4,.05),'gpu' if xp is not np else 'cpu',tend=2.)
    gref,_=explicit(u,(12,8,4,.05),'cpu',tend=2.)
    err=float(np.max(abs(g-gref)));assert err<2e-11
    weak,_=solve(27,8,3,.125,engine,perturb=.015)
    for centered in (False,True):
        both,_=explicit(weak,(12,8,4,.05),'gpu' if xp is not np else 'cpu',tend=.5,wall_mix=.35,centered=centered)
        reference,_=explicit(weak,(12,8,4,.05),'cpu',tend=.5,wall_mix=.35,centered=centered)
        discrepancy=float(np.max(abs(both-reference)))
        assert discrepancy<2e-11
        res['two_wall_'+('centered' if centered else 'upwind')+'_cpu_gpu_error']=discrepancy
    # Compare independent time integration, at the same sample times.
    ref,_,ck=response(u,12,8,4,.0025,10.)
    err2=float(max(abs(g-ref[:801:20]))/np.max(ref))
    assert err2<.008 and info['axial_variation']<2e-6
    return {**res,'explicit_cpu_gpu_abs_error':err,'explicit_vs_implicit_rel_error':err2,'smoke_density_error':info['mass_error']}
if __name__=='__main__':print(parity(cpu_engine()))
