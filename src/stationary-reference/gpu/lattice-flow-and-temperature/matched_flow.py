from flow import *
def matched(out,q,h,x,r,engine,reference,first,perturb=0):
    """Adjust the pressure force while leaving the rotation, viscosity and heat model fixed."""
    target=reference['bulk'];p0=1.;f0=first['bulk']-target;p1=target/first['bulk']
    for iteration in range(1,7):
        path=out/f'equal_q{q}_h{h}_x{x}_r{r:g}_i{iteration}.npz';check=path.with_suffix('.checkpoint.npz')
        if path.exists():
            with np.load(path) as a:u=a['u'];m=json.loads(str(a['meta']))
            assert abs(m['pump_scale']-p1)<1e-11
        else:
            u,m=solve(q,h,x,r,engine,pump_scale=p1,perturb=perturb,checkpoint=check if engine[0] is not np else None)
            tmp=path.with_suffix('.pending.npz');np.savez_compressed(tmp,u=u,meta=json.dumps(m));tmp.replace(path)
        check.unlink(missing_ok=True)
        f1=m['bulk']-target
        if abs(f1)<1e-6:return u,m
        p0,p1,f0=p1,p1-f1*(p1-p0)/(f1-f0),f1
    raise RuntimeError('Matched flow did not converge')
if __name__=='__main__':
    import sys
    from thermal import runfile
    out=Path(sys.argv[1]);eng=cpu_engine()
    for h,label,grid in [(32,'fine',(64,32,16,.0125)),(48,'ultra',(80,36,20,.01))]:
        def meta(r):return json.loads(str(np.load(out/f'q27_h{h}_x1_r{r}.npz')['meta']))
        for r in (4,-4):
            u,m=matched(out,27,h,1,r,eng,meta(0),meta(r));p=out/f'constantflow_q27_h{h}_x1_r{r}.npz'
            np.savez_compressed(p,u=u,meta=json.dumps(m))
            runfile(p,out,grid,label)
