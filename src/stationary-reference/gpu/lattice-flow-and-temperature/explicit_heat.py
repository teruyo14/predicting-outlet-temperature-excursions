from thermal import *
def explicit(u,grid,engine='gpu',checkpoint=None,tend=10.,wall_mix=None,centered=False):
    nx,nz,ny,sample=grid
    if wall_mix is None:
        A,mass,src,ux,ck=assemble(u,nx,nz,ny,centered=centered);nk=ny+2
    else:
        from reflection import twin_operator
        if not -1<=wall_mix<=1:raise ValueError('Wall imbalance must lie in [-1,1]')
        A,mass,columns,ux,ck=twin_operator(u,nx,nz,ny,centered=centered)
        src=columns@np.array([(1+wall_mix)/2,(1-wall_mix)/2]);nk=ny+4
    n=len(mass)
    rate=sparse.diags(1/mass)@A;sub=int(np.ceil(sample*rate.diagonal().max()/.90))
    dt=sample/sub;P=(sparse.eye(n,format='csr')-dt*rate).tocsr();P.eliminate_zeros();P.sort_indices()
    assert P.data.min()>=-1e-12
    if engine=='gpu':
        import cupy as xp
        raw=xp.RawKernel((Path(__file__).parent/'heat_kernel.cu').read_text(),'heat_step')
        args=(np.int32(n),xp.asarray(P.indptr,dtype='i'),xp.asarray(P.indices,dtype='i'),xp.asarray(P.data),xp.asarray(dt*src/mass))
        def step(x,b):
            raw(((n+127)//128,),(128,),(*args,x,b))
        host=xp.asnumpy
    else:
        xp=np;source=dt*src/mass
        def step(x,b):b[:]=P@x+source
        host=np.asarray
    x=xp.zeros(n);b=xp.empty_like(x);g=[0.];bal=[0.];integ=0.;start=0
    if checkpoint and checkpoint.exists():
        with np.load(checkpoint) as ckpt:
            x=xp.asarray(ckpt['x']);g=ckpt['g'].tolist();bal=ckpt['bal'].tolist();integ=float(ckpt['integral']);start=len(g)-1
    mean=ux.mean();out_weight=xp.asarray((ux/(nz*ny*mean)).ravel());mdev=xp.asarray(mass/(nx*nz))
    for ix in range(start+1,round(tend/sample)+1):
        for _ in range(sub):step(x,b);x,b=b,x
        face=x[-nz*nk:].reshape(nz,nk)[:,2:2+ny].ravel()
        v=float(out_weight@face);integ+=sample*mean*(g[-1]+v)/2;g.append(v);bal.append(float(mdev@x)+integ)
        if checkpoint and ix%max(1,round(1/sample))==0:
            tmp=checkpoint.with_suffix('.pending.npz');np.savez(tmp,x=host(x),g=g,bal=bal,integral=integ);tmp.replace(checkpoint)
    g=np.asarray(g);ck.update(peak=g.max(),peak_time=sample*np.argmax(g),dt_explicit=dt,sample=sample,substeps=sub,bulk=mean,
                        energy_integral_trapezoid_error=max(abs(np.asarray(bal))),tail=abs(g[-1])/g.max(),updates=round(tend/sample)*sub*n)
    return g,ck
