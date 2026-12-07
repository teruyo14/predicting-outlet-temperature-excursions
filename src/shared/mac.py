"""Steady incompressible MAC discretization for fully developed flow in a rotating duct.

Cell-centered axial velocity and pressure, face-normal cross-stream velocities.
Dimensions and signs match y in [0,1], z in [0,aspect], forces (G+R*v, -R*u, 0).
Dirichlet normal velocities are eliminated; tangential no-slip uses odd ghost cells.
The pressure gauge removes one redundant continuity equation, verified afterwards.
"""
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu

def line(n, half):
    one = np.ones(n-1)
    lap = sp.diags([ -one, 2*np.ones(n), -one], [-1,0,1], format='lil')
    derivative = sp.diags([-one, one], [-1,1], shape=(n,n), format='lil')/2
    if half:
        lap[0,0] += 1; lap[-1,-1] += 1
        derivative[0,0] += .5; derivative[-1,-1] -= .5
    return lap.tocsc(), derivative.tocsc()

def matrices(nz,ny,wall_z,wall_y,h):
    lz,dz = line(nz,wall_z); ly,dy = line(ny,wall_y)
    iz,iy = sp.eye(nz),sp.eye(ny)
    return ((sp.kron(lz,iy)+sp.kron(iz,ly)).tocsc()*h*h,
            sp.kron(iz,dy,format='csr')*h, sp.kron(dz,iy,format='csr')*h)

def face(n,op):
    vals = np.ones(n-1)
    diagonals = (-vals,vals) if op=='div' else (.5*vals,.5*vals)
    return sp.diags(diagonals,[-1,0],shape=(n,n-1),format='csr')

def conductance(aspect):
    odd=np.arange(1,240,2)
    return (1-192/(aspect*np.pi**5)*np.sum(np.tanh(0.5*aspect*np.pi*odd)/odd**5))/12

def solve(h, rotation, aspect, re=8., tol=2.e-11):
    ny,nz=h,round(aspect*h)
    assert abs(nz/h-aspect)<1e-12
    lu,uy,uz=matrices(nz,ny,True,True,h)
    lv,vy,vz=matrices(nz,ny-1,True,False,h)
    lw,wy,wz=matrices(nz-1,ny,False,True,h)
    V=sp.kron(sp.eye(nz),face(ny,'avg'),format='csr')
    W=sp.kron(face(nz,'avg'),sp.eye(ny),format='csr')
    Dy=sp.kron(sp.eye(nz),face(ny,'div'),format='csr')*h
    Dz=sp.kron(face(nz,'div'),sp.eye(ny),format='csr')*h
    dy,dz=Dy[1:],Dz[1:]
    K=sp.bmat([[lu/re,-rotation*V,None,None],
               [rotation*V.T,lv/re,None,-dy.T],
               [None,None,lw/re,-dz.T],
               [None,dy,dz,None]],format='csc')
    solver=splu(K)
    n,nv,nw=lu.shape[0],lv.shape[0],lw.shape[0]
    rhs=np.zeros(K.shape[0]); rhs[:n]=1/(re*conductance(aspect))
    def convection(state):
        u,v,w,p=np.split(state,[n,n+nv,n+nv+nw])
        vc,wc=V@v,W@w
        return np.r_[vc*(uy@u)+wc*(uz@u),v*(vy@v)+(V.T@wc)*(vz@v),
                     (W.T@vc)*(wy@w)+w*(wz@w),np.zeros_like(p)]
    x=solver.solve(rhs)
    for k in range(100):
        update=solver.solve(rhs-convection(x))
        change=np.max(np.abs(update-x));x=update
        if change<tol: break
    else: raise ArithmeticError('Momentum iteration did not converge')
    u,v,w,p=np.split(x,[n,n+nv,n+nv+nw])
    residual=np.max(abs(K@x+convection(x)-rhs))
    div=np.max(abs(Dy@v+Dz@w))
    if residual>2e-8 or div>2e-9:raise ArithmeticError((residual,div))
    cells=np.stack([u,V@v,W@w]).reshape(3,nz,ny)
    return cells,v.reshape(nz,ny-1),w.reshape(nz-1,ny),dict(iterations=k+1,residual=float(residual),div=float(div),update=float(change))
