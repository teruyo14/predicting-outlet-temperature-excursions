"""Time-dependent conjugate heat transfer with arbitrary solid resolution."""
from pathlib import Path
from hashlib import sha256
import argparse
import ctypes as ct
import os
import tempfile
import subprocess
import time
import numpy as np
from baseline_fv import transfer

here=Path(__file__).resolve().parent
def coefficients(grid, ns, capacity, centered, axial_sign=-1, transverse_sign=-1, supplied=None, conductivity=20.):
    nx,nz,ny=grid
    def velocity(sign):
        filename='positive_velocity.npz' if sign>0 else 'velocity.npz'
        return np.load(here/filename)['u']
    if supplied is None:
        u=velocity(axial_sign)
        u[1:]=velocity(transverse_sign)[1:] if transverse_sign else 0.
    else:
        u=supplied
    axial,transverse,checks=transfer(u,nz,ny,centered=centered)
    assert checks['face_divergence'] < 1e-9
    # transfer() builds the transverse advection on fluid cells padded with the
    # two baseline solid layers. Extract fluid neighbours before repadding.
    iz,iy=np.indices((nz,ny))
    ids=(iz*(ny+2)+iy+2).ravel()
    transverse=transverse.tocsr()[ids][:,ids].tocsr()
    dz,dy=3/nz,1/ny
    thickness=np.r_[np.full(ns,.2/ns),np.full(ny,dy)]
    k=np.r_[np.full(ns,conductivity),np.ones(ny)]
    cap=np.r_[np.full(ns,capacity),np.ones(ny)]
    volume=thickness*cap
    face=.3/(thickness[:-1]/(2*k[:-1])+thickness[1:]/(2*k[1:]))
    lo=np.tile(np.r_[0,face]/volume,(nz,1))
    hi=np.tile(np.r_[face,0]/volume,(nz,1))
    back=np.tile(.3*k/cap/dz**2,(nz,1)); front=back.copy()
    back[0]=0; front[-1]=0
    def entry(stride):
        return -50*np.asarray(transverse.diagonal(stride))
    block=np.zeros((nz,ny));block.ravel()[1:]=entry(-1);lo[:,ns:]+=block
    block.fill(0); block.ravel()[:-1]=entry(1);hi[:,ns:]+=block
    back[1:,ns:]+=entry(-ny).reshape(nz-1,ny)
    front[:-1,ns:]+=entry(ny).reshape(nz-1,ny)
    speed=np.pad(axial,((0,0),(ns,0)))
    # At the spanwise reflecting midplane the outer neighbour is the cell
    # itself, so its flux vanishes in the half-width solve.
    front[nz//2-1]=0
    wall=np.tile(np.r_[np.full(ns,.3*conductivity/capacity*(nx/50)**2),np.zeros(ny)],(nz,1))
    x=2*(np.arange(nx)+.5)/nx-1; x/=np.sqrt(np.mean(x*x))
    source=np.zeros((nz//2,ns+ny,nx));source[:,0]=x/volume[0]
    arrays=[v[:nz//2] for v in (lo,hi,back,front,nx*speed,wall)]
    return [np.ascontiguousarray(a.ravel()) for a in arrays+[source,speed[:nz//2]/speed[:nz//2].sum()]]
def model():
    src=here/'thermal.cpp'
    lib=Path(tempfile.gettempdir())/('thermo56_'+sha256(src.read_bytes()).hexdigest()[:16]+'.so')
    if not lib.exists():
        tmp=lib.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(src),'-o',str(tmp)],check=True); tmp.replace(lib)
    fn=ct.CDLL(str(lib)).response
    array=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    fn.argtypes=[ct.c_int]*6+[ct.c_double]+[array]*10;fn.restype=None
    return fn
