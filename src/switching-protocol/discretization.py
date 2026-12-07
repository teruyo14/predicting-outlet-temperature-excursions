"""Face-wise balances, basis changes, heater normalization and causal pulse windows."""
from pathlib import Path
import sys,json
import numpy as np
from scipy import sparse
from scipy.linalg import expm
from scipy.sparse.linalg import spsolve
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'inputs'))
import parity_basis, pulse
def sectional(path):
    field=np.load(path);u=field['u'][0];v=field['v'];w=field['w'];nz,h=u.shape
    grid=np.arange(u.size).reshape(u.shape)
    i=np.r_[grid[:,:-1].ravel(),grid[:-1].ravel()]
    j=np.r_[grid[:,1:].ravel(),grid[1:].ravel()]
    face=np.r_[v.ravel(),w.ravel()];fp=.3*h*h+25*h*face;fm=.3*h*h-25*h*face
    assert min(fp.min(),fm.min())>=0
    forward=sparse.coo_matrix((np.r_[fp,fm,-fp,-fm],(np.r_[j,i,i,j],np.r_[i,j,i,j])),shape=(u.size,)*2).tocsr()
    shell=u.ravel()<u.mean();back=forward.T.tocsr()
    tau=np.zeros(u.size);tau[shell]=spsolve(-back[shell][:,shell],np.ones(shell.sum()))
    # Evaluate the backward operator from local signed differences without transposition.
    direct=np.bincount(i,fp*(tau[j]-tau[i]),minlength=u.size)+np.bincount(j,fm*(tau[i]-tau[j]),minlength=u.size)
    residual=np.max(abs(direct[shell]+1))
    data=[]
    for parity in (0,1):
        sp,L,b,obs,K=parity_basis.basis(u,v,w,.6,20,.3,h,16,parity,50,.2)
        _,L0,*_=parity_basis.basis(u,0*v,0*w,.6,20,.3,h,16,parity,50,.2)
        C=L-L0
        # Same thermal experiment evolved in physical-area and cell coordinates, with axial terms active.
        n=8;m=len(sp);I=sparse.eye(n);A=sparse.diags([-.5*np.ones(n-2),np.r_[2.5,np.full(n-2,2.)],np.r_[-2.,np.full(n-1,-1.5)]],[-2,-1,0])*n
        D=sparse.diags([np.ones(n-1),np.r_[-1.,np.full(n-2,-2.),-1.],np.ones(n-1)],[-1,0,1])*n*n
        op=(sparse.kron(I,L)+sparse.kron(A,sparse.diags(sp))+sparse.kron(D,K)).toarray()
        a=np.random.default_rng(69).normal(size=(n,m))
        adv=np.vstack([np.zeros(m),2*a[0],1.5*a[1:]-.5*a[:-1]])*sp
        grad=np.vstack([np.zeros(m),n*np.diff(a,axis=0),np.zeros(m)])@K
        expected=a@L.T+n*np.diff(grad-adv,axis=0)
        err=np.max(abs(op@a.ravel()-expected.ravel()))
        source=np.outer(np.linspace(-1,1,n),b).ravel();dz=1/h
        left=np.eye(n*m)-.0005*op
        cell=np.linalg.solve(left,.001*source)
        physical=np.linalg.solve(left,.001*np.sqrt(dz)*source)
        get=lambda s:1.5*s.reshape(n,m)[-1]-.5*s.reshape(n,m)[-2]
        transfer=abs(obs@get(cell)-(obs/np.sqrt(dz))@get(physical))
        data.append(dict(parity=parity,skew=np.max(abs(C+C.T)),edge_error=err,transfer_error=transfer))
    return dict(field=path.name,adjoint_residual=residual,forward_mass_error=float(np.max(abs(forward.sum(0)))),projections=data)
def profile_test():
    rows=[]
    for n in [64,128,192]:
        x=(np.arange(n)+.5)/n
        for f in [.25,.375,.5,.625,.75]:
            q=np.where(x<f,np.sqrt(3/(2*f))*(2*x/f-1),-np.sqrt(3/(2*(1-f)))*(2*(x-f)/(1-f)-1))
            for ix,frac in [(x<f,f),(x>=f,1-f)]:
                m=int(n*frac);direct=q[ix]/np.sqrt(2*q[ix]@q[ix]/n)
                corrected=q[ix]/np.sqrt(1-m**-2)
                assert max(abs(direct-corrected))<2e-14
                q[ix]=direct
            g=np.r_[0,np.cumsum(q[::-1])/n]
            sep=abs(np.argmax(g)-np.argmin(g))/n
            rows.append([n,f,abs(q.mean()),abs(q@q/n-1),sep]);assert sep==.5
    return rows
def pulse_test():
    records=[]
    for path in sorted((ROOT/'inputs').glob('ports*')):
        z=np.load(path);g=z['g'];n=len(g);maxerr=0.
        for lag in pulse.GAPS:
            for p in [0,1]:
                width=64
                B,H,pre=pulse.response(g,lag,width,p)
                idx=np.arange(lag+n+width)
                def at(table,shift):
                    return np.interp(idx-shift,np.arange(n),table,left=0.,right=0.)
                G=(g[:,0]-g[:,1])/np.sqrt(2)
                Bdirect=pulse.D*(at(G,0)-at(G,lag));Hdirect=at(g[:,p],lag)-at(g[:,p],lag+width)
                maxerr=max(maxerr,max(abs(Bdirect[lag:]-B)),max(abs(Hdirect[lag:]-H)),abs(max(abs(Bdirect[:lag+1]))-pre))
        records.append(dict(file=path.name,tests=2*len(pulse.GAPS),end=(n-1)*float(z['clock']),err=maxerr))
    return records
def main():
    results=dict(sections=[sectional(p) for p in sorted((ROOT/'inputs').glob('A*_h32.npz'))],profiles=profile_test(),pulse=pulse_test())
    assert len(results['sections'])==6 and max(r['adjoint_residual'] for r in results['sections'])<1e-10
    checks=[x for r in results['sections'] for x in r['projections']]
    assert max(x['skew'] for x in checks)<1e-8 and max(x['edge_error'] for x in checks)<1e-9 and max(x['transfer_error'] for x in checks)<1e-14
    assert max(x['err'] for x in results['pulse'])<1e-13
    (ROOT/'results/discretization.json').write_text(json.dumps(results,indent=2))
    print('max skew, edge, transfer, adjoint',*[max(x[k] for x in checks) for k in ['skew','edge_error','transfer_error']],max(r['adjoint_residual'] for r in results['sections']));print(results['pulse'])
if __name__=='__main__':main()

