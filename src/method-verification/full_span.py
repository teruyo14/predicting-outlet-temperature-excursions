"""Full-width sparse finite-volume check of the half-width compiled thermal march."""
from pathlib import Path
import csv,ctypes,sys,subprocess,tempfile
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsmr,splu

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'material-transfer'))
from coefficients import coefficients

NX,NZ,NY,NS=24,16,8,4
K,C=20.,.3
NK=NS+NY
def averaging(n,m):
    # Exact overlap of two cell partitions of the unit interval.
    a=np.arange(n)/n;b=np.arange(m)/m
    return n*np.maximum(0,np.minimum(a[:,None]+1/n,b+1/m)-np.maximum(a[:,None],b))

def operators(u,order):
    v=np.array([averaging(NZ,q.shape[0])@q@averaging(NY,q.shape[1]).T for q in u])
    dy=1/NY;dz=3/NZ
    cell=np.arange(NZ*NY).reshape(NZ,NY)
    left=np.r_[cell[:,:-1].ravel(),cell[:-1].ravel()]
    right=np.r_[cell[:,1:].ravel(),cell[1:].ravel()]
    size=len(left)
    step=np.r_[np.full(NZ*(NY-1),dy),np.full((NZ-1)*NY,dz)]
    vface=np.r_[.5*(v[1,:,:-1]+v[1,:,1:]).ravel(),.5*(v[2,:-1]+v[2,1:]).ravel()]
    ix=np.arange(size)
    D=sparse.coo_matrix((np.r_[1/step,-1/step],(np.r_[left,right],np.r_[ix,ix])),shape=(cell.size,size)).tocsr()
    phi=lsmr(D.T,vface,atol=2e-15,btol=2e-15,maxiter=1200)[0]
    physical=vface-D.T@phi
    div=max(abs(D@physical))
    flux=physical/step
    hz=np.full(NZ,dz);hy=np.r_[np.full(NS,.2/NS),np.full(NY,dy)]
    cond=np.r_[np.full(NS,K),np.ones(NY)]
    capacity=np.r_[np.full(NS,C),np.ones(NY)]
    ix=np.arange(NZ*NK).reshape(NZ,NK)
    yr=[];zr=[]
    def face_entries(store,i,j,ip,jp,a=0.):
        # Each tuple contributes to a cell's rate of temperature change.
        left_adv=a/2 if order==2 else max(a,0.)
        right_adv=a/2 if order==2 else min(a,0.)
        store.extend([(i,i,-ip-left_adv),(i,j,ip-right_adv),(j,i,jp+left_adv),(j,j,-jp+right_adv)])
    for z in range(NZ):
        for y in range(NK-1):
            coupling=.3/(hy[y]/(2*cond[y])+hy[y+1]/(2*cond[y+1]))
            a=50*flux[z*(NY-1)+y-NS] if y>=NS else 0.
            face_entries(yr,ix[z,y],ix[z,y+1],coupling/(hy[y]*capacity[y]),coupling/(hy[y+1]*capacity[y+1]),a)
    for z in range(NZ-1):
        for y in range(NK):
            rate=.3*cond[y]/(capacity[y]*dz**2)
            a=50*flux[NZ*(NY-1)+z*NY+y-NS] if y>=NS else 0.
            face_entries(zr,ix[z,y],ix[z+1,y],rate,rate,a)
    def matrix(rows):
        row,col,val=zip(*rows)
        conservative=sparse.coo_matrix((val,(row,col)),shape=(NZ*NK,)*2).tocsc()
        # The archived factors use neighbor differences in each direction.
        # Opposite diagonal corrections cancel in the combined generator by continuity.
        return conservative-sparse.diags(np.asarray(conservative.sum(axis=1)).ravel())
    gy,gz=(sparse.kron(matrix(rows),sparse.eye(NX),format='csc') for rows in (yr,zr))
    # Reconstruct the face value, then difference outgoing minus incoming flux.
    face=sparse.eye(NX,format='lil')
    if order==2:
        face.setdiag(np.r_[2.,np.full(NX-1,1.5)])
        face.setdiag(-.5*np.ones(NX-1),k=-1)
    diff=sparse.eye(NX)-sparse.diags(np.ones(NX-1),-1)
    lap=-diff.T@diff
    lap=lap.tolil();lap[0,0]+=1
    speed=np.pad(v[0],((0,0),(NS,0)))
    solid=np.tile(np.r_[np.full(NS,.3*K/C*(NX/50)**2),np.zeros(NY)],NZ)
    gx=(sparse.kron(sparse.diags(speed.ravel()*NX),-diff@face)+sparse.kron(sparse.diags(solid),lap)).tocsc()
    x=2*(np.arange(NX)+.5)/NX-1
    source=np.zeros((NZ,NK,NX));source[:,0,:]=x/(np.sqrt(np.mean(x*x))*hy[0]*C)
    return (gy,gz,gx),source.ravel(),speed/speed.sum(),div

def reference(matrices,src,weight,order,dt):
    identity=sparse.eye(len(src),format='csc')
    solves=[splu(identity-dt/2*m).solve for m in matrices]
    total=sum(matrices)
    state=np.zeros_like(src);output=[0.]
    for k in range(round(.8/dt)):
        inc=dt*(total@state+src)
        for solve in solves:inc=solve(inc)
        state+=inc
        field=state.reshape(NZ,NK,NX)
        face=field[:,:,-1] if order==1 else 1.5*field[:,:,-1]-.5*field[:,:,-2]
        output.append(np.sum(weight*face))
    return np.array(output),field

def main():
    array=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    records=[]
    with tempfile.TemporaryDirectory() as dest:
        lib=Path(dest)/'thermal.so'
        subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DCAPTURE','-shared','-fPIC',str(ROOT/'material-transfer/thermal.cpp'),'-o',str(lib)],check=True)
        fn=ctypes.CDLL(str(lib)).response
        fn.argtypes=[ctypes.c_int]*6+[ctypes.c_double]+[array]*11;fn.restype=None
        for R in (-4,4):
            with np.load(ROOT/f'material-transfer/q27_h64_x33_r{R}.npz') as z:u=z['u']
            for order in (1,2):
                matrices,source,w,div=operators(u,order)
                args=coefficients((NX,NZ,NY),NS,C,order==2,supplied=u,conductivity=K)
                traces=[];subrows=[]
                for dt in (.0125,.00625,.003125,.0015625):
                    full,field=reference(matrices,source,w,order,dt)
                    n=round(.8/dt);half=np.empty((NZ//2,NK,NX));trace=np.zeros(n+1)
                    fn(NX,NZ//2,NK,n,1,order,dt,*args,np.ones(n),trace,half)
                    reflected=np.concatenate((half,half[::-1]))
                    row=dict(R=R,order=order,dt=dt,divergence=div,outlet_error=np.max(abs(trace-full)),
                             field_error=np.max(abs(reflected-field)),relative_field_error=np.linalg.norm(reflected-field)/np.linalg.norm(field))
                    assert div<1e-10 and row['field_error']<1e-9 and row['outlet_error']<1e-10,row
                    traces.append(full[::round(.0125/dt)])
                    subrows.append(row)
                gaps=[max(abs(b-a)) for a,b in zip(traces,traces[1:])]
                for k,row in enumerate(subrows):
                    row['change_to_next']=gaps[k] if k<3 else ''
                    row['observed_order']=np.log2(gaps[k]/gaps[k+1]) if k<2 else ''
                    records.append(row)
    with (HERE/'full_span.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0]);writer.writeheader();writer.writerows(records)
    print('max outlet/field difference',max(row['outlet_error'] for row in records),max(row['field_error'] for row in records))
    print('refinement orders',[(r['R'],r['order'],r['observed_order']) for r in records if r['dt']==.00625])
if __name__=='__main__':main()
