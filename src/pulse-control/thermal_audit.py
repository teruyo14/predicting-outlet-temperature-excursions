from pathlib import Path
import ctypes as ct,csv,json,os,subprocess,sys,hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
ROOT=Path(__file__).resolve().parents[1];inputs=ROOT/'inputs';out=ROOT/'results'
sys.path.insert(0,str(inputs))
import thermal
def save(name,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def time_steps():
    rows=[]
    with np.load(inputs/'q27_h64_x33_r-4.npz') as f:vel=f['u']
    for nx,nz,ny in [(144,96,48),(160,112,56),(176,128,64),(192,144,72)]:
        # Three axial slices contain every distinct boundary/interior diagonal. Rescale axial terms to production Nx.
        A,m,_,u,_=thermal.assemble(vel,3,nz,ny,wall_capacity=.3)
        rate=(A.diagonal()/m).reshape(3,nz,ny+2)
        rate[:,:,2:] += (nx-3)*u
        rate[:,:,:2] += np.array([1,2,1])[:,None,None]*20*(nx*nx-9)/50**2
        rmax=rate.max(); delta=1/ny
        pieces=[20/.1**2,.3/(.1*.3*(.1/40+delta/2)),2*20*(nz/3)**2,2*20*(nx/50)**2]
        assert abs(rmax-sum(pieces))<1e-9
        sub=2*int(np.ceil(.00625*rmax/(2*.82)));dt=.00625/sub
        with np.load(inputs/f'{nx}x{nz}x{ny}_R-4_C0.3_tilt_-1.npz') as ref:
            assert int(ref['sub'])==sub and float(ref['dt'])==dt
        rows.append(dict(nx=nx,nz=nz,ny=ny,wall_normal=pieces[0],interface=pieces[1],spanwise=pieces[2],axial=pieces[3],max_wall=rmax,max_fluid=rate[:,:,2:].max(),sub=sub,dt=dt,dt_rate=dt*rmax))
    save('explicit_steps',rows);return rows
def solver():
    src=ROOT/'code/thermal.cpp';lib=out/('thermal-'+hashlib.sha256(src.read_bytes()).hexdigest()[:12]+'.so')
    if not lib.exists():
        tmp=lib.with_suffix(f'.{os.getpid()}.so');subprocess.run(['c++','-O3','-std=c++17','-shared','-fPIC',str(src),'-o',str(tmp)],check=True);tmp.replace(lib)
    ptr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');fn=ct.CDLL(str(lib)).response
    fn.argtypes=[ct.c_int]*6+[ct.c_double]+[ptr]*10;fn.restype=None
    return fn
def plug():
    fn=solver(); report=[]
    for n in (16,32,64,128,256,512):
        x=np.arange(n+1)/n
        for power in (1,2):
            strength=np.diff(x**(power+1))*n/(power+1);zero=np.zeros(1)
            sample=1/640;sub=2;count=960;t=np.arange(count+1)*sample
            truth=(1-np.maximum(1-t,0)**(power+1))/(power+1)
            y=np.zeros(len(t));fn(n,1,1,count,sub,2,sample/sub,zero,zero,zero,zero,np.array([float(n)]),zero,strength,np.ones(1),np.ones(count*sub),y)
            err=abs(y-truth)
            report.append(dict(nx=n,power=power,early=err[(t>=.25)&(t<=.75)].max(),front=err[(t>=.90)&(t<=1.1)].max(),late=err[t>=1.25].max(),fixed_075=err[480]))
    save('plug_windows',report);return report
def project(v,nz,ny,area):
    dz,dy=3/nz,1/ny;ov=thermal.overlap
    c=np.array([ov(nz,v.shape[1])@a@ov(ny,v.shape[2]).T for a in v])
    cells=np.arange(nz*ny).reshape(nz,ny);i=np.r_[cells[:,:-1].ravel(),cells[:-1].ravel()];j=np.r_[cells[:,1:].ravel(),cells[1:].ravel()]
    nf=len(i);n_y=nz*(ny-1);h=np.r_[np.full(n_y,dy),np.full(nf-n_y,dz)];face=(dy*dz)/h
    f=np.r_[.5*(c[1,:,1:]+c[1,:,:-1]).ravel(),.5*(c[2,1:]+c[2,:-1]).ravel()]/h
    b=sparse.coo_matrix((np.r_[np.ones(nf),-np.ones(nf)],(np.r_[i,j],np.tile(np.arange(nf),2))),shape=(nz*ny,nf)).tocsc()
    w=h**-2/(face if area else 1.);op=(b@sparse.diags(w)@b.T).tocsc()
    psi=np.r_[0.,spsolve(op[1:,1:],(b@f)[1:])];fp=f-w*(b.T@psi)
    fy=np.pad(fp[:n_y].reshape(nz,ny-1),((0,0),(1,1)));fz=np.pad(fp[n_y:].reshape(nz-1,ny),((1,1),(0,0)))
    return c[0],fy,fz,max(abs(b@fp)),max(abs((fp-f)*h))
def simulate(job):
    r,nx,nz,ny,scheme=job;fn=solver();save_wave={};audit=[]
    with np.load(inputs/f'q27_h64_x33_r{r:g}.npz') as z:v=z['u']
    c=.3;dy=1/ny;dz=3/nz
    t=np.arange(3*160+1)/160
    for weighted in (False,True):
        u,fy,fz,div,cor=project(v,nz,ny,weighted)
        thick=np.r_[.1,.1,np.full(ny,dy)];cap=np.r_[c,c,np.ones(ny)];vol=thick*cap;k=np.r_[20,20,np.ones(ny)]
        f=.3/(thick[:-1]/(2*k[:-1])+thick[1:]/(2*k[1:]))
        lo=np.tile(np.r_[0,f]/vol,(nz,1));hi=np.tile(np.r_[f,0]/vol,(nz,1))
        back=np.tile(.3*k/cap/dz**2,(nz,1));front=back.copy();back[0]=0;front[-1]=0
        donor=(scheme==1)
        lo[:,2:]+=50*(np.maximum(fy[:,:-1],0) if donor else .5*fy[:,:-1])
        hi[:,2:]+=50*(np.maximum(-fy[:,1:],0) if donor else -.5*fy[:,1:])
        back[:,2:]+=50*(np.maximum(fz[:-1],0) if donor else .5*fz[:-1])
        front[:,2:]+=50*(np.maximum(-fz[1:],0) if donor else -.5*fz[1:])
        speed=np.pad(u,((0,0),(2,0)));wall=np.tile(np.r_[np.full(2,20*(nx/50)**2),np.zeros(ny)],(nz,1))
        x=2*(np.arange(nx)+.5)/nx-1;x/=np.sqrt(np.mean(x*x));source=np.zeros((nz,ny+2,nx));source[:,0]=x/vol[0]
        outputs=np.zeros(len(t));vec=[lo,hi,back,front,nx*speed,wall,source,speed/speed.sum()]
        fn(nx,nz,ny+2,len(t)-1,2,scheme,1/320,*[np.ascontiguousarray(z.ravel()) for z in vec],np.ones((len(t)-1)*2),outputs)
        save_wave['area' if weighted else 'velocity']=outputs;audit.append((div,cor))
    np.savez_compressed(out/f'projection_R{r}_n{nx}_scheme{scheme}.npz',t=t,**save_wave)
    x,y=save_wave.values()
    return dict(R=r,nx=nx,nz=nz,ny=ny,scheme=scheme,peak=x.max(),peak_area=y.max(),max_wave_diff=max(abs(x-y)),max_diff_over_peak=max(abs(x-y))/x.max(),div=max(a[0] for a in audit),cor_velocity=audit[0][1],cor_area=audit[1][1])
def main():
    out.mkdir(exist_ok=True);steps=time_steps();p=plug()
    todo=[(r,*grid,s) for r in (-4,4) for grid in [(80,56,28),(160,112,56)] for s in (1,2)]
    with ProcessPoolExecutor(4) as pool:rs=list(pool.map(simulate,todo))
    save('projection',rs);print(steps);print('maximum relative trace difference',max(v['max_diff_over_peak'] for v in rs))
if __name__=='__main__':main()
