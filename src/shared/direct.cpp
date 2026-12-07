// Full finite-volume conjugate heat transport on a periodic velocity orbit.
// Transverse face velocities and the instantaneous observation use distinct time levels.
#include <algorithm>
#include <vector>
extern "C" void trace(int nx,int nz,int ny,int ns,int blocks,int sub,int stride,
 int phase0,int nrecord,int stop,double dt,double wall,const double* coeff,
 const double* xinv,const double* xfac,const double* source,double* out) {
 const int cells=nz*ny,n=cells*nx; const double s=dt/2;
 std::vector<double> T(n,0),D(n);
 for(int b=0;b<nrecord*stride;b++){
  const double* g=coeff+((phase0+b)%blocks)*10LL*cells;
  const double *ly=g,*uy=g+cells,*lz=g+2*cells,*uz=g+3*cells,*speed=g+4*cells,*iy=g+5*cells,*fy=g+6*cells,*iz=g+7*cells,*fz=g+8*cells,*weight=g+9*cells;
  for(int k=0;k<sub;k++){
   const double command=b<stop?1.:0.;
   for(int c=0;c<cells;c++){
    int y=c%ny,z=c/ny,off=c*nx,l=(y?c-1:c)*nx,r=(y+1<ny?c+1:c)*nx,back=(z?c-ny:c)*nx,front=(z+1<nz?c+ny:c)*nx;
    for(int x=0;x<nx;x++){
     int i=off+x;double a=T[i],prev=x?T[i-1]:0.;
     double adv=x==0?-2*a:(x==1?2.5*prev-1.5*a:2*prev-.5*T[i-2]-1.5*a);
     double axial=speed[c]*adv+(y<ns?wall*((x?prev-a:0)+(x+1<nx?T[i+1]-a:0)):0);
     D[i]=dt*(axial+ly[c]*(T[l+x]-a)+uy[c]*(T[r+x]-a)+lz[c]*(T[back+x]-a)+uz[c]*(T[front+x]-a)+(y==0?command*source[x]:0));
    }
   }
   for(int c=0;c<cells;c++){
    int off=c*nx,prev=(c%ny?c-1:c)*nx;
    for(int x=0;x<nx;x++)D[off+x]=(D[off+x]+s*ly[c]*D[prev+x])*iy[c];
   }
   for(int c=cells-1;c>=0;c--)if(c%ny+1<ny)
    for(int x=0;x<nx;x++)D[c*nx+x]+=fy[c]*D[(c+1)*nx+x];
   for(int c=0;c<cells;c++){
    int off=c*nx,prev=(c>=ny?c-ny:c)*nx;
    for(int x=0;x<nx;x++)D[off+x]=(D[off+x]+s*lz[c]*D[prev+x])*iz[c];
   }
   for(int c=cells-ny-1;c>=0;c--)
    for(int x=0;x<nx;x++)D[c*nx+x]+=fz[c]*D[(c+ny)*nx+x];
   for(int c=0;c<cells;c++){
    int off=c*nx;
    if(c%ny>=ns){
     double left=s*speed[c],prev2=0,prev=D[off]/(1+2*left);T[off]+=prev;
     for(int x=1;x<nx;x++){
      double lower=x==1?2.5*prev:2*prev-.5*prev2,inc=(D[off+x]+left*lower)/(1+1.5*left);
      T[off+x]+=inc;prev2=prev;prev=inc;
     }
    }else{
     D[off]*=xinv[0];for(int x=1;x<nx;x++)D[off+x]=(D[off+x]+s*wall*D[off+x-1])*xinv[x];
     T[off+nx-1]+=D[off+nx-1];for(int x=nx-2;x>=0;x--){D[off+x]+=xfac[x]*D[off+x+1];T[off+x]+=D[off+x];}
    }
   }
  }
  if((b+1)%stride==0){
   double sum=0;for(int c=0;c<cells;c++)sum+=weight[c]*(1.5*T[(c+1)*nx-1]-.5*T[(c+1)*nx-2]);out[(b+1)/stride]=sum;
  }
 }
}
