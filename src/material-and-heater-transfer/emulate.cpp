// Run the exact CUDA thread bodies serially for testing on machines without a CUDA device.
#define __global__
struct Index{int x;};
static Index blockIdx{0},blockDim{1},threadIdx{0};
#include "adi.cu"
extern "C" void replay(int nx,int nz,int ny,int steps,int sub,double dt,
const double* ly,const double* uy,const double* lz,const double* uz,const double* speed,
const double* wall,const double* src,const double* w,const double* iy,const double* fy,
const double* iz,const double* fz,const double* ix,const double* fx,const double* cmd,
double* v,double* t,double* out){
 int cells=nz*ny,n=nx*cells;
 for(int k=0;k<steps;k++){
    for(threadIdx.x=0;threadIdx.x<n;threadIdx.x++)
      rhs(nx,nz,ny,dt,cmd[k],t,ly,uy,lz,uz,speed,wall,src,v);
    for(threadIdx.x=0;threadIdx.x<nx*nz;threadIdx.x++)
      line(nx,nz,ny,1,1,dt/2,ly,iy,fy,v);
    for(threadIdx.x=0;threadIdx.x<nx*ny;threadIdx.x++)
      line(nx,ny,nz,ny,0,dt/2,lz,iz,fz,v);
    for(threadIdx.x=0;threadIdx.x<cells;threadIdx.x++)
      stream(nx,cells,dt/2,speed,wall,ix,fx,v,t);
    if((k+1)%sub==0){
      double sum=0;
      for(int c=0;c<cells;c++)sum+=w[c]*(1.5*t[(c+1)*nx-1]-.5*t[(c+1)*nx-2]);
      out[(k+1)/sub]=sum;
    }
 }
}
