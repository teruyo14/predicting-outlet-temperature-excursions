// Flat layout (history, span, wall-normal position, axial position).
// CPU_REPLAY uses the same kernel bodies to validate indexing and all five stages.
#ifdef CPU_REPLAY
#define FD extern "C"
#define EACH(i,n) for(int i=0;i<(n);++i)
#else
#define FD extern "C" __global__
#define EACH(i,n) for(int i=blockDim.x*blockIdx.x+threadIdx.x;i<(n);i+=blockDim.x*gridDim.x)
#endif
#define COMMON int B,int nx,int nz,int ny,int nb,int b,const int* phase,const double* coeff
#define FIELD(batch) (coeff+10LL*cs*((phase[batch]+b)%nb))
FD void rhs(COMMON,int ns,const int* stop,double dt,double wall,const double* q,const double* T,double* D){
 int cs=nz*ny;
 EACH(i,B*cs*nx){
  int x=i%nx,c=(i/nx)%cs,y=c%ny,z=c/ny,k=i/(nx*cs);const double* g=FIELD(k);
  double a=T[i],v=x?T[i-1]:0.,adv=x==0?-2*a:(x==1?2.5*v-1.5*a:2*v-.5*T[i-2]-1.5*a);
  double f=g[4*cs+c]*adv+(y<ns?wall*((x?v-a:0.)+(x+1<nx?T[i+1]-a:0.)):0.);
  D[i]=dt*(f+g[c]*(y?T[i-nx]-a:0.)+g[cs+c]*(y+1<ny?T[i+nx]-a:0.)+g[2*cs+c]*(z?T[i-ny*nx]-a:0.)+g[3*cs+c]*(z+1<nz?T[i+ny*nx]-a:0.)+(y==0&&b<stop[k]?q[x]:0.));
 }
}
FD void ysweep(COMMON,double s,double* D){
 int cs=nz*ny;
 EACH(line,B*nz*nx){
  int k=line/(nz*nx),z=(line/nx)%nz,x=line%nx,c=z*ny;
  const double* g=FIELD(k);double* ptr=D+(k*cs+c)*nx+x;
  double prev=0.;
  for(int y=0;y<ny;y++){prev=(ptr[y*nx]+s*g[c+y]*prev)*g[5*cs+c+y];ptr[y*nx]=prev;}
  for(int y=ny-2;y>=0;y--){prev=ptr[y*nx]+g[6*cs+c+y]*prev;ptr[y*nx]=prev;}
 }
}
FD void zsweep(COMMON,double s,double* D){
 int cs=nz*ny,step=nx*ny;
 EACH(line,B*ny*nx){
  int k=line/step,y=(line/nx)%ny,x=line%nx;
  const double* g=FIELD(k);double* ptr=D+k*cs*nx+y*nx+x;double prev=0.;
  for(int z=0;z<nz;z++){int c=z*ny+y;prev=(ptr[z*step]+s*g[2*cs+c]*prev)*g[7*cs+c];ptr[z*step]=prev;}
  for(int z=nz-2;z>=0;z--){prev=ptr[z*step]+g[8*cs+z*ny+y]*prev;ptr[z*step]=prev;}
 }
}
FD void xsweep(COMMON,int ns,double s,double wall,const double* inv,const double* fac,double* T,double* D){
 int cs=nz*ny;
 EACH(line,B*cs){
  int c=line%cs,k=line/cs;const double* g=FIELD(k);double* t=T+line*nx;double* d=D+line*nx;
  if(c%ny>=ns){
   double left=s*g[4*cs+c],prev2=0.,prev=d[0]/(1+2*left);t[0]+=prev;
   for(int x=1;x<nx;x++){double lower=x==1?2.5*prev:2*prev-.5*prev2,inc=(d[x]+left*lower)/(1+1.5*left);t[x]+=inc;prev2=prev;prev=inc;}
  }else{
   d[0]*=inv[0];for(int x=1;x<nx;x++)d[x]=(d[x]+s*wall*d[x-1])*inv[x];
   t[nx-1]+=d[nx-1];for(int x=nx-2;x>=0;x--){d[x]+=fac[x]*d[x+1];t[x]+=d[x];}
  }
 }
}
FD void readout(COMMON,const double* T,double* out){
 int cs=nz*ny;
 EACH(line,B*cs){
  const double* g=FIELD(line/cs);out[line]=g[9*cs+line%cs]*(1.5*T[(line+1)*nx-1]-.5*T[(line+1)*nx-2]);
 }
}
