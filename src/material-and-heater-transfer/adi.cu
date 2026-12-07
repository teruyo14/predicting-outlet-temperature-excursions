// Equation and factorizations match thermal.cpp. Each line solve has one owner.
extern "C" __global__ void rhs(int nx,int nz,int ny,double dt,double cmd,
 const double *t,const double *ly,const double *uy,const double *lz,const double *uz,
 const double *speed,const double *wall,const double *src,double *v) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=nx*ny*nz)return;
 int c=i/nx,x=i%nx,y=c%ny,z=c/ny;
 double a=t[i],prev=x?t[i-1]:0.,next=x+1<nx?t[i+1]:a;
 double adv=x==0?-2*a:(x==1?2.5*prev-1.5*a:2*prev-.5*t[i-2]-1.5*a);
 double ar=speed[c]*adv+wall[c]*((x?prev-a:0.)+next-a);
 double dy=ly[c]*((y?t[i-nx]:a)-a)+uy[c]*((y+1<ny?t[i+nx]:a)-a);
 double dz=lz[c]*((z?t[i-ny*nx]:a)-a)+uz[c]*((z+1<nz?t[i+ny*nx]:a)-a);
 v[i]=dt*(ar+dy+dz+src[i]*cmd);
}
extern "C" __global__ void line(int nx,int outer,int len,int cstride,int dir,
 double half,const double *lower,const double *inv,const double *fac,double *v) {
 int j=blockIdx.x*blockDim.x+threadIdx.x;
 if(j>=nx*outer)return;
 int x=j%nx,h=j/nx,c=(dir==1?h*len:h);
 int stride=nx*cstride;
 int i=c*nx+x;
 double last=v[i]*inv[c]; v[i]=last;
 for(int k=1;k<len;k++){
    c+=cstride;i+=stride;last=(v[i]+half*lower[c]*last)*inv[c];v[i]=last;
 }
 for(int k=len-1;k>0;k--){c-=cstride;i-=stride;last=v[i]+fac[c]*last;v[i]=last;}
}
extern "C" __global__ void stream(int nx,int cells,double half,const double *speed,const double *wall,
 const double *inv,const double *fac,double *v,double *t) {
 int c=blockIdx.x*blockDim.x+threadIdx.x;
 if(c>=cells)return;
 int i=c*nx;double s=half*speed[c];
 if(wall[c]==0.){
    double prev2=0.,prev=v[i]/(1+2*s);t[i]+=prev;
    for(int x=1;x<nx;x++){double lower=x==1?2.5*prev:2*prev-.5*prev2;
        double inc=(v[i+x]+s*lower)/(1+1.5*s);t[i+x]+=inc;prev2=prev;prev=inc;}
 }else{
    double last=v[i]*inv[i];v[i]=last;
    for(int x=1;x<nx;x++){last=(v[i+x]+half*wall[c]*last)*inv[i+x];v[i+x]=last;}
    t[i+nx-1]+=last;
    for(int x=nx-2;x>=0;x--){last=v[i+x]+fac[i+x]*last;t[i+x]+=last;}
 }
}
