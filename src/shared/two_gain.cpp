// Two signed transport forecasts. All public information arrives causally through the histories.
#include <algorithm>
#include <array>
#include <cmath>
constexpr int T=52,A=32,N=7;
double dot(const double*a,const double*b,int n){double z=0.;for(int j=0;j<n;++j)z+=a[j]*b[j];return z;}
extern "C" void sequential(int n,int mode,double risk,const int*id,const double*plant,const double*models,
 const double*q,const double*noise,const double*explore,const double*coef,double*out,double*ops,double*Y,double*loss){
 for(int i=0;i<n;++i){
  auto d=q+i*T;auto u=ops+i*A;auto y=Y+i*T;auto x=out+i*A*2;auto l=loss+i*T;
  auto kd=plant+id[i]*2*T;auto ku=kd+T;
  std::array<double,T> dr{},ur{};std::array<double,N> score{},err{};
  for(int t=0;t<T;++t){
   dr[T-1-t]=d[t];
   if(t<A){
    double zsum=0,xx=0,xu=0;
    for(int m=0;m<N;++m){
     auto v=models+m*(4*T+1);
     err[m]=(t?y[t-1]:0.)+noise[i*A+t]-dot(v,dr.data()+T-t,t)-dot(v+T,ur.data()+T-t,t);
     if(t)score[m]-=err[m]*err[m]/.02;
    }
    double mx=*std::max_element(score.begin(),score.end());
    for(int m=0;m<N;++m){
     auto v=models+m*(4*T+1);
     double z=mode==1?1.:(mode==2?(m==N-1?1.:0.):std::exp(score[m]-mx));
     zsum+=z;
     xx+=z*dot(v+2*T,dr.data()+T-1-t,t+1);
     xu+=z*(dot(v+3*T,ur.data()+T-t,t)+v[4*T]*err[m]);
    }
    x[2*t]=xx/zsum;x[2*t+1]=xu/zsum;
    u[t]=std::clamp(coef[2*i]*x[2*t]+coef[2*i+1]*x[2*t+1]+explore[i*A+t],-1.,1.);
    ur[T-1-t]=u[t];
   }
   y[t]=dot(kd,dr.data()+T-1-t,t+1)+dot(ku,ur.data()+T-1-t,t+1);
   double h=y[t]-std::clamp(y[t],-.8,.8);
   l[t]=y[t]*y[t]+risk*h*h+(t<A?.04*u[t]*u[t]:0.);
  }
 }
}
