// Causal, fixed-flow heat transport and its discrete closed-loop adjoint.
// Row-major arrays. Each call receives only the measured current/past features at action time.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
constexpr int A=32,T=52,H=10,F=14;
using Row=std::array<double,F>;
inline double dot(const double* a,const double* b,int n){
    double z=0;for(int i=0;i<n;++i)z+=a[i]*b[i];return z;
}
extern "C" void rollout(int batches,int mode,int horizon,const int* plants,
 const double* setup,const double* dist,const double* noise,const double* explore,
 const double* weights,double* feats,double* latent,double* acts,double* obs,
 double* costs,double* gradients,double* diagnostics){
    constexpr int size=(2+2*F)*T+H*H+H*H+1;
    for(int b=0;b<batches;++b){
        const double* p=setup+plants[b]*size;
        const double* kd=p; const double* ku=kd+T;
        const double* fd=ku+T;const double* fu=fd+F*T;
        const double* gram=fu+F*T;const double* rhs=gram+H*H;const double risk=rhs[H*H];
        const double* q=dist+b*T;double* u=acts+b*A;double* y=obs+b*T;
        double* X=feats+b*A*F;double* v=latent+b*A;double* loss=costs+b*T;
        double* grad=gradients+b*F;std::fill(grad,grad+F,0.);
        std::array<double,T> rev_u{},rev_q{},du{},penalty_grad{};int max_iter=0;double max_kkt=0.;
        for(int t=0;t<T;++t){
            rev_q[T-1-t]=q[t];
            if(t<A){
                double* x=X+t*F;
                for(int j=0;j<F;++j){
                    x[j]=dot(fd+j*T,rev_q.data()+T-1-t,t+1);
                    if(t)x[j]+=dot(fu+j*T,rev_u.data()+T-t,t);
                }
                x[H]+=noise[b*A+t];if(t)x[H+1]+=noise[b*A+t-1];
                double command=dot(weights,x,F);
                if(mode==1 || mode==3){ // Box-constrained finite-horizon MPC, coordinate descent to KKT tolerance.
                    std::array<double,H> seq{},lin{};
                    std::array<double,H> forecast{};
                    for(int j=0;j<H;++j)forecast[j]=x[j]+(mode==3?weights[0]*std::pow(weights[1],j)*x[H]:0.);
                    for(int j=0;j<H;++j)lin[j]=dot(rhs+j*H,forecast.data(),H);
                    auto gradient=[&](int j){
                        double result=lin[j]+dot(gram+j*H,seq.data(),H);
                        if(risk>0)for(int l=j;l<H;++l){
                            double z=forecast[l];for(int i=0;i<=l;++i)z+=rhs[i*H+l]*seq[i];
                            result+=risk*rhs[j*H+l]*(z-std::clamp(z,-.8,.8));
                        }
                        return result;
                    };
                    for(int iter=0;iter<400;++iter){
                        double change=0;
                        for(int j=0;j<H;++j){
                            double g=gradient(j);
                            if(risk==0){
                                double next=std::clamp(seq[j]-g/gram[j*H+j],-1.,1.);
                                change=std::max(change,std::abs(next-seq[j]));seq[j]=next;
                            }else{
                                double curvature=gram[j*H+j];
                                for(int l=j;l<H;++l){
                                    double z=forecast[l];for(int i=0;i<=l;++i)z+=rhs[i*H+l]*seq[i];
                                    if(std::abs(z)>.8)curvature+=risk*rhs[j*H+l]*rhs[j*H+l];
                                }
                                double old=seq[j],next=std::clamp(old-g/curvature,-1.,1.);seq[j]=next;
                                double gn=gradient(j);
                                if((g*gn<0) && std::abs(gn)>1e-9){
                                    // The derivative of this one-dimensional convex piece is monotone.
                                    double lo=std::min(old,next),hi=std::max(old,next);
                                    for(int k=0;k<23;++k){seq[j]=(lo+hi)*.5;if(gradient(j)>0)hi=seq[j];else lo=seq[j];}
                                    seq[j]=(lo+hi)*.5;
                                }
                                change=std::max(change,std::abs(seq[j]-old));
                            }
                        }
                        max_iter=std::max(max_iter,iter+1);
                        if(change<1e-9)break;
                    }
                    for(int j=0;j<H;++j){double g=gradient(j);
                       max_kkt=std::max(max_kkt,std::abs(std::clamp(seq[j]-g,-1.,1.)-seq[j]));}
                    command=seq[0];
                }
                v[t]=command+explore[b*A+t];u[t]=std::clamp(v[t],-1.,1.);
                rev_u[T-1-t]=u[t];
            }
            y[t]=dot(kd,rev_q.data()+T-1-t,t+1)+dot(ku,rev_u.data()+T-1-t,t+1);
            double exceed=y[t]-std::clamp(y[t],-.8,.8);penalty_grad[t]=y[t]+risk*exceed;
            loss[t]=y[t]*y[t]+risk*exceed*exceed+(t<A?.04*u[t]*u[t]:0.);
        }
        if(mode==2 || mode==4){
            std::array<double,T> feedback{};
            for(int k=0;k<T;++k)for(int j=0;j<F;++j)feedback[k]+=weights[j]*fu[j*T+k];
            int depth=horizon;
            if(mode==4){
                // Direct outlet credit and feedback-induced action credit both need their tails.
                double mass_y=0,mass_f=0;for(int k=0;k<T;++k){mass_y+=std::abs(ku[k]);mass_f+=std::abs(feedback[k]);}
                double rem_y=mass_y,rem_f=mass_f;depth=T;
                for(int k=0;k<T;++k){
                    rem_y-=std::abs(ku[k]);rem_f-=std::abs(feedback[k]);
                    if(rem_y<=.02*mass_y && rem_f<=.02*mass_f){depth=k+1;break;}
                }
            }
            max_iter=depth;
            for(int t=0;t<A;++t){
                int count=std::min(T-t,depth);
                du[t]=2.*(dot(ku,penalty_grad.data()+t,count)+.04*u[t])/A;
            }
            for(int t=A-1;t>=0;--t){
                if(std::abs(v[t])>=1.)continue;
                for(int j=0;j<F;++j)grad[j]+=du[t]*X[t*F+j];
                for(int k=0;k<std::min(t,depth);++k)du[t-1-k]+=du[t]*feedback[k];
            }
        }
        diagnostics[2*b]=max_iter;diagnostics[2*b+1]=max_kkt;
    }
}
