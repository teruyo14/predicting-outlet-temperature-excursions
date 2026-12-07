// Approximate-factorized Crank-Nicolson for the shared FV transport generator.
// All three-dimensional states are [z,y,x], with x contiguous. Inputs give
// positive transition rates to the two neighbours in each coordinate direction.
#include <algorithm>
#include <cmath>
#include <vector>
extern "C" void response(int nx,int nz,int ny,int samples,int sub,int scheme,double dt,
        const double* ly,const double* uy,const double* lz,const double* uz,
        const double* speed,const double* wall,const double* source,const double* weight,
        const double* command,double* out,const double* differential,double* difference
#ifdef CAPTURE
        ,double* final_field
#endif
        ){
    const int cells=ny*nz, n=nx*cells; const double s=.5*dt;
    std::vector<double> t(n,0),delta(n),invY(cells),facY(cells),invZ(cells),facZ(cells);
    std::vector<double> invX(n),facX(n);
    for(int c=0;c<cells;c++){
        int y=c%ny,z=c/ny;
        invY[c]=1/(1+s*(ly[c]+uy[c])-(y?s*ly[c]*facY[c-1]:0));
        facY[c]=s*uy[c]*invY[c];
        invZ[c]=1/(1+s*(lz[c]+uz[c])-(z?s*lz[c]*facZ[c-ny]:0));
        facZ[c]=s*uz[c]*invZ[c];
        for(int x=0;x<nx;x++){
            int i=c*nx+x;double left=speed[c]+(x?wall[c]:0),right=(x+1<nx?wall[c]:0);
            invX[i]=1/(1+s*(left+right)-(x?s*left*facX[i-1]:0));
            facX[i]=s*right*invX[i];
        }
    }
    for(int k=0;k<samples*sub;k++){
        for(int c=0;c<cells;c++){
            int y=c%ny,z=c/ny,l=(y?c-1:c)*nx,r=(y+1<ny?c+1:c)*nx;
            int b=(z?c-ny:c)*nx,f=(z+1<nz?c+ny:c)*nx,off=c*nx;
            for(int x=0;x<nx;x++){
                int i=off+x;double v=t[i],prev=x?t[i-1]:0,next=x+1<nx?t[i+1]:v;
                double adv=prev-v;
                if(scheme==2 && speed[c]>0) {
                    if(x==0) adv=-2*v;
                    else if(x==1) adv=2.5*prev-1.5*v;
                    else adv=2*prev-.5*t[i-2]-1.5*v;
                }
                double a=speed[c]*adv+wall[c]*((x?prev-v:0)+(next-v));
                delta[i]=dt*(a+ly[c]*(t[l+x]-v)+uy[c]*(t[r+x]-v)
                     +lz[c]*(t[b+x]-v)+uz[c]*(t[f+x]-v)+source[i]*command[k]);
            }
        }
        // Tridiagonal inverses on y,z then x: solve for the increment.
        for(int c=0;c<cells;c++){
            int off=c*nx,previous=(c%ny?c-1:c)*nx;
            for(int x=0;x<nx;x++)delta[off+x]=(delta[off+x]+s*ly[c]*delta[previous+x])*invY[c];
        }
        for(int c=cells-1;c>=0;c--){
            if(c%ny+1==ny)continue;
            for(int x=0;x<nx;x++)delta[c*nx+x]+=facY[c]*delta[(c+1)*nx+x];
        }
        for(int c=0;c<cells;c++){
            int off=c*nx,previous=(c>=ny?c-ny:c)*nx;
            for(int x=0;x<nx;x++)delta[off+x]=(delta[off+x]+s*lz[c]*delta[previous+x])*invZ[c];
        }
        for(int c=cells-ny-1;c>=0;c--)
            for(int x=0;x<nx;x++)delta[c*nx+x]+=facZ[c]*delta[(c+ny)*nx+x];
        for(int c=0;c<cells;c++){
            int off=c*nx;
            if(!wall[c]){ // One-way upwind stencil: constant diagonal and downstream sweep.
                double p=0,inverse=invX[off],left=s*speed[c];
                if(scheme==2) {
                    double prev2=0, prev=delta[off]/(1+2*left);
                    t[off]+=prev;
                    for(int x=1;x<nx;x++){
                        const double lower=(x==1?2.5*prev:2*prev-.5*prev2);
                        const double inc=(delta[off+x]+left*lower)/(1+1.5*left);
                        t[off+x]+=inc;prev2=prev;prev=inc;
                    }
                } else {
                    for(int x=0;x<nx;x++){p=(delta[off+x]+left*p)*inverse;t[off+x]+=p;}
                }
            } else {
                delta[off]*=invX[off];
                for(int x=1;x<nx;x++)
                    delta[off+x]=(delta[off+x]+s*wall[c]*delta[off+x-1])*invX[off+x];
                t[off+nx-1]+=delta[off+nx-1];
                for(int x=nx-2;x>=0;x--){delta[off+x]+=facX[off+x]*delta[off+x+1];t[off+x]+=delta[off+x];}
            }
        }
        if((k+1)%sub==0){
            double mixed=0, imbalance=0;
            for(int c=0;c<cells;c++){
                const double face=scheme==2?1.5*t[(c+1)*nx-1]-.5*t[(c+1)*nx-2]:t[(c+1)*nx-1];
                mixed+=weight[c]*face;
                imbalance+=differential[c]*face;
            }
            out[(k+1)/sub]=mixed;
            difference[(k+1)/sub]=imbalance;
        }
    }
#ifdef CAPTURE
    std::copy(t.begin(),t.end(),final_field);
#endif
}
