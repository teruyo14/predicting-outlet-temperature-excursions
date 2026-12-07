// Post-collision populations in structure-of-arrays order. Axial ends are periodic.
#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
#define INLINE __device__ __forceinline__
#else
#define INLINE inline
#endif
struct Domain {int x,y,z,q; double even,odd,g,rot;};
struct Lattice {int x[27],y[27],z[27],opp[27]; double w[27];};
INLINE void advance_cell(int i, Domain d, const Lattice &l, const double *old, double *next) {
    const int n=d.x*d.y*d.z, y=i%d.y, z=i/d.y%d.z, x=i/(d.y*d.z);
    double f[27],rho=0,mx=0,my=0,mz=0;
    for(int a=0;a<d.q;++a) {
        int sy=y-l.y[a], sz=z-l.z[a], sx=x-l.x[a];
        if (sx<0) sx+=d.x; else if(sx>=d.x) sx-=d.x;
        f[a]=(sy<0 || sy>=d.y || sz<0 || sz>=d.z) ? old[l.opp[a]*n+i] : old[a*n+(sx*d.z+sz)*d.y+sy];
        rho+=f[a]; mx+=f[a]*l.x[a]; my+=f[a]*l.y[a]; mz+=f[a]*l.z[a];
    }
    // Rotation about z. Solve the velocity-dependent half-force relation implicitly.
    double h=.5*d.rot, ux=(mx/rho+.5*d.g+h*my/rho)/(1+h*h), uy=my/rho-h*ux, uz=mz/rho;
    double ax=d.g+d.rot*uy, ay=-d.rot*ux, base=1-1.5*(ux*ux+uy*uy+uz*uz), udota=ux*ax+uy*ay;
    for(int a=0;a<d.q;++a) {
        double cu=l.x[a]*ux+l.y[a]*uy+l.z[a]*uz, ca=l.x[a]*ax+l.y[a]*ay;
        double scale=rho*l.w[a], symmetric=.5*(f[a]+f[l.opp[a]]), antisymmetric=f[a]-symmetric;
        double eqs=scale*(base+4.5*cu*cu), eqa=scale*3*cu;
        next[a*n+i]=f[a]-d.even*(symmetric-eqs)-d.odd*(antisymmetric-eqa)
                   +scale*((1-.5*d.even)*(9*cu*ca-3*udota)+(1-.5*d.odd)*3*ca);
    }
}
