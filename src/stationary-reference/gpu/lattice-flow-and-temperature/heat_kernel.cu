// Positive forward Euler update for a conservative seven-point conjugate finite-volume matrix.
extern "C" __global__ void heat_step(int n, const int *row,const int *col,const double *p,
                                    const double *src,const double *x,double *y){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    double v=src[i];
    for(int j=row[i];j<row[i+1];j++)v+=p[j]*x[col[j]];
    y[i]=v;
}
