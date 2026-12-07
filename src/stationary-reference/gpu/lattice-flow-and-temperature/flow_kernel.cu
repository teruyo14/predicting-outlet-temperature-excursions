static_assert(sizeof(Domain)==48 && sizeof(Lattice)==648, "Unexpected CUDA structure layout");
extern "C" __global__ void advance(const Domain *d,const Lattice *l,const double *a,double *b){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<d->x*d->y*d->z) advance_cell(i,*d,*l,a,b);
}
