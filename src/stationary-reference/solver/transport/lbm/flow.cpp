#include "flow_core.h"
extern "C" void evolve(int steps, Domain d, const Lattice* l, double *a, double *b) {
    for(int t=0;t<steps;t++){
        double *in=t%2?b:a,*out=t%2?a:b;
        for(int i=0;i<d.x*d.y*d.z;i++) advance_cell(i,d,*l,in,out);
    }
}
