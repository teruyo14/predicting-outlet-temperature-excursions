"""Time-point and time-pair certificates for bounded scalar correction."""
from pulse import *
from recover import FRESH
def pair_bound(B,H):
    # Independent exhaustive comparison in blocks. Also returns an explicit pair of times.
    vmax=0.;which=(0,0)
    for l in range(0,len(H),96):
        u=H[l:l+96,None];v=B[l:l+96,None]
        den=abs(u)+abs(H)
        scores=np.divide(abs(H*v-u*B),den,out=np.zeros_like(den),where=den>0)
        a,b=np.unravel_index(np.argmax(scores),scores.shape)
        if scores[a,b]>vmax:vmax=float(scores[a,b]);which=(l+a,int(b))
    return vmax,which
def main():
    rows=[];checks=[];selected=set()
    for group,keys in [('initial',TEST),('fresh',FRESH),('fine',FINE)]:
        for key in keys:
            g=wave(key)
            for lag in GAPS:
                for port in (0,1):
                    B,H,pre=response(g,lag,64,port);one=np.maximum(0,abs(B)-.35*abs(H));j=int(np.argmax(one))
                    a=choose(B,H,0,.35);minimum=max(pre,max(abs(B+a*H)));lower=max(pre,one[j])
                    # Independent exhaustive pair checks cover evenly stratified lags, both actuators and all datasets.
                    row=dict(group=group,R=key[0],c=key[1],gap=lag*DT,port=port,minimum=minimum,single=lower,
                             single_age=j*DT,pair_excess=max(minimum-lower,0))
                    rows.append(row)
                    if lag in (8,56,108,208,320):
                        pair,(i,k)=pair_bound(B,H)
                        exact=max(lower,pair)
                        assert abs(exact-minimum)<3e-8,(row,pair)
                        checks.append(dict(**row,pair=pair,age_a=i*DT,age_b=k*DT,error=abs(exact-minimum)))
    # Return exact witnesses for the strongest excess, independent of whether it lands on a scheduled lag.
    for group in ('initial','fresh','fine'):
        for port in (0,1):
            v=max((r for r in rows if r['group']==group and r['port']==port),key=lambda r:r['pair_excess'])
            key=(v['R'],v['c'],'_96x64x32' if group=='fine' else '')
            B,H,pre=response(wave(key),round(v['gap']/DT),64,port);pair,(i,k)=pair_bound(B,H)
            exact=max(v['single'],pair);assert abs(exact-v['minimum'])<3e-8
            checks.append(dict(**v,pair=pair,age_a=i*DT,age_b=k*DT,error=abs(exact-v['minimum'])))
    write('single_bounds.csv',rows);write('pair_bounds.csv',checks)
if __name__=='__main__':main()
