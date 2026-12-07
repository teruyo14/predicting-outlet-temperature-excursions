"""Separate finite lattice speed from grid effects at fixed physical Re, R and pressure gradient."""
import json
import numpy as np
from flow_compare import OUT,write,reference
from flow import solve,cpu_engine
from heat import run
def main():
    rows=[]
    for h,scales in [(32,(.035,.0175)),(64,(.035,.0175,.00875))]:
        mac=np.load(OUT/f'mac_h{h}_r-4.npz')['u']
        for vel in scales:
            target=OUT/f'lbm_h{h}_r-4_speed{vel}.npz'
            if not target.exists():
                cells,info=solve(27,h,1,-4,cpu_engine(),uref=vel)
                np.savez_compressed(target,u=cells,meta=json.dumps(info))
            with np.load(target) as f:b=f['u'];info=json.loads(str(f['meta']))
            xdiff=np.linalg.norm(b[0]-mac[0])/np.linalg.norm(b[0])
            sdiff=np.linalg.norm(b[1:]-mac[1:])/np.linalg.norm(b[1:])
            if vel==.035:assert np.max(abs(b-reference(h,-4)))<2e-6
            peak=''
            if h==64:
                heat=OUT/f'lbm_h64_speed{vel}_peak.npz'
                if not heat.exists():np.savez_compressed(heat,g=run(b,(192,144,72),4,.75))
                peak=np.load(heat)['g'].max()
            rows.append(dict(h=h,uref=vel,mach=info['mach'],bulk=info['bulk'],axial=xdiff,secondary=sdiff,p=peak))
            write('mach.csv',rows);print(rows[-1],flush=True)
if __name__=='__main__':main()
