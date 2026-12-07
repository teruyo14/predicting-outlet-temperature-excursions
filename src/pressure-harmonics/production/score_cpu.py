"""With R74_Colab_Inputs.zip extracted under bundle/, re-score the complete cpu12/ directory."""
from pathlib import Path
from collections import defaultdict
import hashlib,json,sys
import numpy as np
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'bundle/code'))
from records import check_lock
from design import CASES
from score74 import score_case,append_rows,save_rows,finish
def main():
    token=check_lock();folder=root/'build/cpu12';out=root/'build/cpu12-scores';out.mkdir(exist_ok=True)
    rows=defaultdict(list);validation=[];count=0
    for c in CASES:
        with np.load(folder/(c['id']+'.npz')) as z:
            y=z['y'];assert y.shape==(16,10,193) and str(z['lock'])==token and str(z['sha'])==hashlib.sha256(y.tobytes()).hexdigest()
        block,idmax,P=score_case('cpu12',c,y);append_rows(rows,block)
        validation.append(dict(case=c['id'],max_abs=idmax));count+=len(y)*y.shape[1]
    assert count==10240
    save_rows(out/'identity.csv',validation)
    summary=finish(out,rows,[('cpu12',c) for c in CASES]);maxdiff=max(x['max_abs'] for x in validation)
    assert maxdiff<=3e-9
    print('10240 physical CPU histories: max superposition residual',maxdiff)
    for s in summary:
        if s['selection']=='all' and not s['case'] and (not s['waveform'] or s['model']=='phase'):
            print(s['model'],s['waveform'],s['hits'],s['starts'],s['within_one_percent'],s['peak_mean'],s['regret_max'],s['peak_max'])
    a=rows['peak_age'];print('timing',sum(v['error_t0']<=1/64 for v in a),len(a),sum(v['sign_flip'] for v in a),max(v['error_t0'] for v in a))
if __name__=='__main__':main()
