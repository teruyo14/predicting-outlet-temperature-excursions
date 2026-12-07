"""Standalone entry point for the A100 production experiment. Requires CuPy, SciPy and tqdm."""
import argparse
from pathlib import Path
from gpu_study import study
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('PRFluids_A100'));p.add_argument('--mode',choices=('FULL','SMOKE'),default='FULL')
    a=p.parse_args();print(study(a.out,a.mode))
