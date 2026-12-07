"""The same signed-pulse trace tests the CUDA launch sequence or the serial kernel bodies."""
import argparse
import ctypes as ct
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from device import factors, gpu_step
from experiment import DT, HERE, arguments, cpu_step

def emulated(shape,args,cmd,sub):
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'check.so'
        subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-fPIC','-shared',str(HERE/'emulate.cpp'),'-o',str(lib)],check=True)
        fn=ct.CDLL(str(lib)).replay
        arr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
        fn.argtypes=[ct.c_int]*5+[ct.c_double]+[arr]*18;fn.restype=None
        state=np.zeros(np.prod(shape));work=state.copy();out=np.zeros(len(cmd)//sub+1)
        fn(*shape,len(cmd),sub,DT/sub,*args,*factors(shape,args,DT/sub/2),cmd,work,state,out)
        return out
def run(device):
    shape,args=arguments(64,4,.9,40,.25)
    cmd=np.r_[np.ones(180),np.full(150,-.4),np.zeros(182)]
    ref=cpu_step(shape,args,cmd,2)
    ans=(gpu_step if device=='cuda' else emulated)(shape,args,cmd,2)
    err=float(abs(ref-ans).max())
    if not (abs(ref).max()>.03 and err<3e-10):raise AssertionError((err,abs(ref).max()))
    return err
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    print(run(p.parse_args().device))
