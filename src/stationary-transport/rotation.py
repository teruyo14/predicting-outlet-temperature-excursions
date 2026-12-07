"""Cross the two axial profiles with both divergence-free secondary flows."""
from compute import run
from concurrent.futures import ProcessPoolExecutor
def task(case):
    g,axial,secondary=case
    run(g,8,2,True,1.25,2,False,axial,secondary)
if __name__=='__main__':
    cases=[(grid,a,s) for grid in [(160,112,56),(192,144,72)] for a in [-1,1] for s in [-1,1,0]]
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(task,cases))
