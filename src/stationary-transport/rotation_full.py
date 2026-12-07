from compute import run
from concurrent.futures import ProcessPoolExecutor
def job(v):
    axial,secondary,direct=v
    run((192,144,72),8,2,True,17.5 if direct else 10.,2,direct,axial,secondary)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(job,[(1,1,False),(-1,0,False),(1,0,False),(1,1,True)]))
