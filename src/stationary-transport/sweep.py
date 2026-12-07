from concurrent.futures import ProcessPoolExecutor
from compute import run
def execute(job):
    grid,wall,order,centered,end,sub,direct=job
    run(grid,wall,order,centered,end,sub,direct)
if __name__=='__main__':
    g1,g2,g3=(144,96,48),(160,112,56),(192,144,72)
    jobs=[(g3,8,2,True,10.,2,False),(g2,8,2,True,10.,2,False),(g1,8,2,True,10.,2,False),
          (g3,8,2,True,17.5,2,True)]
    for g in [g2,g3]:
        jobs+=[(g,n,1,False,1.,2,False) for n in [2,4,8,16]]
        jobs+=[(g,8,2,False,1.,2,False),(g,8,2,True,1.,4,False)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(execute,jobs))
