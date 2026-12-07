"""Vary one thermal resolution at a time in the higher-order calculation."""
from compute import run
from concurrent.futures import ProcessPoolExecutor
def one(x):
    grid,solid=x
    run(grid,solid,2,True,1.,2,False)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as p:
        list(p.map(one,[((256,144,72),8),((192,192,96),8),((192,144,72),16),((192,144,72),2)]))
