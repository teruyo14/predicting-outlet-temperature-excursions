"""Check the lowest insulating-slab decay rates against a two-layer transfer solution.
Lengths, diffusivity and rates are scaled by H, H**2/t0 and 1/t0.
Run with python contact_modes.py contact_modes.csv (NumPy only).
"""
import csv
import sys
from pathlib import Path

import numpy as np

CHI, K, CAPACITY, DEPTH = .3, 20., .8, .2


def end_flux(rate, resistance):
    # Start at the insulated solid exterior with unit temperature and zero flux.
    s = np.sqrt(rate * CAPACITY / (CHI * K))
    f = np.sqrt(rate / CHI)
    interface_flux = K * s * np.sin(s * DEPTH)
    fluid_trace = np.cos(s * DEPTH) - resistance * interface_flux
    return f * np.sin(f) * fluid_trace + np.cos(f) * interface_flux


def reference_rates(resistance, count=3):
    rates = []
    scan = np.linspace(1.e-7, 100., 10001)
    flux = end_flux(scan, resistance)
    for i in np.flatnonzero(flux[1:] * flux[:-1] < 0)[:count]:
        lo, hi = scan[i:i+2]
        for _ in range(56):
            mid = (lo + hi)/2
            if np.signbit(end_flux(mid,resistance)) == np.signbit(end_flux(lo,resistance)):
                lo = mid
            else:
                hi = mid
        rates.append((lo+hi)/2)
    assert len(rates) == count
    return np.array(rates)


def finite_volume(n, resistance):
    ns = n//5
    dy = np.r_[np.full(ns,DEPTH/ns),np.full(n,1/n)]
    mass = dy * np.r_[np.full(ns,CAPACITY),np.ones(n)]
    half = dy / (2*np.r_[np.full(ns,K),np.ones(n)])
    resistances = half[:-1] + half[1:]
    resistances[ns-1] += resistance
    g = CHI / resistances
    # Normalize the symmetric stiffness by the square root of each cell capacity.
    off = -g/np.sqrt(mass[1:] * mass[:-1])
    matrix = np.diag((np.r_[g,0]+np.r_[0,g])/mass) + np.diag(off,1) + np.diag(off,-1)
    return np.linalg.eigvalsh(matrix)[:4]


def main(path):
    with path.open('w', newline='') as out:
        csvout = csv.writer(out)
        csvout.writerow(('resistance','fluid_cells','wall_cells','mode','analytic_rate','fv_rate','relative_error','constant_mode_residual'))
        for rc in (0., .1, .25, .5):
            exact = reference_rates(rc)
            previous = np.inf
            for n in (20,40,80,160):
                eigenvalues = finite_volume(n,rc)
                errors = abs(eigenvalues[1:]/exact-1)
                assert errors.max() < previous and abs(eigenvalues[0]) < 1.e-8
                previous = errors.max()
                for i in range(3):
                    csvout.writerow((rc,n,n//5,i+1,exact[i],eigenvalues[i+1],errors[i],abs(eigenvalues[0])))
                print(rc,n,'max error (%)',100*previous)

if __name__ == '__main__':
    main(Path(sys.argv[1]))
