"""Recompute the return decisions from raw GPU records; two independent operator checks.
Usage: python audit.py Rotating_Duct_R74_GPU_Results.zip R74_Colab_Inputs.zip audit.json
Requires Python 3 and NumPy. No GPU is required.
"""
import argparse
import io
import itertools
import json
import re
import zipfile
from pathlib import Path

import numpy as np


LAGS = np.array([0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0, 1.25, 1.5])


def records(raw_file, forecasts):
    peaks, chosen = {}, {}
    with zipfile.ZipFile(raw_file) as raw, zipfile.ZipFile(forecasts) as predicted:
        for path in raw.namelist():
            match = re.fullmatch(r'raw/(gpu32|gpu48)/([^/]+)/phase(\d\d)\.npz', path)
            if not match:
                continue
            grid, case, phase = match.groups()
            with np.load(io.BytesIO(raw.read(path))) as record:
                traces = record['y']
            assert traces.shape == (10, 193) and np.isfinite(traces).all()
            peaks[grid, case, int(phase)] = abs(traces[1:]).max(axis=1)
            if case in chosen:
                continue
            period = int(re.search(r'_P(\d+)_', case).group(1))
            with np.load(io.BytesIO(predicted.read('forecasts/' + case + '.npz'))) as prediction:
                steps = prediction['phase']
            choices = []
            for start in range(16):
                heights = []
                for lag in LAGS:
                    delay = int(64 * lag)
                    second = (start + int(16 * lag / period)) % 16
                    wave = steps[start].copy()
                    wave[delay:] -= steps[second, :-delay]
                    heights.append(abs(wave).max())
                choices.append(int(np.argmax(heights)))
            chosen[case] = choices

    totals, changed, ties = {}, [], []
    for grid in ('gpu32', 'gpu48'):
        exact = equal = within = count = 0
        for (g, case, phase), values in sorted(peaks.items()):
            if g != grid:
                continue
            count += 1
            best = int(np.argmax(values))
            pick = chosen[case][phase]
            exact += int(pick == best)
            equal += int(values[pick] == values[best])
            within += int(values[pick] >= .99 * values[best])
            if pick != best and values[pick] == values[best]:
                ties.append(dict(grid=g, case=case, phase=phase, shortest=LAGS[best], selected=LAGS[pick]))
            if grid != 'gpu48':
                continue
            coarse = peaks['gpu32', case, phase]
            other = int(coarse.argmax())
            if best != other:
                changed.append(dict(case=case, phase=phase, coarse_best=LAGS[other], fine_best=LAGS[best],
                                    lags=LAGS.tolist(), coarse_peaks=coarse.tolist(), fine_peaks=values.tolist(),
                                    coarse_loss_percent=100*(coarse[other]-coarse[best])/coarse[other],
                                    fine_loss_percent=100*(values[best]-values[other])/values[best]))
        totals[grid] = dict(starts=count, shortest=exact, maximal_amplitude=equal, within_one_percent=within)
    assert totals['gpu32']['starts'] == 1024 and totals['gpu48']['starts'] == 256 and len(chosen) == 64
    harmonic_losses = []
    for (grid, case, phase), values in peaks.items():
        if grid == 'gpu32' and '_H35_' in case:
            sine = peaks[grid, case.replace('_H35_', '_H0_'), phase]
            loss = 100 * (1 - values[sine.argmax()]/values.max())
            harmonic_losses.append((loss,case,phase))
    loss, name, index = max(harmonic_losses)
    return dict(totals=totals, alternative_maxima=ties, changed_optimum=changed,
                worst_harmonic_transfer=dict(loss_percent=loss,case=name,phase=index))


def ideal_ceilings():
    result = {}
    for name, heights in dict(C=[2,-6,5,-4,4], D=[-2,5,-4,6,-4], E=[2,4,5,-6,-4]).items():
        knots = np.zeros(11)
        knots[1::2] = np.array(heights) / 6
        result[name] = {}
        for n in (2,3):
            ages = np.array(list(itertools.combinations_with_replacement(range(11), n)))[:, ::-1]
            # On each ordered segment cell the complex jump sum is affine.
            # Its norm has a maximum at one of these vertices.
            result[name][str(n)] = max(float(abs(knots[ages] @ np.diff(np.exp(
                1j * 1.1 * np.r_[0,np.cumsum(signs)]))).max())
                for signs in itertools.product((-1,1), repeat=n))
    return result


def check_projection():
    # Manufactured circulation on an anisotropic section with impermeable walls.
    rng = np.random.default_rng(78)
    rows, cols, rank = 11, 19, 8
    dy, dz = 1/rows, 2.7/cols
    stream = np.zeros((rows+1,cols+1))
    stream[1:-1,1:-1] = rng.normal(size=(rows-1,cols-1))
    cells = np.arange(rows*cols).reshape(rows,cols)
    q = np.r_[np.diff(stream[1:-1,:],axis=1).ravel(), -np.diff(stream[:,1:-1],axis=0).ravel()]
    src = np.r_[cells[:-1].ravel(), cells[:,:-1].ravel()]
    dst = np.r_[cells[1:].ravel(), cells[:,1:].ravel()]
    phi, _ = np.linalg.qr(rng.normal(size=(cells.size,rank)))
    phi /= np.sqrt(dy*dz)
    psi = np.sqrt(dz)*phi
    flux = q[:,None]*(phi[src]+phi[dst])/2
    div = np.zeros_like(phi)
    np.add.at(div,src,-flux/(dy*dz))
    np.add.at(div,dst, flux/(dy*dz))
    direct = 50*dy*dz*(phi.T @ div)
    edge = (50/dz)*(psi[dst]-psi[src]).T @ (q[:,None]*(psi[src]+psi[dst])/2)
    return dict(relative_face_sum_error=np.linalg.norm(direct-edge)/np.linalg.norm(direct),
                relative_skew_residual=np.linalg.norm(edge+edge.T)/np.linalg.norm(edge))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('result_zip','input_zip','output'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    result = dict(periodic=records(args.result_zip,args.input_zip),ideal=ideal_ceilings(),projection=check_projection())
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
