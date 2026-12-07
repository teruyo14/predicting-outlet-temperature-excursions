# Reproducing the reviewer-requested comparisons

The CSV files in this directory contain the results reported in Sections 3.1, 4.3 and 5.1 and Supplements S4.2 and S5.2. Extract the full verification ZIP, then run these commands at its top level with Python 3, NumPy, SciPy, pandas and a C++17 compiler available as c++. No GPU or network connection is required.

```sh
python revision89/margins.py
python revision89/control.py
python revision89/periodic.py
```

- `margins.py` pairs the two finest stationary grids by rotation, wall capacity, conductivity and heater split. It also reads the 64-flow pulse scores, the 64 locked velocity orbits and the steady geometry reference results. Its outputs are `summary.json`, `stationary_margins.csv` and `velocity_shape.csv`. Pulse screening uses a strict dimensionless cutoff of 0.23.
- `control.py` reruns the validation-selected five-seed policies on two independent transport discretizations, using identical loads and measurement noise across policies and rotations. It checks the pooled contrasts and their percentile intervals against the archived values. The costs are in `costs.csv` and the paired differences in `contrasts.csv`. DC denotes donor-cell fluxes and RC denotes reconstructed fluxes.
- `periodic.py` runs five reduced-model settings for each of eight prescribed fine-subset flows with even parity of the width, period and Reynolds-number indices. It independently constructs finer periodic momentum solutions, checks the base waveform against the locked forecast, and scores every setting against both archived direct grids. Each completed flow prints its identifier. `periodic.csv` contains 80 rows, each summarizing 144 paired pulse predictions. Signed relative errors and mean absolute relative errors are expressed in percent. Each flow has equal weight in the means. These comparisons use the same 1,152 physical pulses across settings and grids.

To check file integrity before rerunning, use `shasum -a 256 -c SHA256SUMS.txt` at the top level. Recomputations overwrite the derivative CSV and JSON files in the extracted copy. The publication plot for Figure S13 and the data used for each of its four panels are in the Overleaf ZIP under `plot_sources`.
