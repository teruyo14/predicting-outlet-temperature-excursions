# Predicting outlet-temperature excursions after heat redistribution in a rotating duct with a conducting wall

This repository contains the code and simulation data for the study by Nozomu Fujisawa and Masaaki Kondo. Nozomu Fujisawa developed the software, ran the simulations, and curated the data. Masaaki Kondo supervised the research and reviewed and edited the manuscript.

Use the numerical solvers, prescribed inputs, velocity fields, and outlet-temperature histories to reproduce the study. The forecasts recorded before direct integration are included alongside the direct solutions. The plotting scripts and table exports run on these saved records.

## Reproduce the article results

Extract the repository ZIP once or clone the repository. Open a terminal in the directory containing this README and `reproduce.py`. With Python 3.12, run:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py all
```

On Windows, activate the environment with `.venv\Scripts\activate`. After installing the Python packages, the complete workflow runs locally on a CPU without network access. It checks the reported numerical comparisons, exports all eight tables, independently rescores the four GPU studies from their saved waveforms, and regenerates the 11 main and 13 supplementary figures. Figure S1 has two components, so there are 25 figure PDFs. Progress messages identify the current study or figure.

| Output | Directory |
|---|---|
| Main and supplementary figure PDFs | `results/figures/` |
| Main Tables 1–2 and Tables S1–S6, as CSV | `results/tables/` |
| Independently rescored histories and comparison logs | `results/sinusoidal-flow/`, `results/pressure-harmonics/`, `results/pulsating-contact/`, `results/short-period/` |

[Figure and table index](docs/figures-and-tables.md) · [Definitions and units](docs/quantities.md) · [Notebook walkthrough](Review.ipynb)

## Additional numerical checks

The added records are in [data/additional-verification](data/additional-verification). Run `python reproduce.py table S5` for the four-grid comparison. The following commands reproduce the two-capacity filter, compare the frozen-model ranks, and regenerate the additional CPU grids. The 32- and 48-cell references are read directly from the original deposit. Run from the repository root. The direct integrations and rank calculations require a C++17 compiler and the installed dependencies. Use a separate output directory to preserve the published records.

```sh
python reproduction/additional/contact_filter.py --output results/additional
python reproduction/additional/periodic.py rank --output results/additional
python reproduction/additional/periodic.py grid --output results/additional
python reproduction/additional/periodic.py grid64 --output results/additional
python reproduction/additional/summary.py
```

Each of the eight grid jobs records the signed extrema and time of the largest absolute pulse. The two operating-limit cases and the interaction case were selected after examining earlier results. The rank warning uses only the two predictions. The 48-cell histories are used to score its performance. The separate short-period study uses the [Colab notebook](reproduction/frequency/Short_Period_Pulsation_Colab.ipynb), [protocol](reproduction/frequency/PROTOCOL.md) and [prespecified forecasts](data/short-period-forecasts). Create its uploadable input with `python reproduction/frequency/package.py Short_Period_Pulsation_Inputs.zip`. Section 5.1 and Supplement S4.4 report the complete test. The [outlet histories](data/short-period-pulsation) contain 48 short-period flows, with 24 repeated on the finer grid. Run `python reproduce.py rescore short-period` to regenerate choice, amplitude, timing, phase-modulation and paired-grid comparisons from the raw traces and prior forecasts. Run `python reproduce.py table S6` to export the principal results.

## Inspect a result

Use `python reproduce.py figure 3` to draw the axial-velocity fields and compare the peak times for opposite rotations. Use `python reproduce.py figure 11` to plot the interaction between pulsation and contact resistance, or `python reproduce.py table S4` for the material-dependent forecast comparison. The [Figure 11 example](docs/contact-example.md) traces its quantities back to the outlet histories. Generated figure PDFs are written to `results/figures/` by default.

## Run the original simulations

The CPU workflow uses recorded direct simulations. For a fresh GPU run, generate the notebook and its input bundle from this same repository:

```sh
python reproduce.py prepare-colab sinusoidal-flow
python reproduce.py prepare-colab pressure-harmonics
python reproduce.py prepare-colab pulsating-contact
python reproduce.py prepare-colab short-period
```

Each command writes to `results/colab/<study>/`. Open the notebook in a Colab GPU runtime and supply the bundle from the same folder. For the stationary experiments, `python reproduce.py restore-production` reconstructs the production programs and inputs under `results/production/`. [Simulation environments and study sizes](docs/production.md)

## Repository contents

- [data](data) contains simulation inputs, velocity fields, outlet histories and scored records grouped by physical study. The [velocity-field index](docs/velocity-fields.csv), [CSV column index](docs/csv-schemas.csv) and [array examples](docs/array-examples.csv) identify the files and variables.
- [src](src) contains the numerical solvers and study programs. [reproduction](reproduction) contains the figure, table and scoring workflows.
- [provenance](provenance) records how the prescribed inputs and production programs correspond to the deposited records. Its historical production notes retain their original wording. For attribution of this release, use [CITATION.cff](CITATION.cff).

Please cite Nozomu Fujisawa for the dataset and software, and both authors when citing the article. The data are licensed under CC BY 4.0 and the code under MIT. [Licenses and attribution](LICENSE.md) · [Citation metadata](CITATION.cff)
