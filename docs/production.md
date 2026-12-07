# Production runs

The review commands work on the CPU. Raw rescoring starts from the stored direct histories and the independent, fixed forecast archive. New CSVs appear under `results/<study>/`. A phase, an interval, a grid and a model can share the same physical solution. Interpret the following denominators in their own units.

| Study supplied to the command | Physical comparison | Reference checks |
|---|---|---|
| sinusoidal-flow | Eight periodic velocity fields, sixteen starts per field | 126 of 128 exact choices on the 48-cell reference |
| pressure-harmonics | 64 flows under sinusoidal and two-harmonic forcing | 12,800 saved histories; 9,216 main-grid start–interval cases |
| pulsating-contact | Contact resistance in periodic and matched steady flow | 12,320 histories, 43,488 model–pulse scores, 1,536 interaction scores |

Run `python reproduce.py prepare-colab pulsating-contact` from the repository root. Open the exported notebook in a Colab GPU runtime and supply its accompanying input ZIP at the upload prompt. Use the same command with either of the other study names. The exported ZIP retains the format required by the production notebook. The programs do not require private account paths. The velocity-field inventory in this repository identifies each saved field.

To inspect or rerun the earlier stationary experiments using their original working directories, run `python reproduce.py restore-production`. The command writes a separate tree under `results/production/`. Study notebooks, relative imports, protocols and original source references resolve together in that tree. The saved velocity fields are restored with it. Production scripts can write to their working directories.

The environment for the complete CPU workflow is specified in the root requirements.txt. The original CPU checks and raw scoring were also exercised with Python 3.11, NumPy 1.26.4, SciPy 1.14.1 and pandas 2.2.3. The figure pipeline was exercised separately with Python 3.12, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.7 and pypdf 6.21.4. Native solvers use a C++17 compiler. Original GPU runs use NVIDIA CUDA and CuPy as specified by each notebook. Different compilers and plotting backends can change roundoff or PDF metadata.

The supplied protocols for the pressure-harmonic and pulsating-contact studies are English translations of the recorded plans. For the published results, the original forecast locks and run identifiers are retained. The raw scorers verify the recorded numerical inputs and direct histories. When preparing a new Colab run, the exporter updates the documentation entries in a copy of the input lock so the new run can validate the English bundle.

The reference directory contains the publication figures. All panels use the same pinned Matplotlib version and bundled DejaVu Sans font. Color, marker shape and line style distinguish the series. Field maps and color bars retain the physical scales in the captions.
