# Material transfer and heater placement

This directory supplies the initial CPU calculations used in Appendix E of *Outlet-temperature excursions following heat redistribution in a rotating duct*. The current Fig. 13 uses the finer GPU calculations in ../transport-gpu/. The three supplied D3Q27 velocity files are from the original production archive, at the reference pressure forcing, with 64 cells across the duct height. The flow stays steady while the heat equation evolves in three dimensions. Each port has a zero-mean linear flux ramp; each ramp has unit RMS over the full wall before the opposed ramps are combined. Times are in units of L/U0. Conductivities and volumetric capacities are solid-to-fluid ratios.

The 72 physical settings cross R = −4, 0, 4, c = 0.3, 0.9, K = 5, 10, 20, 40, and upstream fraction 0.25, 0.5, 0.75. Files under results/ contain 144 step integrations on two spatial grids. Six of those NPZs carry two additional, independently integrated reversals each. The 36 files in reversals/ use a lag selected solely from the endpoint materials K = 5 and 40. The 18 files in clock/ use half the finer grid's time step and four times as many output samples. This gives 210 integrated 3-D histories, including the commands stored in the same files as a step. For the widths calculation we use linear interpolation, zero prehistory, and a constant continuation at the last sample.

Using Python 3, NumPy, SciPy and a C++17 compiler, run the following in this directory. Step simulations and the direct-material and clock runs resume from their per-condition files. Choose a fresh directory to rerun from zero. Matplotlib is required for the figure.

    python experiment.py results
    python experiment.py results --interior
    python measure.py results
    python predict.py results
    python material_direct.py results
    python clock.py clock
    python preflight.py --device cpu
    python verify.py
    python plot.py Initial_CPU_Figure.pdf

cases.csv reports single-command extrema and threshold classifications. widths.csv contains seven relative margins on each grid. An infinite right endpoint denotes an unbounded connected excursion interval confirmed by the pre-return command. predictions.csv contains both cross-grid and withheld-conductivity comparisons. direct.csv records the twelve direct endpoint-material reversals, material_direct.csv the thirty-six independently integrated interior-material reversals, and clock.csv the time refinement. The 36 interior targets were excluded from constructing their predictions. Combined signed histories use amplitude d = 2 sin(0.55) for reversal and unit amplitude for the stored step.

PRFluids_Transport_Generalization_GPU.ipynb is a separate runnable production notebook with embedded inputs and CUDA code. It extends to 180 physical settings per grid, two finer grids, six extra temporal refinements and twelve direct reversals. It records a hardware preflight against the C++ solver, writes resumable case files and produces PRFluids_Transport_GPU_Results.zip. The completed production outputs and current analysis are in ../transport-gpu/. The CPU-side comparison of the exact CUDA thread bodies to thermal.cpp had maximum absolute error 2.78e-17 for the signed test command. The notebook runs an additional test of the actual device and launch sequence.
