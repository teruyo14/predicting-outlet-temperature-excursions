# MAC and D3Q27 on the rotating duct

Compare momentum solvers at a fixed physical pressure gradient, reference Reynolds number 8, duct width/height 3 and signed rotation about the width axis. Fully developed velocity is independent of x; wall and fluid temperatures evolve in three spatial dimensions. All temperatures and times use the normalization of manuscript revision 53. The manuscript reports normalized L2 and flux-weighted outlet measurements. CPU runs use float64. No GPU is needed to reproduce the new calculations. The production L4 and two T4 returns are retained unchanged.

## Reproduce

Python 3.10+, NumPy, SciPy, C++17 and a BLAS library. From the unpacked directory:

```sh
cd transport41
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 TRANSPORT_RL_TASK=risk
python mac54/flow_compare.py
python mac54/production.py --workers 3
python mac54/mach.py
python mac54/audit.py
python mac54/policy.py
```

Results are under mac54/results. Delete a particular trajectory file to recompute it; the two production drivers reuse completed trajectories. The flow script recomputes comparisons from the stored fields. For an entirely fresh run, use an empty results directory. Figure 9 can be generated independently with Matplotlib:

```sh
PYTHONPATH=. python -c 'from paper_style import style; from mac54.figure import mac_figure; from matplotlib.backends.backend_pdf import PdfPages; style(); book=PdfPages("release/Figure9.pdf"); mac_figure(book); book.close()'
```

## Discretization and checks

In units of H and U0 the forcing is (G+Rv, −Ru, 0). G is fixed by an analytic nonrotating rectangular-duct conductance. Pressure and axial velocity are sampled at cross-sectional cell centers. In-plane normal velocities live on faces; tangential wall velocities satisfy no slip through odd ghost values. Centered differences, face-to-center averages and the negative adjoint pressure gradient form a coupled steady velocity–pressure solve. A fixed pressure gauge removes the redundant continuity equation. Centred advection is iterated to a steady-state tolerance, with the complete residual and all cell divergences checked. No LBM field initializes the MAC calculation. velocity L2 differences use collocated cell-center fields. The nonrotating profile is compared with the analytic series. No free-surface markers or fictitious transient startup are present.

Both flows are mapped onto exactly the same heat finite-volume operator, heater, conductivity, capacity and downstream flux measurement. The velocity-to-face flux map includes the same discrete continuity correction for each velocity source. The CPU step is an approximate-factorized Crank–Nicolson increment, using tridiagonal transverse solves and a streamwise solve. Reflection symmetry is checked before working on half the width. A small full-domain matrix exponential tests transport time integration. Three time steps on the finest mesh test peak sensitivity; the original GPU histories independently test the full D3Q27 outlet calculation. A separately forced direct heat solve and a sum of delayed step responses are compared on both fine grids. GPU forward Euler and CPU factored CN have distinct time errors. Use LBM-CPU against MAC-CPU to isolate the effect of the velocity field.

The rotation is −4, wall heat capacity ratio 0.3, and threshold 0.6259196744110879 in bands.csv. Positive margin is an exceedance of the absolute value in the preselected time window [16.35,17.5] at a return spacing of 12.35. Negative outlet deviations are reported with their signs. Band widths and endpoints come from the signed single-step waveform. The four heat grids share an h=64 velocity grid. momentum_refinement.csv varies the MAC velocity grid at two fixed thermal resolutions; thermal_timestep.csv varies the thermal step. mach.csv varies the LBM lattice speed at fixed Re and rotation, with a fully developed single streamwise velocity layer; the standard speed is checked against the production fields. policy.csv and policy_intervals.csv use the earlier unmodified policy weights and model bank on the two sign-extreme rotations, wall capacity 0.6, 160×112×56 thermal cells, two load reset rates and 320 common histories per rate. Training-seed and history resampling keeps both test rotations fixed. No solver speed benchmark or independent thermal spatial discretization is inferred.
