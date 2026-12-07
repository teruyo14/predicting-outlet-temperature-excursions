Numerical data and software
Outlet-temperature excursions following heat redistribution in a rotating duct
Nozomu Fujisawa and Masaaki Kondo

Description: Computed duct velocity and temperature fields, signed outlet histories, controller evaluations, four production notebooks and their outputs, and scripts for verification and plotting. The article PDF includes every numbered figure and table and appendices A and B.

Time is in units of L/U0. Temperature is scaled by the steady bulk rise under uniform reference heating at the nonrotating reference flow rate. Grid triplets list fluid cells in x, z, y order. The outlet is the discharge-weighted temperature at the exit.

Reading and verification
From the extracted numerical archive, use Python 3 with NumPy and SciPy.
    python science/verify.py
    python base/verify.py
The first checks both reconstructed-flux direct histories against superposition, the global peak against the observation window, the outlet section integrals, the pulse counts and policy scores. The second independently checks the baseline runs. SHA256SUMS.txt lists the checksums of all packaged files except the manifest itself.

JFM manuscript figures and tables
Figure 1. Analytic heater profiles and timing, with the step from science/histories/.
Figure 2. science/velocity.npz, science/positive_velocity.npz and histories of length 1.25 transit times.
Figure 3. science/fields/R-4.npz and R4.npz, 17.5-transit histories, and science/tables/weight_sweep.csv.
Figure 4. Ideal waveforms in extended/transport41/figures47.py and conditional-count results in extended/transport41/results/focused/.
Figure 5. extended/transport41/results/volume/ (fields and traces).
Figure 6. extended/transport41/results/delay/ (actuator dynamics, direct histories, and band survey).
Figure 7. extended/transport41/results/delay/physical_direct.npz and port histories in that folder.
Figure 8. base/correction/direct_volume.npz and base/correction/timing.csv.
Figure 9. extended/transport41/govern51/results/ (timing, original transfer set, and further flows).
Figure 10. material-transfer/ and transport-gpu/. The latter contains the production histories, direct checks and figure generator.
Figure 11. extended/transport41/long53/ and extended/transport41/results/delay/variance_law.csv.
Figure 12. extended/transport41/mac54/results/ (momentum, bands, and lattice Mach sweep).
Figure 13. extended/transport41/gpu52/results/ (timing, long-interval margins, and policy costs).
Table 1. base/mac54/bands.csv and science/tables/bands.csv.
Table 2. extended/transport41/results/focused/ and the analytic plug-flow calculations in extended/transport41/figures47.py.
Table 3. base/gpu52/timing.csv and science/tables/port_feasibility.csv.
Table 4. extended/transport41/govern51/results/, base/gpu52/ and science/tables/port_feasibility.csv.
Table 5. extended/transport41/govern51/results/initial_fixed.csv, initial_intervention.csv, fresh_fixed.csv and fresh_intervention.csv.
Table 6. base/control/, base/gpu52/ and science/tables/port_policy.csv contain the original rows. The validation-selected rows use method-checks/coarse_transfer.csv and revision/exploration.csv. The trust training label denotes TherMoFA. The risk-weighted score is per 32 decisions, including the delayed thermal tail.
Table 7. extended/transport41/long53/ and extended/transport41/gpu52/results/long_envelope.csv.
Table 8. revision/delay_components.csv (each rate, rotation, seed and delivery rule). Revision calculations and run commands, including the new actuator and optimizer checks, are in revision/README.txt.

The list extended/plate_inputs.txt gives the original plotting inputs relative to extended/. The three production notebooks are in base/notebooks/ and their returned result archives are in base/gpu/. The first production used an NVIDIA L4. The two subsequent runs used Tesla T4 GPUs. Numbered plates in the archived programs and nested historical run records retain their original identifiers.

New simulations
The thermal operator science/thermal.cpp compiles on demand with a C++17 compiler. It requires a writeable temporary directory. The axial velocity must be nonnegative. The higher-order scheme reconstructs upstream axial fluxes, uses centered transverse temperatures and measures the outlet consistently with the outgoing energy flux. The half-span calculation uses reflection symmetry. The velocity arrays have dimensions (3,Nz,Ny), with axial, wall-normal and spanwise velocity components. To regenerate the MAC arrays call solve(64,R) in base/solver/transport41/mac54/mac.py for R=-4 and +4 and store the cell-centered field under key u. In science/fields, half_field axes are half-span, wall-normal (solid first), streamwise. This visualization field is float32. The float64 arrays outlet_face and weights recover the outlet integral without duplicating the span.

Run from the unpacked root. To pin the numerical libraries to one CPU thread set OPENBLAS_NUM_THREADS, VECLIB_MAXIMUM_THREADS and OMP_NUM_THREADS to 1.
    python science/benchmark.py
    python science/sweep.py
    python science/rotation.py
    python science/rotation_full.py
    python science/directional.py
    python science/analysis.py
    python science/snapshot.py
    python science/ports.py
    python base/solver/prepare.py
    python science/score_ports.py
    python science/verify.py
The suffix flowA_S identifies axial and transverse rotation signs. S=0 removes transverse advection. A missing suffix denotes two negative signs. Exchanged velocities are prescribed kinematic controls for the thermal equation. Widths for changed weights and levels are connected to the central interval and use all five components. The fixed-threshold comparisons retain the original calibration. Policy scores use frozen gains, the original response bank and common disturbances.

Figures
    python plot/figures.py
With Matplotlib installed, this generates the figures for geometry, velocity exchange, reconstructed-flux fields and correction (article figures 1, 2, 3 and 8).
    python extended/transport41/figures47.py
This generates nine original plates as PDFs/PNGs under extended/transport41/release/. In original order the corresponding article figures are 4, 5, 7, 8, 6, 9, 13, 11 and 12. Article figure 8 uses the updated rendering from plot/figures.py. The visualized fields come from numerical arrays. Designs evaluated on shared response histories are distinguished from direct integrations in the text and captions.

Figure 10 and the section on heater splits and wall materials. The 210 original CPU integrations and embedded-input GPU notebook are in material-transfer/. The 378 completed Tesla T4 integrations, four further CPU integrations, verified diagnostics and current figure 10 plotting script are in transport-gpu/. From that directory follow README.md to regenerate the analysis and figure.

Verification of the directional solver and two-gain baselines. method-checks/README.md gives the commands and file definitions for the independent full-span and training calculations and the coarse-transfer paired intervals.
