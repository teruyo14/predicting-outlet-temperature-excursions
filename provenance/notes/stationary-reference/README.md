# Numerical data for “Timing and control of outlet-temperature excursions in a rotating duct”

Nozomu Fujisawa and Masaaki Kondo. All temperatures use the reference bulk rise. All times in the analysis tables use the nonrotating transit time. Grid triplets count fluid cells in the order streamwise, spanwise, wall-normal. The two solid layers are additional.

## Read or verify a result

Run the following from the unpacked directory with Python 3 and NumPy.

    python verify.py

The script reads the two finest single-step histories, constructs the five-component command, checks the independent direct traces, and finds the reversal intervals and the time above the specified magnitude using the piecewise-linear records. It also measures flux below the local level from the outlet fields, checks the actuator sweep, counts the corrected cases, and exercises the frozen controller. It prints the corresponding values.

| Manuscript item | File or directory |
|---|---|
| Fig. 1, signed history, two finest grids and direct commands | gpu/PRFluids_LongInterval_GPU_results.zip |
| Fig. 2, spatial fields, excursion durations and actuator kernels | Same GPU archive and long53/{frames,duration,moments,grids,field_mesh,traces}.csv |
| Fig. 3, Table I, matched velocity and thermal comparisons | mac54/{momentum,momentum_refinement,mach,bands,thermal_timestep}.csv and mac54/histories/ |
| Fig. 4, direct three-dimensional corrections and interval scan | correction/direct_volume.npz and correction/timing.csv |
| Fine-grid upstream/downstream interventions and minimum warning | gpu52/timing.csv and gpu52/ports.csv |
| Table II, six- and eight-flow columns | control/{comparison,fresh_comparison}.csv |
| Table II, fine-grid scores and paired trajectory data | gpu52/risk_summary.csv and gpu52/risk_paired.npz |
| Matched MAC/D3Q27 feedback | mac54/{policy,policy_intervals}.csv and mac54/policy_paired.npz |
| Delayed actuation and closing the command queue | long53/actuator_policies.csv and long53/queue.csv |
| Response bank, frozen coefficients and training rule | control/{bank.npz,weights.json,thermofa.py} |

In the policy data the label “trust” denotes TherMoFA, “bank” denotes updated model weights with unit gains, and “equal” denotes equal model weights with unit gains. The lower-case labels “ppo” and “grpo” select the matched two-gain comparisons. The primary paired risk array has axes for method, seed, grid, rotation, disturbance rate, episode and outcome. Each NPZ file also stores the labels. In the GPU field archives, “tilt” is the single step and “remote” is the long-interval composite command. Temperature fields use the ordering x, z, wall-normal cell. The first two wall-normal cells are solid. Flux weights sum to one with zero weight in the solid.

## Recreate the figures and computations

With NumPy and Matplotlib installed, run the following command to write the four graphs to the figures directory. The field panels use cell values, with volume averaging only in the display noted in the figure caption.

    python plots/render.py

Three original production notebooks and their returned results are included under notebooks and gpu. The A100 label in the first notebook and returned filename designates the intended hardware. The first production ran on an L4. The two subsequent thermal runs used Tesla T4 hardware.

For the independent MAC calculation, run the following command to populate the solver tree with the shared files and check its original digests. Then follow solver/transport41/mac54/README.md. A full CPU solve also requires SciPy, BLAS, and a C++17 compiler.

    python solver/prepare.py

The supplied control/bank.npz contains the normalized seven-model impulse bank and its rotation/capacity labels. To reproduce an individual control decision, instantiate Controller from control/thermofa.py using the impulse array and one pair of gains from weights.json. Supply the current load and the noisy outlet divided by 0.15 to step(). Reset between episodes. Training optimizers in the solver tree use the same two transport features.

SHA256SUMS.txt at the package root records the delivered files. Running the checks and regenerating figures may create additional files after extraction.
