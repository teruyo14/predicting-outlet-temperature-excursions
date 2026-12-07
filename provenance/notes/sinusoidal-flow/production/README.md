# Pulsating rotating duct — revision 72
The immutable primary protocol is in protocol.md. Time is in reference transit times; phase is a fraction of the pressure cycle. In arrays the phase index ranges from 0 to 15. The full archive contains the raw computed velocity orbits, signed outlet step and command traces, reduced forecasts, and case-wise scores. The figure is generated from those files. GPU results for the full refinement panel are produced when the notebook runs on a CUDA runtime with its companion R72_Colab_Inputs.zip.

## Replay the reported CPU results
Python 3.11, NumPy, SciPy, Matplotlib, a C++17 compiler and one BLAS thread per process were used. The scripts resolve paths from their own locations. From the experiment directory:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python code/score.py
python code/phase_resolution.py
python code/first_arrival.py
python code/gpu.py
```

The first two commands re-score without refitting. The third re-scores single-step peak timing and re-applies one selected fine-grid input on each grid. The last command runs the five CUDA kernel bodies in host replay mode against the separate native C++ solver. For all individually selected fine-grid command traces use code/ties.py and code/close_peaks.py. The 32- and 48-cell directory labels gpu32 and gpu48 specify the mesh; the small number of such histories under results/ties were computed on CPU. The coarse and medium directories contain 16 steps for every flow, with 4 independently applied returns per flow on medium.

For independent reproduction in a new directory, copy code/ and protocol.md, create results/, then run orbit.py, predict.py, discharge.py, reference.py, score.py, phase_resolution.py, ties.py, close_peaks.py and first_arrival.py in that order. predict.py requires a fresh results directory without a pre-existing lock or reference. CPU reruns on other hardware may use different floating-point libraries or compressed file metadata and need not recreate the original archive hashes. Use the distributed, verified locks for confirmation. To regenerate the figure run python code/plot_phase.py with Matplotlib installed (the script also writes a preview in ../build).

## Arrays and metrics
- results/orbits contain u at cell centres and v,w on transverse faces at each momentum phase. Metadata contain cycle convergence and discrete divergence.
- results/prediction contains steps[16,193] and phase/shift/mean[16,9,193]. results/discharge contains the fixed normalized profile comparison. All use the same heater and observation window.
- results/reference contains steps, starts, returns, and the primary forecast digest. A pulse is composed from appropriate step phases. The independent return records use the actual rectangular command. Each physical trajectory runs from zero thermal perturbation.
- results/scores/medium reports the four designated onset phases. medium_all uses all 16 phase records; the cases are correlated. Regret is the loss in achieved excursion relative to the best member of the nine-interval menu. The relative waveform error is the supremum over time divided by that record's directly calculated peak magnitude.
- results/scores/first_arrival and sensitivity distinguish first step minima, absolute pulse peaks and the effect of a one-phase-bin error. The first trough criterion is the earliest sampled interior negative local minimum. These are secondary analyses of frozen forecasts.
- results/ties contains 20 independently integrated histories, 10 on each finer grid. They target the near ties, missed intervals and peak timing exceptions selected after scoring.
- The switch-off lag in a stored step check is 4, beyond the observation horizon of 3. Scientific time comparisons use the common 1/64 sampling interval.
- code/run_colab.py builds 512 actual thermal histories over two finer grids. Select R72_Colab_Inputs.zip at the first run. The notebook caches the verified archive on Drive and includes extraction, forecast verification, coarse CPU/GPU parity check, fine-grid native cross-checks, result validation, Drive checkpoints and final ZIP.
