Review calculations. Run the commands below from the extracted numerical archive root.
The first four scripts accept the archive root and output directory as arguments.
    python revision/delay_audit.py . revision
    python revision/checks.py . revision
    python revision/rise_test.py . revision
    python revision/exploration.py . revision
    python revision/paired.py . revision
    python revision/verify_revision.py
Use Python with NumPy and SciPy and a C++17 compiler. For matching one-thread runs set OPENBLAS_NUM_THREADS, VECLIB_MAXIMUM_THREADS and OMP_NUM_THREADS to 1. The rise test reuses its archived step histories; to recalculate them from zero, use a fresh output directory. The original data ZIPs are under base/gpu/. The two new step histories have 3201 outlet samples and use 6400 factored thermal updates each. Four load rotations share the same disturbances within each rate. Simulator calls and independent histories are distinct counts. The 102400 delay evaluations use 1280 distinct disturbance/noise histories, reused across protocols, gains, and rotations. The 245760 new training trajectories for smaller policy-gradient noise are counted separately from validation and transfer evaluations. The 0.20 training checkpoints are reused. The policy-gradient hyperparameter selection only reads original validation scores. The original holdout was already known during this revision. The new independent delay histories have not been used for training.
