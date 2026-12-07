# Heater placement and wall properties in the rotating duct

This directory contains the original Tesla T4 return, the analysis used in Appendix E and Fig. 13, and four independent CPU integrations. The returned ZIP has SHA-256 282120213c48a77d1adfae4c87ea785c620e7493379e9f2c6a640d278075e971. The exact notebook and its embedded C++/CUDA inputs are in ../material-transfer/. The arithmetic in the analysis uses the recorded float64 histories. Time is normalized by the reference duct transit time.

The returned ZIP contains study.json, the periodic progress checkpoint, four CSV tables, and 366 step records under results/. Of these, 360 span two thermal grids at 180 unique combinations of rotation, heater split, conductivity and heat capacity. Six use the smaller time step. Twelve independently forced reversal histories are stored in six of the step files. The total is 378 integrations. study.json records the finalized counts. The progress checkpoint is written at intervals and predates the final files.

To reproduce the analysis, start in this directory after extracting the outer numerical archive. Python 3, NumPy, SciPy and Matplotlib provide the analysis and plotting environment. The independent CPU solver needs a C++17 compiler.

    python -m zipfile -e PRFluids_Transport_GPU_Results.zip returned
    python analyze.py ../material-transfer/PRFluids_Transport_Generalization_GPU.ipynb returned analysis ../material-transfer
    python extended_checks.py ../material-transfer returned cpu
    python figure.py returned analysis ../material-transfer Figure13.pdf

extended_checks.py reuses existing NPZs. Supply a fresh output directory in place of cpu to rerun the four integrations from scratch. Two runs extend to 12 transit times. The other two independently drive a reversal at a lag predicted solely from endpoint-material histories. Selection is described in Appendix E. cpu/checks.csv compares them against their GPU target histories.

analysis/regimes.csv gives the fixed-level classification per finest-grid flow. analysis/curvature.csv contains seven relative levels on each of those 180 histories. A blank or infinite edge in the originating width table denotes the unbounded side. abs_error in curvature.csv is a percentage. analysis/transfer_bias.csv contains both the endpoint-peak interpolation and the waveform-based forecast for each withheld target. Its deficit columns are in temperature units. audit.json reports checks on table values rederived from the frozen production analysis, waveform schemas, independent union-of-knots calculations at finite band edges, and the large-lag test. The seven levels on a given history share the same numerical solution.
