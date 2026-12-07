# Numerical operator checks

Requires Python 3 and NumPy. Run the commands inside the extracted directory.

```sh
python contact_modes.py recomputed_modes.csv
python audit.py Rotating_Duct_R74_GPU_Results.zip R74_Colab_Inputs.zip recomputed_audit.json
```

The CSV gives the analytic and finite-volume decay rates of the first three nonconstant insulated two-layer modes. Each resolution has four resistances and the zero-mode residual. The JSON contains direct pulse rankings on both thermal grids, the sole changed optimum with all nine peak values, the harmonic transfer loss, exact lobe-vertex maxima and the discrete transverse matrix check. For the matrix check, the last decimals may depend on the BLAS implementation. Relative matrix residuals below 1e-12 reproduce the conclusion.

The two enclosed input ZIPs contain the original 12,800 GPU histories and the archived predictions. The scripts read the compressed records directly. Expected results are in contact_modes.csv and audit.json.
