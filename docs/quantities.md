# Data dictionary

All reported observations are numerical. The reference mixed-outlet signal is the discharge-weighted fluid temperature perturbation divided by the steady reference temperature rise. Signed histories determine which extremum sets the maximum magnitude.

| Field or symbol | Meaning |
|---|---|
| A, width, W/H | Duct width divided by fluid height. In the width-transfer scores, the categorical panel label A/B separately identifies the original and replication tests. |
| L/H, depth or b_s | Duct length divided by fluid height, and solid wall thickness divided by fluid height. Historical column names are retained. |
| R or rotation, Re or Re0, Pr | Signed rotation parameter, Reynolds number based on the nonrotating reference speed, and fluid Prandtl number. |
| c, capacity, K or k, rc or resistance | Solid-to-fluid volumetric heat-capacity ratio, solid-to-fluid conductivity ratio and dimensionless contact resistance. The resistance is dimensional resistance times fluid conductivity divided by fluid height. |
| t, lag, period | Time since the first switch, reversal interval and forcing period. Thermal time units are t₀ = L/U₀. The momentum programs also use H/U₀ internally. |
| phase | For the periodic result tables, integer start index 0–15. Divide by 16 to express the start in cycles. For the steady or anchor subsets, refer to the corresponding study protocol. |
| Y, y, g, steps | Signed dimensionless outlet perturbation or response arrays. In the pressure-harmonic and pulsating-contact studies raw phase files row 0 of y is the step. Rows 1–9 are pulses in interval order 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1, 1.25, 1.5. Each row samples time at t₀/64. the pressure-harmonic study has 193 samples through 3t₀ and the pulsating-contact study has 385 through 6t₀. sinusoidal flow uses its own per-flow schema. |
| P, peak, direct, predicted | Maximum absolute outlet excursion, computed over the declared observation window. Signed values at the peak retain their lobe sign in columns such as direct_value and pred_value. |
| optimal or best, selected or chosen, loss or regret | Inspect headings within a campaign. In the sinusoidal-flow choice tables, optimal/chosen are intervals and best/attained are amplitudes. In pulsating-contact choice tables, best and selected are intervals. Loss is the relative shortfall in attained excursion, zero for an optimal choice. |
| I, interaction | Periodic resistance-induced change in P minus the matched steady change, divided by the steady perfect-contact P. Fig. 11(a) plots 100I. Retained fractions divide each amplitude by its own perfect-contact amplitude. |
| MAPE or mean_are, bias | Mean absolute relative amplitude error and signed mean relative error. In the pressure-harmonic study, peak_mean, regret_max and bias and in the pulsating-contact study, mean_are/loss are fractions. Multiply by 100 for percent. Curated tables may already report percent, as stated in their headings or protocol. |
| grid, model, steady, anchor | Compare the same physical case, start, interval and reference grid. gpu32/gpu48 identify the direct thermal resolution. Anchors repeat earlier settings as consistency checks. Models, candidate intervals and repeated grids share physical histories. |
| NA, blank, NaN, inf | A calculation outside the refined subset, an inapplicable comparison, or an unbounded interval endpoint, as specified by the table. Preserve missing and infinite values when filtering. |

CSV files have headers. NPZ files contain named numerical arrays and can be opened with NumPy. For stationary temperatures and velocities, axis order follows the corresponding solver: the general grid labels and the half-span fields are described in provenance/notes/stationary-records/README.TXT. the pressure-harmonic and pulsating-contact studies layout examples are in array-examples.csv. Heater commands scale the imposed wall heat flux by its reference value q₀. The outlet signal Y is the flow-weighted temperature change divided by ΔT₀ = q₀ L / [(ρcₚ)f H U₀]. csv-schemas.csv lists the column sequence for loose tables and CSV members of archived returns and inputs.

Parameter matrices, protocols, prediction locks and time samples define the reproducible cases. CPU implementation checks and different grids serve different purposes. In particular, posthoc_fine.npz is a separate refinement of the one resistance counterexample identified on the 32-cell grid.
