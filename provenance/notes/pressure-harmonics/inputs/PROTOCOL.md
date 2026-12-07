# Predicting reversal intervals under two-harmonic pressure forcing

The test asks whether a 32-mode forecast obtained before computing outlet temperatures can identify the interval of greatest absolute outlet excursion at new Reynolds numbers and duct widths. The 64 flow conditions are distinct from the earlier sinusoidal test. The mode count, forecast mesh, observation window, candidate intervals and scoring denominators were fixed before the reference temperature integrations. There was no independent timestamping service.

## Flow and heating

The full factorial design combines width-to-height ratios 2 and 4, periods of 1 and 2 reference transit times, reference Reynolds numbers 9 and 15, fundamental amplitudes 0.20 and 0.45, second-to-first harmonic amplitude ratios 0 and 0.35, and signed rotations −4 and +4. The normalized pressure gradient is 1 + a[cos θ + b cos(2θ + π/3)], with θ = 2πt/T. Phase zero is the fundamental maximum. The composite maximum may occur at a different phase. Length/height is 20, Pr = 12, wall thickness/height is 0.2, conductivity ratio is 20, capacity ratio is 0.8, and contact resistance is 0.10. The opposed ramp heater has unit RMS. Temperature is passive in the fully developed periodic laminar flow.

## Direct calculations

For each of 16 starting phases, the direct solver integrates one step and nine rectangular commands. Reversal intervals are 0.25, 0.375, 0.50, 0.625, 0.75, 0.875, 1, 1.25 and 1.5 transit times. Each record contains 193 samples at 1/64 transit-time spacing through time 3.

| Grid | Flow fields | Cells across fluid / along duct / across wall | Momentum steps per period | Thermal time step | Histories |
|---|---:|---|---:|---:|---:|
| Main | 64 | 32 / 160 / 8 | 128 | 1/384 | 10,240 |
| Fine | 16 | 48 / 240 / 12 | 192 | 1/512 | 2,560 |

For the fine grid, index the low and high levels of each factor by 0 and 1. The amplitude index equals width XOR period, and the harmonic index equals period XOR Reynolds number. Both rotations enter each selected setting. Mesh comparisons use the same 16 flows. The total of 12,800 comprises 1,280 steps and 11,520 independently reversed commands, excluding forecasts, implementation checks and retries.

## Forecasts and evaluation

The phase-specific model uses 16 fluid cells across the height, 32 modes, 72 axial cells and a thermal time step of 1/1024. Step responses at the onset and reversal phases determine the rectangular response. The comparison models use discharge-scaled cycle-mean velocity profiles, a translated initial-phase step, or a translated phase-averaged step. Ties select the first sample and shortest interval. Rankings use directly imposed pulses. Reconstructed direct pulses test superposition.

The main comparison comprises 1,024 rankings of nine intervals. The four quarter-cycle phases give a secondary set of 256 rankings, and the fine-grid set contains 256 rankings. Outcomes include exact interval matches, mean and maximum relative loss (1 − selected/direct optimum), fraction within 1%, absolute relative peak error (mean, 95th percentile and maximum), signed bias and maximum waveform error divided by the direct peak. Additional records report the first negative step minimum by rotation, peak sign and timing within one sample, and selection loss after a phase shift of ±1/16 cycle. Missing interior negative minima are reported with their denominators. Summaries are provided by flow and waveform. The results concern this finite window and nine intervals. The phases within a flow are correlated.

Numerical checks cover record identity, shape, finite values, pulse superposition (tolerance 3e−9), and four native CPU comparisons (tolerance 3e−8). The latter use the first and last fine-subset flows, both meshes, phase 3/16 and reversal interval 0.75. Forecast performance has no stopping rule.
