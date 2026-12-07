# Figure 11c, from outlet histories to a peak excursion

The finite-resistance case in this panel has a smaller positive peak and a larger negative peak. To identify which peak determines the maximum excursion, retain the sign of the outlet signal until after locating the maximum of its magnitude.

Run the following lines from the repository root. Time is scaled by the reference transit time and the two signals have the same normalization. The two arrays come from separate fine-grid direct integrations of the selected case.

```python
import numpy as np

with np.load("data/pulsating-contact/analysis/posthoc_fine.npz") as histories:
    perfect = histories["rc0"]
    resistive = histories["rc025"]

for label, signal in [("perfect contact", perfect), ("finite resistance", resistive)]:
    print(label, "minimum", signal.min(), "maximum", signal.max())

change = 100 * (np.max(np.abs(resistive)) / np.max(np.abs(perfect)) - 1)
print(f"Change in maximum excursion: {change:+.4f}%")
```

The maximum absolute excursion increases by 1.4457%. This fine-grid calculation follows up the single increase among 4,608 matched comparisons on the main grid. To inspect how those 4,608 pairs were constructed, see the `pulsating_contact` function in [the numerical checks](../reproduction/checks.py). To regenerate all four panels, run `python reproduce.py figure 11`.
