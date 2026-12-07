"""Recompute article-level comparisons using the deposited tables and fine-grid outlet histories."""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"


def verify(condition, report):
    if not condition:
        raise ValueError("Numerical comparison failed: " + report)
    print(report)


def stationary_classifications():
    cases = pd.read_csv(DATA / "stationary-matrix/classifications.csv")
    previous = None
    for cells in (128, 192):
        grid = cases[(cases.nx == cells) & (cases["sub"] == 2)].set_index(["R", "c", "k", "split"]).sort_index()
        classes = pd.Series(np.where(grid.peak <= .23, 0, np.where(grid.single_peak <= .23, 1, 2)), index=grid.index)
        counts = classes.value_counts().sort_index().tolist()
        verify(grid.index.is_unique and counts == [97, 75, 8],
               f"Stationary transport, {cells} axial cells: {counts} below, bounded and persistent.")
        if previous is not None:
            verify(classes.equals(previous), "The two finest grids agree on all 180 classifications.")
        previous = classes


def width_and_wall_predictions():
    widths = pd.read_csv(DATA / "duct-width/results/scores.csv")
    for label, expected_count, expected_error in [("A", 5, .0041), ("B", 3, .0054)]:
        group = widths[widths.panel == label]
        correct = (group.secondary * group.observed > 0).sum()
        error = (group.secondary - group.observed).abs().mean()
        verify(len(group) == correct == expected_count and abs(error - expected_error) < .00005,
               f"Duct widths, set {label}: {correct}/{len(group)} peak orders, mean gap error {error:.6f} transit times.")
    walls = pd.read_csv(DATA / "stationary-contact/results/challenge/scores.csv")
    finite = walls[walls.rc > 0]
    for model, name, published in [("P_coupled", "Modal projection", .67), ("P_lowpass", "First-order filter", 8.77)]:
        error = 100 * (finite[model] / finite.P_medium - 1).abs().mean()
        verify(len(finite) == 8 and abs(error - published) < .005, f"{name}: {error:.5f}% mean absolute amplitude error.")


def periodic_predictions():
    choices = pd.read_csv(DATA / "sinusoidal-flow/analysis/derived/choices.csv")
    direct = choices[(choices.grid == "gpu48") & (choices.model == "phase")]
    correct = (direct.chosen == direct.optimal).sum()
    verify((correct, len(direct)) == (126, 128), f"Sinusoidal flow: {correct}/{len(direct)} optimal intervals.")
    peaks = pd.read_csv(DATA / "pressure-harmonics/analysis/derived/peak_age.csv")
    grid = peaks[peaks.grid == "gpu32"]
    predicted, observed = grid.pred_value.abs(), grid.direct_value.abs()
    positives, flagged = observed > .23, predicted > .23
    counts = (len(grid), positives.sum(), (flagged & ~positives).sum(), (~flagged & positives).sum(), (predicted > observed).sum())
    verify(counts == (9216, 386, 23, 0, 8875),
           f"Pressure harmonics: {counts[0]} pulses, {counts[1]} exceedances, {counts[2]} false positives, {counts[3]} misses, {counts[4]} overestimates.")
    summary = pd.read_csv(DATA / "pressure-harmonics/analysis/derived/summary.csv")
    pooled = summary[(summary.grid == "gpu32") & (summary.selection == "all") & summary.waveform.isna() & summary.case.isna()]
    matches = dict(zip(pooled.model, pooled.hits))
    verify(matches == {"phase": 986, "discharge": 980, "shift": 379, "mean": 140}, f"Table 2, exact interval choices out of 1,024: {matches}.")


def pulsating_contact():
    pulses = pd.read_csv(DATA / "pulsating-contact/analysis/derived/pulses.csv")
    group = pulses[(pulses.grid == "gpu32") & ~pulses.steady & ~pulses.anchor & (pulses.model == "material_phase")]
    pairing = ["width", "period", "rotation", "capacity", "phase", "lag"]
    matched = group[group.resistance > 0].merge(group[group.resistance == 0][pairing + ["direct"]],
                                              on=pairing, suffixes=("", "_perfect"), validate="many_to_one")
    increases = (matched.direct > matched.direct_perfect).sum()
    verify((len(matched), increases) == (4608, 1), f"Pulsating contact: {increases} excursion increase in {len(matched)} matched comparisons.")
    with np.load(DATA / "pulsating-contact/analysis/posthoc_fine.npz", allow_pickle=False) as reference:
        change = 100 * (np.abs(reference["rc025"]).max() / np.abs(reference["rc0"]).max() - 1)
    verify(abs(change - 1.45) < .005, f"Separately refined case: {change:+.4f}% excursion change.")


def run():
    stationary_classifications()
    width_and_wall_predictions()
    periodic_predictions()
    pulsating_contact()
