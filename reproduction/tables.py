"""Build the article tables using the same grid, phase, model and threshold as their captions."""
import json
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
MODELS = {"phase": "Phase-specific", "discharge": "Discharge-scaled",
          "shift": "Translated initial step", "mean": "Phase-averaged"}


def load(name):
    return pd.read_csv(DATA / name)


def study_conditions():
    return load("study-conditions.csv")


def pressure_harmonics():
    table = load("pressure-harmonics/analysis/derived/summary.csv")
    pooled = table[(table.grid == "gpu32") & (table.selection == "all") & table.case.isna() & table.waveform.isna()].set_index("model")
    return pd.DataFrame([{"forecast": name, "choices": int(pooled.loc[key, "hits"]),
                          "peak_error_percent": 100 * pooled.loc[key, "peak_mean"],
                          "worst_loss_percent": 100 * pooled.loc[key, "regret_max"]} for key, name in MODELS.items()])


def explicit_grids():
    lower = load("stationary-reference/mesh-comparison/long_band.csv")
    lower = lower[lower.case.str.endswith("_R-4_C0.3_tilt_-1")].copy()
    lower["grid"] = lower.case.str.split("_").str[0]
    upper = load("stationary-reference/long-interval/grids.csv")
    cols = ["grid", "step_peak", "central_magnitude", "margin", "left", "right"]
    return pd.concat([lower.rename(columns={"peak": "step_peak", "actual": "central_magnitude"})[cols],
                      upper.rename(columns={"p": "step_peak", "peak": "central_magnitude"})[cols]], ignore_index=True)


def axial_conduction():
    paired = load("axial-wall-conduction/results/scores.csv")
    ranks = load("axial-wall-conduction/extension/results/scores.csv")
    rows = []
    for label, data, actual, pred, lag_error in [
        ("I, rank 32, conduction off", paired, "P_ref", "off", "off_lag_error"),
        ("I, rank 32, conduction on", paired, "P_ref", "on", "on_lag_error"),
        ("II, rank 32, conduction on", ranks, "P", "rank32", "lagerror32"),
        ("II, rank 64, conduction on", ranks, "P", "rank64", "lagerror64"),
    ]:
        reference_high, predicted_high = data[actual] > .23, data[pred] > .23
        rows.append({"test_and_model": label, "peak_error_percent": 100 * (data[pred] / data[actual] - 1).abs().mean(),
                     "mean_absolute_interval_error": data[lag_error].abs().mean(),
                     "false_positives": (~reference_high & predicted_high).sum(), "false_negatives": (reference_high & ~predicted_high).sum()})
    return pd.DataFrame(rows)


def sinusoidal():
    records = json.loads((DATA / "sinusoidal-flow/analysis/derived/summary.json").read_bytes())["gpu48_all"]
    return pd.DataFrame([{"forecast": name, "choices": records[key]["correct"],
                          "peak_error_percent": 100 * records[key]["peakmean"],
                          "worst_loss_percent": 100 * records[key]["regretmax"]} for key, name in MODELS.items()])


def pulsating_contact():
    choices = load("pulsating-contact/analysis/derived/choices.csv")
    finite = choices[(choices.grid == "gpu48") & ~choices.steady & ~choices.anchor & (choices.resistance > 0)]
    models = {"material_phase": "Wall and both phases", "perfect_contact": "Perfect contact, both phases",
              "initial_phase": "Wall and initial phase only", "steady": "Wall and steady flow"}
    rows = []
    for key, group in finite.groupby("model", sort=False):
        rows.append({"model": models[key], "exact": group.exact.sum(), "within_one_percent": (group.loss <= .01).sum(),
                     "peak_error_percent": 100 * group.mean_are.mean(), "worst_loss_percent": 100 * group.loss.max()})
    return pd.DataFrame(rows)


from .additional.summary import four_grids
from .frequency.diagnostics import table as short_period_table


TABLES = {"1": study_conditions, "2": pressure_harmonics, "S1": explicit_grids,
          "S2": axial_conduction, "S3": sinusoidal, "S4": pulsating_contact, "S5": four_grids,
          "S6": lambda: short_period_table(DATA / "short-period-pulsation/scores")}


def export(label, dest):
    if label not in TABLES and label != "all":
        raise ValueError("Choose table 1, 2, S1–S6, or all.")
    dest.mkdir(exist_ok=True, parents=True)
    for key in TABLES if label == "all" else [label]:
        path = dest / f"Table_{key}.csv"
        TABLES[key]().to_csv(path, index=False)
        print(path)
