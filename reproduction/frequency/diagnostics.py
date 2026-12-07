"""Secondary analyses of the short-period experiment, using the frozen forecasts and measured outlet histories."""
from pathlib import Path
import numpy as np
import pandas as pd


def table(scores):
    choices = pd.read_csv(scores / "intervals.csv")
    flows = pd.read_csv(scores / "flows.csv")
    keys = ["grid", "method"]
    counts = choices.groupby(keys).agg(starts=("phase", "size"), exact=("exact", "sum"),
                                       within_one_percent=("within_one_percent", "sum"))
    rates = flows.groupby(keys).agg(mean_loss_percent=("mean_regret", "mean"),
                                    worst_loss_percent=("worst_regret", "max"),
                                    amplitude_mape_percent=("amplitude_mape", "mean"))
    rates[["mean_loss_percent", "worst_loss_percent"]] *= 100
    return counts.join(rates).reset_index()


def diagnostics(scores):
    flows = pd.read_csv(scores / "flows.csv")
    pulses = pd.read_csv(scores / "pulses.csv")
    choices = pd.read_csv(scores / "intervals.csv")
    table(scores).to_csv(scores / "model_summary.csv", index=False)

    # The common bias across intervals does not affect which interval is selected.
    keys = ["grid", "method", "case", "phase"]
    pulses["error"] = pulses.forecast - pulses.direct
    by_start = pulses.groupby(keys)
    scale = by_start.direct.transform("max")
    pulses["centered_error_percent"] = 100 * (pulses.error - by_start.error.transform("mean")).abs() / scale
    error_range = (by_start.error.max() - by_start.error.min()) / by_start.direct.max()
    paired = choices.set_index(keys).join(error_range.rename("error_range"))
    assert np.all(paired.regret <= paired.error_range + 2e-11)
    timing = pulses.groupby(["grid", "method"]).agg(
        mean_centered_error_percent=("centered_error_percent", "mean"), sign_errors=("sign_change", "sum"),
        time_errors_over_one_sample=("peak_time_error", lambda x: (x.abs() > 1/128).sum()),
        worst_time_error=("peak_time_error", lambda x: x.abs().max()),
        largest_direct_peak=("direct", "max"), largest_predicted_peak=("forecast", "max"))
    timing.to_csv(scores / "timing_and_contrasts.csv")

    # At a fixed physical lag the comparison across frequencies shares its heater command.
    group = ["grid", "method", "case"]
    fixed = pulses[pulses.interval == .75].copy()
    fixed["ape_percent"] = 100 * (fixed.forecast / fixed.direct - 1).abs()
    metrics = fixed.groupby(group).agg(ape_percent=("ape_percent","mean"),
        excursion_half_range=("direct",lambda x:(x.max()-x.min())/(2*x.mean())))
    metrics = metrics.join(flows.set_index(group)[["frequency","harmonic","max_normalized_profile_change",
                                                   "relative_discharge_half_range"]])
    metrics.reset_index().to_csv(scores / "common_interval.csv", index=False)

    # Compare the same reference choices at both meshes, keeping their pairing by flow and phase.
    base = choices[choices.method == "phase32"]
    matched = base.pivot(index=["case", "phase"], columns="grid", values="best").dropna()
    direct = pulses[(pulses.grid == 48) & (pulses.method == "phase32")].set_index(["case","phase","interval"]).direct
    matched["fine_loss_of_coarse_choice"] = [
        1 - direct.loc[(case, phase, row[32])] / direct.loc[(case, phase, row[48])]
        for (case, phase), row in matched.iterrows()]
    matched.columns = ["coarse_choice","fine_choice","fine_loss_of_coarse_choice"]
    matched.to_csv(scores / "mesh_choices.csv")


def phase_modulation(directory, scores, forecasts):
    """Separate the forcing period from the phase shift at reversal using integer-cycle pulses."""
    import json
    design = json.loads((forecasts / "predictions.json").read_text())
    rows = []
    for flow in design:
        key, frequency = flow["key"], flow["frequency"]
        for grid in ([32, 48] if flow["fine"] else [32]):
            steps = []
            for phase in range(16):
                with np.load(directory / f"h{grid}" / key / f"phase{phase:02d}.npz") as record:
                    steps.append(record["y"][0])
            steps = np.stack(steps)
            for label, lag in (("single step", 0), ("phase-matched pulse", .5), ("phase-matched pulse", 1.)):
                waves = steps.copy()
                if lag:
                    assert (frequency * lag).is_integer()
                    offset = round(128 * lag)
                    waves[:, offset:] -= steps[:, :-offset]
                magnitudes = np.abs(waves).max(axis=1)
                rows.append(dict(case=key, grid=grid, frequency=frequency, harmonic=flow["harmonic"],
                                 command=label, interval=lag, half_range_percent=50*np.ptp(magnitudes)/magnitudes.mean()))
    pd.DataFrame(rows).to_csv(scores / "phase_modulation.csv", index=False)
