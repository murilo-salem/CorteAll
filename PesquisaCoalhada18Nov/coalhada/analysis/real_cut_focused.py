"""Focused, trial-grouped tests prompted by errors in scenarios 8, 11, and 21.

All features at a reading use only the prefix ending at that reading. The final
reading supplies the provisional label, never a prediction input. Candidate
results on this already-explored workbook remain retrospective.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, QuantileRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from coalhada.analysis.real_cut_advanced import eligible_index, training_indices
from coalhada.analysis.real_cut_benchmark import FEATURES, ROOT
from coalhada.analysis.real_cut_followup import frame_for
from coalhada.analysis.real_cut_quantized import apply_grid, model_spec
from coalhada.data.real_blue import load_traces


PHASE = ("rise_t20", "rise_t50", "rise_t80", "rise_width_20_80")
INTERVAL = ("rise_last_5", "rise_previous_5", "rise_area_10")
CANDIDATES = (
    ("incumbent", "ridge", FEATURES),
    ("phase_landmarks", "ridge", FEATURES + PHASE),
    ("interval_history", "ridge", FEATURES + INTERVAL),
    ("phase_and_history", "ridge", FEATURES + PHASE + INTERVAL),
    ("absolute_loss", "quantile", FEATURES),
    ("robust_loss", "huber", FEATURES),
)


def history_features(trace: pd.DataFrame) -> pd.DataFrame:
    """Compact transition markers from observed prefixes, no endpoint access."""
    t = trace.time_min.to_numpy(dtype=float)
    y = trace.blue.to_numpy(dtype=float)
    rows = []
    for end in range(len(trace)):
        ts, values = t[: end + 1], y[: end + 1]
        baseline = float(np.median(values[:min(3, len(values))]))
        smooth = pd.Series(values).rolling(3, min_periods=1).mean().to_numpy()
        rise = max(0.0, float(smooth[-1] - baseline))
        landmarks = []
        for fraction in (0.2, 0.5, 0.8):
            if rise < 2.0:
                landmarks.append(float(ts[0]))
            else:
                hit = np.flatnonzero(smooth >= baseline + fraction * rise)
                landmarks.append(float(ts[hit[0]]) if len(hit) else float(ts[-1]))
        prev5 = float(np.interp(max(ts[0], ts[-1] - 5), ts, values))
        prev10 = float(np.interp(max(ts[0], ts[-1] - 10), ts, values))
        area_t = np.linspace(max(ts[0], ts[-1] - 10), ts[-1], 21)
        area = float(np.trapezoid(np.interp(area_t, ts, values) - baseline, area_t) / 10)
        rows.append((*landmarks, landmarks[2] - landmarks[0],
                     float(values[-1] - prev5), prev5 - prev10, area))
    return pd.DataFrame(rows, columns=PHASE + INTERVAL)


def feature_frame(trace: pd.DataFrame) -> pd.DataFrame:
    base = frame_for(trace, "interpolate_linear_0.5_nogap").reset_index(drop=True)
    return pd.concat([base, history_features(trace)], axis=1)


def fit_predict(candidate: tuple, train_ids: tuple[int, ...], test_id: int,
                traces: dict, frames: dict, horizon: float = 17.0) -> float:
    _, family, columns = candidate
    x_parts, y_parts, weights = [], [], []
    for scenario in train_ids:
        trace = traces[scenario]
        indices = training_indices(trace, model_spec(horizon))
        x_parts.append(frames[scenario].iloc[indices][list(columns)].to_numpy(dtype=float))
        y_parts.append(float(trace.time_min.iloc[-1]) - trace.time_min.iloc[indices].to_numpy(dtype=float))
        weights.extend([1 / len(indices)] * len(indices))
    x, y = np.vstack(x_parts), np.concatenate(y_parts)
    weight = np.asarray(weights) * len(train_ids)
    if family == "ridge":
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        fit_args = {"ridge__sample_weight": weight}
    elif family == "quantile":
        model = make_pipeline(StandardScaler(), QuantileRegressor(quantile=0.5, alpha=0.1, solver="highs"))
        fit_args = {"quantileregressor__sample_weight": weight}
    else:
        model = make_pipeline(StandardScaler(), HuberRegressor(alpha=1.0, epsilon=1.35, max_iter=1000))
        fit_args = {"huberregressor__sample_weight": weight}
    model.fit(x, y, **fit_args)
    index = eligible_index(traces[test_id], horizon)
    row = frames[test_id].iloc[[index]][list(columns)].to_numpy(dtype=float)
    raw = float(traces[test_id].time_min.iloc[index] + model.predict(row)[0])
    return apply_grid(raw, horizon, 0.5)


def diagnose(traces: dict, frames: dict, output: Path) -> pd.DataFrame:
    rows = []
    for scenario, trace in traces.items():
        index = eligible_index(trace, 17)
        row = {"scenario": scenario, "cut_min": float(trace.time_min.iloc[-1]),
               "last_input_min": float(trace.time_min.iloc[index]),
               "final_time_inferred": bool(trace.time_inferred.iloc[-1])}
        row.update(frames[scenario].iloc[index][list(FEATURES + PHASE + INTERVAL)].to_dict())
        rows.append(row)
    result = pd.DataFrame(rows).set_index("scenario")
    # Distances are descriptive only, scaled with all trials; not model inputs.
    z = result[list(FEATURES)].drop(columns=["time_min"])
    z = (z - z.mean()) / z.std(ddof=0).replace(0, 1)
    neighbors = []
    for scenario in result.index:
        dist = np.sqrt(((z - z.loc[scenario]) ** 2).mean(axis=1)).drop(scenario).sort_values()
        nearest = int(dist.index[0])
        neighbors.append({"scenario": scenario, "nearest_scenario": nearest,
                          "standardized_feature_distance": float(dist.iloc[0]),
                          "cut_difference_min": float(abs(result.loc[scenario, "cut_min"]
                                                          - result.loc[nearest, "cut_min"]))})
    result.to_csv(output / "real_cut_focused_diagnostics.csv")
    pd.DataFrame(neighbors).to_csv(output / "real_cut_focused_neighbors.csv", index=False)
    return result


def evaluate(traces: dict, frames: dict, output: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    ids = tuple(traces)
    outer_rows, selection_rows = [], []
    for heldout in ids:
        train = tuple(i for i in ids if i != heldout)
        scores = []
        for candidate in CANDIDATES:
            validation_rows = []
            for fold in range(3):
                validation = tuple(train[fold::3])
                inner_train = tuple(i for i in train if i not in validation)
                for scenario in validation:
                    prediction = fit_predict(candidate, inner_train, scenario, traces, frames)
                    validation_rows.append(abs(prediction - float(traces[scenario].time_min.iloc[-1])))
            scores.append(float(np.mean(validation_rows)))
        choice = int(np.argmin(scores))
        actual = float(traces[heldout].time_min.iloc[-1])
        for j, candidate in enumerate(CANDIDATES):
            prediction = fit_predict(candidate, train, heldout, traces, frames)
            outer_rows.append({"scenario": heldout, "candidate": candidate[0], "actual_cut_min": actual,
                               "alarm_min": prediction, "signed_error_min": prediction - actual,
                               "absolute_error_min": abs(prediction - actual), "inner_mae_min": scores[j],
                               "selected_by_inner_cv": j == choice})
            selection_rows.append({"outer_scenario": heldout, "candidate": candidate[0],
                                   "inner_mae_min": scores[j], "selected": j == choice})
        print(f"LOSO {len(set(row['scenario'] for row in outer_rows))}/{len(ids)}: {heldout}", flush=True)
    outer = pd.DataFrame(outer_rows)
    outer.to_csv(output / "real_cut_focused_individual.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(output / "real_cut_focused_inner.csv", index=False)
    selected = outer.loc[outer.selected_by_inner_cv].copy()
    selected.to_csv(output / "real_cut_focused_selected.csv", index=False)
    ranking = outer.groupby("candidate", as_index=False).agg(
        mae_min=("absolute_error_min", "mean"), median_min=("absolute_error_min", "median"),
        max_min=("absolute_error_min", "max"), within_1min=("absolute_error_min", lambda v: int(sum(v <= 1))))
    ranking.sort_values("mae_min").to_csv(output / "real_cut_focused_ranking.csv", index=False)
    return outer, ranking


def sensitivity(traces: dict, frames: dict, output: Path) -> pd.DataFrame:
    rows = []
    for horizon in (16.5, 17.0, 17.5):
        for candidate in CANDIDATES:
            for scenario in traces:
                train = tuple(i for i in traces if i != scenario)
                alarm = fit_predict(candidate, train, scenario, traces, frames, horizon)
                actual = float(traces[scenario].time_min.iloc[-1])
                rows.append({"horizon_min": horizon, "candidate": candidate[0], "scenario": scenario,
                             "alarm_min": alarm, "actual_cut_min": actual,
                             "absolute_error_min": abs(alarm - actual)})
    result = pd.DataFrame(rows)
    result.to_csv(output / "real_cut_focused_horizon_sensitivity.csv", index=False)
    return result


def paired_summary(outer: pd.DataFrame, output: Path) -> pd.DataFrame:
    wide = outer.pivot(index="scenario", columns="candidate", values="absolute_error_min")
    selected = outer.loc[outer.selected_by_inner_cv].set_index("scenario").absolute_error_min
    rng = np.random.default_rng(825)
    samples = rng.integers(0, len(wide), (20000, len(wide)))
    rows = []
    for name in [candidate[0] for candidate in CANDIDATES] + ["inner_selection"]:
        errors = selected.loc[wide.index].to_numpy() if name == "inner_selection" else wide[name].to_numpy()
        improvement = wide.incumbent.to_numpy() - errors
        bootstrap = improvement[samples].mean(axis=1)
        rows.append({"candidate": name, "mae_min": float(errors.mean()), "max_min": float(errors.max()),
                     "mean_improvement_vs_incumbent_min": float(improvement.mean()),
                     "improved_trials": int(sum(improvement > 0)),
                     "worsened_trials": int(sum(improvement < 0)),
                     "tied_trials": int(sum(improvement == 0)),
                     "descriptive_bootstrap_low_min": float(np.quantile(bootstrap, .025)),
                     "descriptive_bootstrap_high_min": float(np.quantile(bootstrap, .975))})
    result = pd.DataFrame(rows)
    result.to_csv(output / "real_cut_focused_paired_summary.csv", index=False)
    return result


def plot_results(outer: pd.DataFrame, output: Path) -> None:
    wide = outer.pivot(index="scenario", columns="candidate", values="absolute_error_min")
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    x = np.arange(len(wide))
    ax.plot(x, wide.incumbent, "ko-", label="Regra atual")
    for name in wide.columns:
        if name != "incumbent":
            ax.plot(x, wide[name], ".-", alpha=0.65, label=name)
    ax.axhline(1, color="gray", linestyle="--", linewidth=1)
    ax.set_xticks(x, wide.index)
    ax.set(xlabel="Ensaio", ylabel="Erro absoluto (min)", title="Hipóteses focadas: erros LOSO")
    ax.legend(ncol=3, fontsize=8)
    fig.savefig(output / "real_cut_focused_errors.png", dpi=160)
    plt.close(fig)


def plot_difficult_cases(traces: dict, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for scenario, color in ((8, "tab:purple"), (11, "tab:pink"), (21, "tab:cyan")):
        trace = traces[scenario]
        t = trace.time_min.to_numpy(dtype=float)
        y = trace.blue.to_numpy(dtype=float) - float(np.median(trace.blue.iloc[:3]))
        observed = t < 17
        ax.plot(t[observed], y[observed], "o-", color=color, markersize=3,
                label=f"Ensaio {scenario}: disponível aos 17 min")
        ax.plot(t[~observed], y[~observed], "--", color=color, alpha=0.45)
        ax.plot(t[-1], y[-1], "x", color=color, markersize=9, mew=2)
    ax.axvline(17, color="black", linestyle=":", label="Compromisso aos 17 min")
    ax.set(xlabel="Tempo desde o início (min)", ylabel="Blue menos nível inicial",
           title="Casos difíceis: prefixos disponíveis e trechos futuros (tracejados)")
    ax.legend(fontsize=8)
    fig.savefig(output / "real_cut_focused_difficult_cases.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=ROOT / "TestesReais09Setembro.xlsx")
    parser.add_argument("--output", type=Path, default=ROOT / "coalhada" / "output")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    traces, _ = load_traces(args.workbook)
    frames = {scenario: feature_frame(trace) for scenario, trace in traces.items()}
    diagnostics = diagnose(traces, frames, args.output)
    outer, ranking = evaluate(traces, frames, args.output)
    paired = paired_summary(outer, args.output)
    sensitivity_result = sensitivity(traces, frames, args.output)
    plot_results(outer, args.output)
    plot_difficult_cases(traces, args.output)
    print(diagnostics.loc[[8, 11, 21], ["cut_min", "final_time_inferred", *PHASE, *INTERVAL]].round(2))
    print(ranking.sort_values("mae_min").to_string(index=False))
    print(paired.to_string(index=False))
    print(sensitivity_result.groupby(["candidate", "horizon_min"]).absolute_error_min.mean().unstack().round(3))


if __name__ == "__main__":
    main()
