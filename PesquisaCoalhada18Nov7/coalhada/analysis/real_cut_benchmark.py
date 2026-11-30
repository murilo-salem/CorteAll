"""Benchmark single, causal cut alarms against the last recorded Blue reading.

Run: python -m coalhada.analysis.real_cut_benchmark
The nested leave-one-trial-out score evaluates model selection, not a forecast
chosen retrospectively at a known distance from the end of a trial.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from coalhada.data.real_blue import load_traces


ROOT = Path(__file__).resolve().parents[2]
WINDOWS = (3, 5, 7)
FEATURES = (
    "time_min", "delta_blue", "smooth_delta", "recent_slope", "max_slope",
    "peak_time", "running_rise", "time_since_peak", "recent_variability",
)
SHAPE_POINTS = 12


def candidates() -> list[dict]:
    """A prespecified, bounded search over timing rules and model families."""
    items = [
        {"name": "clock_median", "family": "clock", "statistic": "median"},
        {"name": "clock_mean", "family": "clock", "statistic": "mean"},
    ]
    for window in WINDOWS:
        for threshold in (3.0, 5.0):
            items.append({"name": f"onset_w{window}_d{threshold:g}", "family": "onset", "window": window, "threshold": threshold})
        for fraction in (0.4, 0.6):
            items.append({"name": f"peak_w{window}_f{fraction:g}", "family": "peak", "window": window, "fraction": fraction})
        for slope in (0.5, 1.0):
            items.append({"name": f"plateau_w{window}_s{slope:g}", "family": "plateau", "window": window, "slope": slope})
        for beta in ("fitted", "prior"):
            items.append({"name": f"beta_w{window}_{beta}", "family": "beta", "window": window, "beta": beta})

    for window in (3, 5):
        for alpha in (1.0, 10.0, 100.0):
            items.append({"name": f"ridge_w{window}_a{alpha:g}", "family": "ridge", "window": window, "alpha": alpha})
        for epsilon in (1.35, 2.0):
            items.append({"name": f"huber_w{window}_e{epsilon:g}", "family": "huber", "window": window, "epsilon": epsilon})
    for c in (1.0, 10.0):
        items.append({"name": f"svr_c{c:g}", "family": "svr", "window": 5, "c": c})
    for depth in (4, None):
        label = depth if depth is not None else "full"
        items.append({"name": f"forest_d{label}", "family": "forest", "window": 5, "depth": depth})
        items.append({"name": f"extra_trees_d{label}", "family": "extra_trees", "window": 5, "depth": depth})
    for leaves in (7, 15):
        items.append({"name": f"hist_gbr_l{leaves}", "family": "hist_gbr", "window": 5, "leaves": leaves})
    for neighbors in (3, 5):
        items.append({"name": f"knn_k{neighbors}", "family": "knn", "window": 5, "neighbors": neighbors})
    for neighbors in (1, 3):
        items.append({"name": f"shape_knn_k{neighbors}", "family": "shape_knn", "window": 5, "neighbors": neighbors})
    return items


def causal_features(trace: pd.DataFrame, window: int) -> pd.DataFrame:
    """A row for each reading, unchanged by appending later readings."""
    time = trace["time_min"].to_numpy(dtype=float)
    blue = trace["blue"].to_numpy(dtype=float)
    smooth = pd.Series(blue).rolling(window, min_periods=1).mean().to_numpy()
    baseline = np.array([np.median(blue[: min(j + 1, 3)]) for j in range(len(blue))])
    slope = np.zeros(len(time))
    slope[1:] = np.diff(smooth) / np.diff(time)
    peaks = np.array([0] + [int(np.argmax(slope[1:j + 1]) + 1) for j in range(1, len(time))])
    variability = pd.Series(blue).rolling(window, min_periods=1).std(ddof=0).fillna(0).to_numpy()
    result = pd.DataFrame(
        {
            "time_min": time,
            "delta_blue": blue - baseline,
            "smooth_delta": smooth - baseline,
            "recent_slope": slope,
            "max_slope": slope[peaks],
            "peak_time": time[peaks],
            "running_rise": np.maximum.accumulate(smooth) - baseline,
            "time_since_peak": time - time[peaks],
            "recent_variability": variability,
        }
    )
    # Shape uses only the current prefix, resampled to a fixed length.
    grid = np.linspace(0, 1, SHAPE_POINTS)
    shape = np.zeros((len(time), SHAPE_POINTS))
    for j in range(1, len(time)):
        relative_time = (time[: j + 1] - time[0]) / (time[j] - time[0])
        prefix = smooth[: j + 1] - baseline[j]
        scale = max(1.0, float(np.max(np.abs(prefix))))
        shape[j] = np.interp(grid, relative_time, prefix / scale)
    for k in range(SHAPE_POINTS):
        result[f"shape_{k:02d}"] = shape[:, k]
    return result


def feature_cache(traces: dict[int, pd.DataFrame]) -> dict[int, dict[int, pd.DataFrame]]:
    return {window: {scenario: causal_features(trace, window) for scenario, trace in traces.items()} for window in WINDOWS}


def event_index(frame: pd.DataFrame, spec: dict, last_eligible: int) -> int | None:
    """First confirmed event, using only readings through last_eligible."""
    family = spec["family"]
    if family == "beta":
        family = "peak"
        spec = {**spec, "fraction": 0.5}
    if family not in {"onset", "peak", "plateau"}:
        return None
    rise = frame["smooth_delta"].to_numpy(dtype=float)
    slope = frame["recent_slope"].to_numpy(dtype=float)
    running_peak = frame["max_slope"].to_numpy(dtype=float)
    for j in range(3, last_eligible + 1):
        if family == "onset":
            if np.all(rise[j - 1:j + 1] >= spec["threshold"]):
                return j
        elif family == "peak":
            if rise[j] >= 3 and running_peak[j] >= 1 and np.all(slope[j - 1:j + 1] <= spec["fraction"] * running_peak[j]):
                return j
        elif rise[j] >= 8 and np.all(np.abs(slope[j - 2:j + 1]) <= spec["slope"]):
            return j
    return None


def _estimator(spec: dict):
    family = spec["family"]
    if family == "ridge":
        return Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=spec["alpha"]))])
    if family == "huber":
        return Pipeline([("scale", StandardScaler()), ("model", HuberRegressor(epsilon=spec["epsilon"], alpha=10.0, max_iter=500))])
    if family == "svr":
        return Pipeline([("scale", StandardScaler()), ("model", SVR(C=spec["c"], epsilon=0.5))])
    if family == "forest":
        return RandomForestRegressor(n_estimators=50, max_depth=spec["depth"], min_samples_leaf=3, random_state=42, n_jobs=1)
    if family == "extra_trees":
        return ExtraTreesRegressor(n_estimators=50, max_depth=spec["depth"], min_samples_leaf=3, random_state=42, n_jobs=1)
    if family == "hist_gbr":
        return HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=spec["leaves"], min_samples_leaf=8, l2_regularization=1.0, random_state=42)
    if family in {"knn", "shape_knn"}:
        return Pipeline([("scale", StandardScaler()), ("model", KNeighborsRegressor(n_neighbors=spec["neighbors"], weights="distance"))])
    raise ValueError(f"Família desconhecida: {family}")


def fit_candidate(spec: dict, train_ids: tuple[int, ...], traces: dict[int, pd.DataFrame], cache: dict) -> dict:
    """Fit on complete training trials; the last reading supplies labels only."""
    ends = np.array([traces[i]["time_min"].iloc[-1] for i in train_ids], dtype=float)
    fallback = float(np.median(ends))
    artifact = {"candidate": spec, "fallback_min": fallback}
    family = spec["family"]
    if family == "clock":
        artifact["fallback_min"] = float(np.mean(ends)) if spec["statistic"] == "mean" else fallback
        return artifact
    if family in {"onset", "peak", "plateau", "beta"}:
        event_times, cut_times = [], []
        for scenario in train_ids:
            frame = cache[spec["window"]][scenario]
            idx = event_index(frame, spec, len(frame) - 2)
            if idx is not None:
                event_times.append(float(frame["time_min"].iloc[idx]))
                cut_times.append(float(traces[scenario]["time_min"].iloc[-1]))
        if family == "beta":
            if spec["beta"] == "prior":
                artifact["factor"] = 1.4133588572927531
            elif event_times:
                x, y = np.asarray(event_times), np.asarray(cut_times)
                artifact["factor"] = float(np.dot(x, y) / np.dot(x, x))
            else:
                artifact["factor"] = 1.4133588572927531
        else:
            artifact["lag_min"] = float(np.median(np.asarray(cut_times) - event_times)) if event_times else 0.0
        artifact["has_event_calibration"] = bool(event_times)
        return artifact

    columns = FEATURES if family != "shape_knn" else ("time_min", "delta_blue", "recent_slope") + tuple(f"shape_{k:02d}" for k in range(SHAPE_POINTS))
    frames, targets, weights = [], [], []
    for scenario in train_ids:
        frame = cache[spec["window"]][scenario].iloc[2:-1]
        frames.append(frame.loc[:, columns])
        end = float(traces[scenario]["time_min"].iloc[-1])
        targets.extend(end - frame["time_min"].to_numpy())
        weights.extend([1.0 / len(frame)] * len(frame))
    x = pd.concat(frames, ignore_index=True)
    y = np.asarray(targets)
    weights = np.asarray(weights) * (len(x) / len(train_ids))
    model = _estimator(spec)
    if family in {"knn", "shape_knn"}:
        model.fit(x, y)
    elif isinstance(model, Pipeline):
        model.fit(x, y, model__sample_weight=weights)
    else:
        model.fit(x, y, sample_weight=weights)
    artifact["model"] = model
    artifact["columns"] = columns
    return artifact


def replay_alarm(artifact: dict, frame: pd.DataFrame, *, exclude_last: bool = True) -> float:
    """Issue one alert; a schedule after the final input remains a late alert."""
    spec = artifact["candidate"]
    family = spec["family"]
    last_input = len(frame) - 2 if exclude_last else len(frame) - 1
    scheduled = float(artifact["fallback_min"])
    event = event_index(frame, spec, last_input) if family in {"onset", "peak", "plateau", "beta"} else None
    forecasts = None
    if family not in {"clock", "onset", "peak", "plateau", "beta"} and last_input >= 2:
        columns = list(artifact["columns"])
        forecasts = artifact["model"].predict(frame.loc[2:last_input, columns])
    for j in range(last_input + 1):
        now = float(frame["time_min"].iloc[j])
        if scheduled <= now:
            return scheduled
        if j < 2 or family == "clock":
            continue
        if family in {"onset", "peak", "plateau", "beta"}:
            if event is None or j < event or not artifact["has_event_calibration"]:
                continue
            event_time = float(frame["time_min"].iloc[event])
            proposed = event_time * artifact["factor"] if family == "beta" else event_time + artifact["lag_min"]
        else:
            remaining = float(forecasts[j - 2])
            proposed = now + max(0.0, remaining)
        scheduled = max(now, float(proposed))
        if scheduled <= now:
            return now
    return scheduled


def evaluate_candidate(spec: dict, train_ids: tuple[int, ...], test_ids: tuple[int, ...], traces: dict, cache: dict) -> dict[int, float]:
    artifact = fit_candidate(spec, train_ids, traces, cache)
    return {scenario: replay_alarm(artifact, cache[spec.get("window", 5)][scenario]) for scenario in test_ids}


def nested_validation(specs: list[dict], traces: dict[int, pd.DataFrame], cache: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Inner selection excludes the outer trial; outer predictions test selection."""
    ids = tuple(traces)
    pair_error = np.full((len(specs), len(ids), len(ids)), np.nan)
    for a, b in combinations(range(len(ids)), 2):
        train = tuple(scenario for i, scenario in enumerate(ids) if i not in (a, b))
        for c, spec in enumerate(specs):
            alarms = evaluate_candidate(spec, train, (ids[a], ids[b]), traces, cache)
            pair_error[c, a, b] = abs(alarms[ids[b]] - float(traces[ids[b]]["time_min"].iloc[-1]))
            pair_error[c, b, a] = abs(alarms[ids[a]] - float(traces[ids[a]]["time_min"].iloc[-1]))
        if b == len(ids) - 1:
            print(f"Busca interna: {a + 1}/{len(ids) - 1} grupos de pares", flush=True)

    rows, selections = [], []
    for outer, scenario in enumerate(ids):
        inner_mae = np.nanmean(pair_error[:, outer, :], axis=1)
        chosen = int(np.argmin(inner_mae))
        train = tuple(i for i in ids if i != scenario)
        alarm = evaluate_candidate(specs[chosen], train, (scenario,), traces, cache)[scenario]
        clock_alarm = evaluate_candidate(specs[0], train, (scenario,), traces, cache)[scenario]
        actual = float(traces[scenario]["time_min"].iloc[-1])
        rows.append(
            {"scenario": scenario, "actual_cut_min": actual, "alarm_min": alarm, "signed_error_min": alarm - actual,
             "absolute_error_min": abs(alarm - actual), "selected_candidate": specs[chosen]["name"],
             "selected_family": specs[chosen]["family"], "inner_mae_min": inner_mae[chosen],
             "clock_alarm_min": clock_alarm, "clock_absolute_error_min": abs(clock_alarm - actual),
             "cut_time_inferred": bool(traces[scenario]["time_inferred"].iloc[-1])}
        )
        for c, spec in enumerate(specs):
            selections.append({"outer_scenario": scenario, "candidate": spec["name"], "family": spec["family"], "inner_mae_min": inner_mae[c], "selected": c == chosen})
    return pd.DataFrame(rows), pd.DataFrame(selections)


def candidate_ranking(specs: list[dict], traces: dict, cache: dict) -> pd.DataFrame:
    ids = tuple(traces)
    rows = []
    for spec in specs:
        errors = []
        for held_out in ids:
            train = tuple(i for i in ids if i != held_out)
            alarm = evaluate_candidate(spec, train, (held_out,), traces, cache)[held_out]
            errors.append(abs(alarm - float(traces[held_out]["time_min"].iloc[-1])))
        rows.append({"candidate": spec["name"], "family": spec["family"], "mae_min": float(np.mean(errors)), "median_absolute_error_min": float(np.median(errors)), "max_absolute_error_min": float(np.max(errors))})
    return pd.DataFrame(rows).sort_values(["mae_min", "candidate"]).reset_index(drop=True)


def summary_metrics(outer: pd.DataFrame) -> pd.DataFrame:
    """Subgroup checks of the same outer predictions, without posthoc refitting."""
    rows = []
    masks = {
        "all_15_primary": np.ones(len(outer), dtype=bool),
        "exclude_noisy_21": outer["scenario"].to_numpy() != 21,
        "exclude_inferred_cut_time": ~outer["cut_time_inferred"].to_numpy(),
        "exclude_both": (outer["scenario"].to_numpy() != 21) & ~outer["cut_time_inferred"].to_numpy(),
    }
    for name, mask in masks.items():
        data = outer.loc[mask]
        rows.append({
            "scope": name, "n": len(data),
            "mae_min": data["absolute_error_min"].mean(),
            "median_absolute_error_min": data["absolute_error_min"].median(),
            "max_absolute_error_min": data["absolute_error_min"].max(),
            "clock_median_mae_min": data["clock_absolute_error_min"].mean(),
            "early_alerts": int((data["signed_error_min"] < 0).sum()),
            "late_alerts": int((data["signed_error_min"] > 0).sum()),
        })
    return pd.DataFrame(rows)


def paired_bootstrap_improvement(outer: pd.DataFrame, n_boot: int = 5000) -> tuple[float, float]:
    """Descriptive trial-level interval for clock MAE minus nested-model MAE."""
    difference = (outer["clock_absolute_error_min"] - outer["absolute_error_min"]).to_numpy()
    rng = np.random.default_rng(42)
    draws = rng.choice(difference, size=(n_boot, len(difference)), replace=True).mean(axis=1)
    return tuple(float(x) for x in np.quantile(draws, [0.025, 0.975]))


def causal_despike(trace: pd.DataFrame, floor: float) -> tuple[pd.DataFrame, int]:
    """Replace exceptional readings using only the preceding five raw readings."""
    cleaned = trace.copy()
    raw = trace["blue"].to_numpy(dtype=float)
    blue = raw.copy()
    replaced = 0
    for j in range(5, len(raw)):
        history = raw[j - 5:j]
        center = float(np.median(history))
        mad = float(np.median(np.abs(history - center)))
        if abs(raw[j] - center) > max(floor, 3 * 1.4826 * mad):
            blue[j] = center
            replaced += 1
    cleaned["blue"] = blue
    return cleaned, replaced


def preprocessing_sensitivity(spec: dict, traces: dict) -> pd.DataFrame:
    """Exploratory fixed-model LOSO comparison, not part of model selection."""
    rows = []
    ids = tuple(traces)
    for label, floor in (("raw", None), ("despike_floor4", 4.0), ("despike_floor7", 7.0)):
        prepared, replaced = {}, {}
        for scenario, trace in traces.items():
            prepared[scenario], replaced[scenario] = (trace, 0) if floor is None else causal_despike(trace, floor)
        cache = feature_cache(prepared)
        for scenario in ids:
            train = tuple(i for i in ids if i != scenario)
            alarm = evaluate_candidate(spec, train, (scenario,), prepared, cache)[scenario]
            actual = float(traces[scenario]["time_min"].iloc[-1])
            rows.append({"preprocessing": label, "scenario": scenario, "candidate": spec["name"],
                         "replaced_readings": replaced[scenario], "alarm_min": alarm,
                         "absolute_error_min": abs(alarm - actual)})
    return pd.DataFrame(rows)


def plot_results(outer: pd.DataFrame, ranking: pd.DataFrame, traces: dict, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
    ax = axes[0]
    ax.scatter(outer["actual_cut_min"], outer["alarm_min"], color="#1971c2", s=50)
    for row in outer.itertuples(index=False):
        ax.annotate(str(row.scenario), (row.actual_cut_min, row.alarm_min), xytext=(3, 3), textcoords="offset points")
    low = float(min(outer["actual_cut_min"].min(), outer["alarm_min"].min()) - 2)
    high = float(max(outer["actual_cut_min"].max(), outer["alarm_min"].max()) + 2)
    ax.plot([low, high], [low, high], "k--", lw=1)
    ax.set(xlim=(low, high), ylim=(low, high), xlabel="Corte registrado (min)", ylabel="Alerta (min)", title="Seleção aninhada por ensaio")
    ax.grid(alpha=0.25)
    top = ranking.head(12).iloc[::-1]
    axes[1].barh(top["candidate"], top["mae_min"], color="#1971c2")
    axes[1].set(xlabel="Erro absoluto médio (min)", title="Técnicas individuais (exploratório)")
    axes[1].grid(axis="x", alpha=0.25)
    fig.savefig(output / "real_cut_benchmark_summary.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(5, 3, figsize=(15, 17), constrained_layout=True)
    for ax, (scenario, trace) in zip(axes.flat, traces.items()):
        row = outer.loc[outer["scenario"] == scenario].iloc[0]
        ax.plot(trace["time_min"], trace["blue"], color="#1971c2", lw=1.5)
        ax.axvline(row["actual_cut_min"], color="#e03131", ls="--", label="Corte registrado")
        ax.axvline(row["alarm_min"], color="#2f9e44", ls="-", label="Alerta")
        ax.set(title=f"Cenário {scenario}: {row['selected_candidate']}", xlabel="Tempo (min)", ylabel="Blue")
        ax.grid(alpha=0.25)
    axes.flat[0].legend(fontsize=8)
    fig.savefig(output / "real_cut_benchmark_trials.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def run(workbook: Path, output: Path) -> pd.DataFrame:
    traces, inferred = load_traces(workbook)
    cache = feature_cache(traces)
    specs = candidates()
    print(f"{len(traces)} ensaios; {len(specs)} técnicas/configurações; {inferred} tempos inferidos.", flush=True)
    outer, inner = nested_validation(specs, traces, cache)
    ranking = candidate_ranking(specs, traces, cache)
    chosen = next(spec for spec in specs if spec["name"] == ranking.iloc[0]["candidate"])
    final_model = fit_candidate(chosen, tuple(traces), traces, cache)
    output.mkdir(parents=True, exist_ok=True)
    outer.to_csv(output / "real_cut_benchmark_outer_predictions.csv", index=False)
    inner.to_csv(output / "real_cut_benchmark_inner_selection.csv", index=False)
    ranking.to_csv(output / "real_cut_benchmark_candidate_ranking.csv", index=False)
    summary = summary_metrics(outer)
    summary.to_csv(output / "real_cut_benchmark_sensitivity.csv", index=False)
    outlier = preprocessing_sensitivity(chosen, traces)
    outlier.to_csv(output / "real_cut_benchmark_outlier_sensitivity.csv", index=False)
    joblib.dump(final_model, output / "real_cut_model.joblib")
    plot_results(outer, ranking, traces, output)
    print("Validação aninhada: MAE={:.3f} min; mediana={:.3f} min; maior erro={:.3f} min".format(
        outer["absolute_error_min"].mean(), outer["absolute_error_min"].median(), outer["absolute_error_min"].max()))
    lo, hi = paired_bootstrap_improvement(outer)
    print("Relógio-mediana: MAE={:.3f} min; melhora pareada (IC bootstrap descritivo 95%): [{:.3f}, {:.3f}] min".format(
        outer["clock_absolute_error_min"].mean(), lo, hi))
    print(f"Modelo ajustado nos 15 ensaios: {chosen['name']}")
    print("Outliers (exploratório, modelo fixo): " + ", ".join(
        f"{label} MAE={group['absolute_error_min'].mean():.3f} min"
        for label, group in outlier.groupby("preprocessing", sort=False)))
    return outer


def predict_cut_from_prefix(prefix: pd.DataFrame, artifact: dict) -> float:
    """Return the alarm time from an ongoing trace with columns time_min, blue.

    A caller must set a timer for the returned time; new readings may revise the
    timer only before it fires. No future endpoint information is required.
    """
    if len(prefix) < 1:
        raise ValueError("É necessária ao menos uma leitura.")
    if not {"time_min", "blue"}.issubset(prefix.columns):
        raise ValueError("O prefixo precisa conter as colunas time_min e blue.")
    if not np.isfinite(prefix[["time_min", "blue"]].to_numpy(dtype=float)).all():
        raise ValueError("Tempo e Blue precisam conter valores finitos.")
    if (np.diff(prefix["time_min"].to_numpy(dtype=float)) <= 0).any():
        raise ValueError("Os tempos do prefixo precisam ser estritamente crescentes.")
    frame = causal_features(prefix, artifact["candidate"].get("window", 5))
    return replay_alarm(artifact, frame, exclude_last=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=ROOT / "TestesReais09Setembro.xlsx")
    parser.add_argument("--output", type=Path, default=ROOT / "coalhada" / "output")
    args = parser.parse_args()
    run(args.workbook, args.output)


if __name__ == "__main__":
    main()
