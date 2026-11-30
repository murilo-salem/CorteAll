"""Exploratory calibration of recorded trial ends as provisional cut times.

Run with: python -m coalhada.analysis.real_cut_calibration
The workbook contains blue-channel measurements, not calibrated LB ratios or
independent industrial cut labels. Every held-out prediction excludes its trial.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from coalhada.data.real_blue import load_traces


ROOT = Path(__file__).resolve().parents[2]
FEATURES = ["time_min", "delta_blue", "recent_slope", "max_slope_so_far", "peak_time_so_far"]
HORIZONS = ("penultimate", "1min", "2min", "5min")


def causal_features(trace: pd.DataFrame) -> pd.DataFrame:
    """Compute features available at each timestamp using only past readings."""
    time = trace["time_min"].to_numpy(dtype=float)
    blue = trace["blue"].to_numpy(dtype=float)
    smooth = pd.Series(blue).rolling(3, min_periods=1).mean().to_numpy()
    slope = np.zeros(len(trace), dtype=float)
    slope[1:] = np.diff(smooth) / np.diff(time)
    # Recompute each prefix maximum: the peak can move forward as data arrives.
    peak_indices = np.array([0] + [int(np.argmax(slope[1:i + 1]) + 1) for i in range(1, len(trace))])
    return pd.DataFrame(
        {
            "time_min": time,
            "delta_blue": blue - blue[0],
            "recent_slope": slope,
            "max_slope_so_far": slope[peak_indices],
            "peak_time_so_far": time[peak_indices],
        }
    )


def prepare(traces: dict[int, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    landmarks = []
    prefixes = []
    for scenario, trace in traces.items():
        features = causal_features(trace)
        cut_time = float(trace["time_min"].iloc[-1])
        # The retrospective landmark may use the entire trace; online rows may not.
        peak_time = float(features["peak_time_so_far"].iloc[-1])
        landmarks.append(
            {
                "scenario": scenario,
                "cut_proxy_min": cut_time,
                "peak_slope_time_min": peak_time,
                "n_points": len(trace),
                "cut_time_inferred": bool(trace["time_inferred"].iloc[-1]),
            }
        )
        frame = features.iloc[2:].copy()
        frame.insert(0, "scenario", scenario)
        frame["cut_proxy_min"] = cut_time
        frame["remaining_min"] = cut_time - frame["time_min"]
        frame["is_endpoint"] = frame.index == trace.index[-1]
        frame["cut_time_inferred"] = bool(trace["time_inferred"].iloc[-1])
        prefixes.append(frame.reset_index(drop=True))
    return pd.DataFrame(landmarks), pd.concat(prefixes, ignore_index=True)


def retrospective_loso(landmarks: pd.DataFrame) -> pd.DataFrame:
    """Compare simple event-to-end rules with leave-one-scenario-out evaluation."""
    rows = []
    for held_out in landmarks.itertuples(index=False):
        train = landmarks.loc[landmarks["scenario"] != held_out.scenario]
        x = train["peak_slope_time_min"].to_numpy(dtype=float)
        y = train["cut_proxy_min"].to_numpy(dtype=float)
        peak = held_out.peak_slope_time_min
        beta = float(np.dot(x, y) / np.dot(x, x))
        ridge = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=10.0))])
        ridge.fit(x.reshape(-1, 1), y)
        rows.append(
            {
                "scenario": held_out.scenario,
                "cut_proxy_min": held_out.cut_proxy_min,
                "peak_slope_time_min": peak,
                "cut_time_inferred": held_out.cut_time_inferred,
                "prediction_median": float(np.median(y)),
                "prediction_additive": float(peak + np.median(y - x)),
                "prediction_beta": float(beta * peak),
                "prediction_ridge_peak": float(ridge.predict(np.array([[peak]]))[0]),
            }
        )
    out = pd.DataFrame(rows)
    for model in ("median", "additive", "beta", "ridge_peak"):
        out[f"absolute_error_{model}_min"] = (out["cut_proxy_min"] - out[f"prediction_{model}"]).abs()
    return out


def online_loso(prefixes: pd.DataFrame, landmarks: pd.DataFrame) -> pd.DataFrame:
    """Train on prefixes of 14 trials and predict every prefix of the held-out trial."""
    rows = []
    for held_out in landmarks["scenario"]:
        train = prefixes.loc[(prefixes["scenario"] != held_out) & ~prefixes["is_endpoint"]].copy()
        test = prefixes.loc[prefixes["scenario"] == held_out].copy()
        group_counts = train.groupby("scenario")["scenario"].transform("size")
        weights = len(train) / (train["scenario"].nunique() * group_counts.to_numpy(dtype=float))
        model = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=10.0))])
        model.fit(train[FEATURES], train["remaining_min"], ridge__sample_weight=weights)
        remaining = np.maximum(0.0, model.predict(test[FEATURES]))
        test["prediction_signal_min"] = test["time_min"].to_numpy() + remaining
        baseline_cut = float(landmarks.loc[landmarks["scenario"] != held_out, "cut_proxy_min"].median())
        test["prediction_median_min"] = np.maximum(test["time_min"], baseline_cut)
        # A diagnostic lower bound: at a retrospectively chosen near-end
        # timestamp, saying "cut now" can look accurate without predicting.
        test["prediction_now_min"] = test["time_min"]
        test["absolute_error_signal_min"] = (test["cut_proxy_min"] - test["prediction_signal_min"]).abs()
        test["absolute_error_median_min"] = (test["cut_proxy_min"] - test["prediction_median_min"]).abs()
        test["absolute_error_now_min"] = (test["cut_proxy_min"] - test["prediction_now_min"]).abs()
        rows.append(test)
    return pd.concat(rows, ignore_index=True)


def select_horizons(online: pd.DataFrame) -> pd.DataFrame:
    """Select one causal forecast per trial at each reporting horizon."""
    selected = []
    for scenario, group in online.groupby("scenario", sort=True):
        eligible = group.loc[~group["is_endpoint"]].sort_values("time_min")
        cut = float(group["cut_proxy_min"].iloc[0])
        for horizon in HORIZONS:
            if horizon == "penultimate":
                row = eligible.iloc[-1]
            else:
                minutes = float(horizon.removesuffix("min"))
                candidates = eligible.loc[eligible["time_min"] <= cut - minutes]
                if candidates.empty:
                    continue
                row = candidates.iloc[-1]
            selected.append(
                {
                    "scenario": scenario,
                    "horizon": horizon,
                    "forecast_at_min": float(row["time_min"]),
                    "actual_lead_min": cut - float(row["time_min"]),
                    "cut_proxy_min": cut,
                    "cut_time_inferred": bool(row["cut_time_inferred"]),
                    "prediction_signal_min": float(row["prediction_signal_min"]),
                    "prediction_median_min": float(row["prediction_median_min"]),
                    "prediction_now_min": float(row["prediction_now_min"]),
                    "absolute_error_signal_min": float(row["absolute_error_signal_min"]),
                    "absolute_error_median_min": float(row["absolute_error_median_min"]),
                    "absolute_error_now_min": float(row["absolute_error_now_min"]),
                }
            )
    return pd.DataFrame(selected)


def summarize(retrospective: pd.DataFrame, evaluations: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in ("median", "additive", "beta", "ridge_peak"):
        truth = retrospective["cut_proxy_min"].to_numpy()
        prediction = retrospective[f"prediction_{model}"].to_numpy()
        rows.append(
            {
                "scope": "retrospective",
                "horizon": "full_curve",
                "model": model,
                "n_scenarios": len(truth),
                "mae_min": mean_absolute_error(truth, prediction),
                "rmse_min": np.sqrt(mean_squared_error(truth, prediction)),
                "median_absolute_error_min": np.median(np.abs(truth - prediction)),
                "bias_min": np.mean(prediction - truth),
            }
        )
    for horizon in HORIZONS:
        subset = evaluations.loc[evaluations["horizon"] == horizon]
        for model in ("median", "signal", "now"):
            truth = subset["cut_proxy_min"].to_numpy()
            prediction = subset[f"prediction_{model}_min"].to_numpy()
            rows.append(
                {
                    "scope": "online",
                    "horizon": horizon,
                    "model": model,
                    "n_scenarios": len(truth),
                    "mae_min": mean_absolute_error(truth, prediction),
                    "rmse_min": np.sqrt(mean_squared_error(truth, prediction)),
                    "median_absolute_error_min": np.median(np.abs(truth - prediction)),
                    "bias_min": np.mean(prediction - truth),
                }
            )
    return pd.DataFrame(rows)


def save_plots(retrospective: pd.DataFrame, online: pd.DataFrame, metrics: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 10), constrained_layout=True)
    for ax, model in zip(axes.flat, ("median", "additive", "beta", "ridge_peak")):
        ax.scatter(retrospective["cut_proxy_min"], retrospective[f"prediction_{model}"], color="#1971c2")
        for row in retrospective.itertuples(index=False):
            ax.annotate(str(row.scenario), (row.cut_proxy_min, getattr(row, f"prediction_{model}")), xytext=(3, 3), textcoords="offset points", fontsize=8)
        lower = min(18.0, float(retrospective[f"prediction_{model}"].min()) - 1)
        upper = max(35.0, float(retrospective[f"prediction_{model}"].max()) + 1)
        ax.plot([lower, upper], [lower, upper], "k--", lw=1)
        ax.set(xlim=(lower, upper), ylim=(lower, upper), title=model, xlabel="Fim registrado (min)", ylabel="Estimativa (min)")
        ax.grid(alpha=0.25)
    fig.suptitle("Calibração retrospectiva — cenário excluído do treino", fontsize=15)
    fig.savefig(output / "real_cut_retrospective.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(5, 3, figsize=(15, 17), sharex=True, constrained_layout=True)
    for ax, (scenario, group) in zip(axes.flat, online.groupby("scenario", sort=True)):
        ax.plot(group["time_min"], group["prediction_signal_min"], color="#1971c2", label="Sinal")
        ax.plot(group["time_min"], group["prediction_median_min"], color="#868e96", ls=":", label="Mediana")
        ax.axhline(group["cut_proxy_min"].iloc[0], color="#e03131", ls="--", label="Fim registrado")
        ax.plot(group.loc[group["is_endpoint"], "time_min"], group.loc[group["is_endpoint"], "prediction_signal_min"], "o", color="#1971c2", mfc="none")
        ax.set(title=f"Cenário {scenario}", ylabel="Tempo estimado (min)")
        ax.grid(alpha=0.25)
    for ax in axes[-1]:
        ax.set_xlabel("Tempo já observado (min)")
    axes.flat[0].legend(fontsize=7)
    fig.suptitle("Previsão atualizada durante a coleta — cenário excluído do treino", fontsize=15)
    fig.savefig(output / "real_cut_online.png", dpi=160)
    plt.close(fig)

    selected = metrics.loc[metrics["scope"] == "online"]
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    x = np.arange(len(HORIZONS))
    for offset, (model, color) in zip(
        (-0.25, 0.0, 0.25),
        (("median", "#868e96"), ("signal", "#1971c2"), ("now", "#e03131")),
    ):
        values = [float(selected.loc[(selected["horizon"] == horizon) & (selected["model"] == model), "mae_min"].iloc[0]) for horizon in HORIZONS]
        ax.bar(x + offset, values, width=0.24, color=color, label=model)
    ax.set(xticks=x, xticklabels=("Penúltimo", "≥1 min", "≥2 min", "≥5 min"), ylabel="Erro absoluto médio (min)", title="Erro por antecedência — 15 cenários")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(output / "real_cut_horizons.png", dpi=160)
    plt.close(fig)


def run(workbook: Path, output: Path) -> pd.DataFrame:
    traces, inferred = load_traces(workbook)
    landmarks, prefixes = prepare(traces)
    retrospective = retrospective_loso(landmarks)
    online = online_loso(prefixes, landmarks)
    evaluations = select_horizons(online)
    metrics = summarize(retrospective, evaluations)
    output.mkdir(parents=True, exist_ok=True)
    retrospective.to_csv(output / "real_cut_retrospective_predictions.csv", index=False)
    online.to_csv(output / "real_cut_online_predictions.csv", index=False)
    evaluations.to_csv(output / "real_cut_online_evaluation.csv", index=False)
    metrics.to_csv(output / "real_cut_metrics.csv", index=False)
    save_plots(retrospective, online, metrics, output)
    print(f"{len(traces)} cenários; {sum(map(len, traces.values()))} pontos; {inferred} tempos estimados.")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=ROOT / "TestesReais09Setembro.xlsx")
    parser.add_argument("--output", type=Path, default=ROOT / "coalhada" / "output")
    args = parser.parse_args()
    run(args.workbook, args.output)


if __name__ == "__main__":
    main()
