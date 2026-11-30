"""Further grouped tests: prefix alignment, phases, local augmentation and resampling.

All predictions are committed at exactly 15 min using only earlier readings.
Run: python -m coalhada.analysis.real_cut_followup
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.stats import t as student_t
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from coalhada.analysis.real_cut_benchmark import FEATURES, ROOT, causal_features
from coalhada.analysis.real_cut_operational import fit_and_forecast, build_frame_cache, replay_committed
from coalhada.data.real_blue import load_traces


HORIZON = 15.0
GAP_FEATURES = ("gap_min", "max_gap_min", "observed_count")
SEGMENT_FEATURES = ("break1_time", "pre_slope", "post_slope", "segment_gain", "segment_rmse")
DOUBLE_FEATURES = ("break2_time", "mid_slope", "late_slope", "double_gain", "double_rmse")
CHANGE_FEATURES = ("prob_change", "expected_run_min", "map_run_min")


def specifications() -> list[dict]:
    specs = [
        {"name": "incumbent_ridge", "family": "incumbent"},
        {"name": "template_lsq", "family": "template", "distance": "lsq"},
        {"name": "template_softdtw", "family": "template", "distance": "softdtw"},
        {"name": "template_constrained_dtw", "family": "template", "distance": "constrained_dtw"},
        {"name": "template_local_warp", "family": "template", "distance": "local_warp"},
    ]
    for phases in ("one_break", "two_break", "bocpd_h8", "bocpd_h15"):
        for alpha in (1.0, 10.0):
            specs.append({"name": f"{phases}_ridge_a{alpha:g}", "family": "ridge",
                          "features": phases, "alpha": alpha})
    for method, step in (("hold", 0.5), ("linear", 0.5), ("pchip", 0.5),
                         ("linear", 1.0), ("pchip", 1.0)):
        specs.append({"name": f"interpolate_{method}_{step:g}", "family": "ridge",
                      "features": f"interpolate_{method}_{step:g}", "alpha": 1.0})
        specs.append({"name": f"interpolate_{method}_{step:g}_nogap", "family": "ridge",
                      "features": f"interpolate_{method}_{step:g}_nogap", "alpha": 1.0})
    for augmentation in ("none", "duplicate", "local_warp", "amplitude_drift", "block_dropout"):
        specs.append({"name": f"aug_{augmentation}", "family": "ridge", "features": "base",
                      "alpha": 1.0, "augmentation": augmentation})
    return specs


def segment_features(trace: pd.DataFrame, *, double: bool) -> pd.DataFrame:
    base = causal_features(trace, 5)
    time = trace.time_min.to_numpy(dtype=float)
    blue = trace.blue.to_numpy(dtype=float)
    result = {name: np.zeros(len(trace)) for name in (*SEGMENT_FEATURES, *DOUBLE_FEATURES)}
    for end in range(7, len(trace)):
        x = time[:end + 1] - time[0]
        y = blue[:end + 1]
        simple = np.column_stack((np.ones(len(x)), x))
        beta_simple = np.linalg.lstsq(simple, y, rcond=None)[0]
        loss_simple = float(np.mean((simple @ beta_simple - y) ** 2))
        best = (np.inf, None, None)
        for k in range(3, end - 2):
            design = np.column_stack((simple, np.maximum(x - x[k], 0)))
            coef = np.linalg.lstsq(design, y, rcond=None)[0]
            loss = float(np.mean((design @ coef - y) ** 2))
            if loss < best[0]:
                best = (loss, k, coef)
        loss, index, coef = best
        result["break1_time"][end] = time[index]
        result["pre_slope"][end] = coef[1]
        result["post_slope"][end] = coef[1] + coef[2]
        result["segment_gain"][end] = max(0.0, loss_simple - loss)
        result["segment_rmse"][end] = np.sqrt(loss)
        if not double or end < 11:
            continue
        best_two = (np.inf, None, None, None)
        for k in range(3, end - 5, 2):
            for l in range(k + 3, end - 2, 2):
                design = np.column_stack((simple, np.maximum(x - x[k], 0), np.maximum(x - x[l], 0)))
                fit = np.linalg.lstsq(design, y, rcond=None)[0]
                mse = float(np.mean((design @ fit - y) ** 2))
                if mse < best_two[0]:
                    best_two = (mse, k, l, fit)
        mse, first, second, fit = best_two
        if fit is not None:
            result["break2_time"][end] = time[second]
            result["mid_slope"][end] = fit[1] + fit[2]
            result["late_slope"][end] = fit[1] + fit[2] + fit[3]
            result["double_gain"][end] = max(0.0, loss - mse)
            result["double_rmse"][end] = np.sqrt(mse)
    for name, values in result.items():
        base[name] = values
    return base


def bocpd_features(trace: pd.DataFrame, hazard: float) -> pd.DataFrame:
    """Normal-Gamma online run-length posterior on observed slopes."""
    frame = causal_features(trace, 5)
    times = trace.time_min.to_numpy(dtype=float)
    values = trace.blue.to_numpy(dtype=float)
    slopes = np.diff(values) / np.diff(times)
    posterior = np.array([1.0])
    mu = np.array([0.0])
    kappa = np.array([0.1])
    alpha = np.array([2.0])
    beta = np.array([4.0])
    arrays = {name: np.zeros(len(trace)) for name in CHANGE_FEATURES}
    for index, observed in enumerate(slopes, start=1):
        scale = np.sqrt(beta * (kappa + 1) / (alpha * kappa))
        likelihood = student_t.pdf(observed, 2 * alpha, loc=mu, scale=scale)
        growth = posterior * likelihood * (1 - hazard)
        changepoint = float(np.sum(posterior * likelihood * hazard))
        posterior = np.r_[changepoint, growth]
        total = posterior.sum()
        posterior = posterior / total if total > 0 else np.r_[1.0, np.zeros(len(growth))]
        # Run length zero starts a new segment with the current observation.
        new_kappa = kappa + 1
        new_mu = (kappa * mu + observed) / new_kappa
        new_alpha = alpha + 0.5
        new_beta = beta + 0.5 * kappa * (observed - mu) ** 2 / new_kappa
        mu = np.r_[observed / 1.1, new_mu]
        kappa = np.r_[1.1, new_kappa]
        alpha = np.r_[2.5, new_alpha]
        beta = np.r_[4.0 + 0.5 * 0.1 * observed**2 / 1.1, new_beta]
        arrays["prob_change"][index] = posterior[0]
        arrays["expected_run_min"][index] = float(np.dot(posterior, np.arange(len(posterior))) * np.median(np.diff(times[:index + 1])))
        arrays["map_run_min"][index] = float(np.argmax(posterior) * np.median(np.diff(times[:index + 1])))
    for name, values in arrays.items():
        frame[name] = values
    return frame


def resampled_features(trace: pd.DataFrame, method: str, step: float) -> pd.DataFrame:
    """At row j, interpolate only samples 0..j; preserve observed timestamps."""
    time = trace.time_min.to_numpy(dtype=float)
    blue = trace.blue.to_numpy(dtype=float)
    rows = []
    for end in range(len(trace)):
        prefix_t, prefix_b = time[:end + 1], blue[:end + 1]
        # Uniform spacing includes both endpoints without tiny edge cells;
        # irregular gaps remain visible in the separate gap features.
        if len(prefix_t) == 1:
            grid = prefix_t.copy()
        else:
            count = max(2, int(round((prefix_t[-1] - prefix_t[0]) / step)) + 1)
            grid = np.linspace(prefix_t[0], prefix_t[-1], count)
        if method == "hold":
            values = prefix_b[np.searchsorted(prefix_t, grid, side="right") - 1]
        elif method == "linear" or len(prefix_t) < 3:
            values = np.interp(grid, prefix_t, prefix_b)
        else:
            values = PchipInterpolator(prefix_t, prefix_b)(grid)
        resampled = pd.DataFrame({"time_min": grid, "blue": values})
        row = causal_features(resampled, 5).iloc[-1][list(FEATURES)].to_dict()
        gaps = np.diff(prefix_t)
        row.update({"gap_min": float(gaps[-1]) if len(gaps) else 0.0,
                    "max_gap_min": float(gaps.max()) if len(gaps) else 0.0,
                    "observed_count": len(prefix_t)})
        rows.append(row)
    return pd.DataFrame(rows)


def frame_for(trace: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    if feature_set == "one_break":
        return segment_features(trace, double=False)
    if feature_set == "two_break":
        return segment_features(trace, double=True)
    if feature_set.startswith("bocpd_h"):
        hazard = 1 / float(feature_set.removeprefix("bocpd_h"))
        return bocpd_features(trace, hazard)
    if feature_set.startswith("interpolate_"):
        _, method, step, *_ = feature_set.split("_")
        return resampled_features(trace, method, float(step))
    return causal_features(trace, 5)


def columns_for(feature_set: str) -> list[str]:
    if feature_set == "one_break":
        return list(FEATURES + SEGMENT_FEATURES)
    if feature_set == "two_break":
        return list(FEATURES + SEGMENT_FEATURES + DOUBLE_FEATURES)
    if feature_set.startswith("bocpd_h"):
        return list(FEATURES + CHANGE_FEATURES)
    if feature_set.startswith("interpolate_"):
        return list(FEATURES) if feature_set.endswith("_nogap") else list(FEATURES + GAP_FEATURES)
    return list(FEATURES)


def local_augmentation(trace: pd.DataFrame, kind: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    result = trace.copy().reset_index(drop=True)
    time = result.time_min.to_numpy(dtype=float)
    blue = result.blue.to_numpy(dtype=float)
    duration = time[-1] - time[0]
    progress = (time - time[0]) / duration
    if kind == "local_warp":
        # Endpoints and cut label remain exactly fixed; derivative stays positive.
        warped = time + rng.uniform(-0.7, 0.7) * np.sin(np.pi * progress)
        result["time_min"] = warped
    elif kind == "amplitude_drift":
        drift = rng.uniform(-1.5, 1.5) * progress + rng.uniform(-0.7, 0.7) * np.sin(np.pi * progress)
        result["blue"] = blue + drift
    elif kind == "block_dropout":
        width = min(4, max(2, len(result) // 15))
        start = int(rng.integers(3, len(result) - width - 1))
        keep = np.ones(len(result), dtype=bool)
        keep[start:start + width] = False
        result = result.loc[keep].reset_index(drop=True)
    else:
        raise ValueError(kind)
    return result


def _soft_dtw(left: np.ndarray, right: np.ndarray, gamma: float = 0.1, band: int | None = None) -> float:
    n, m = len(left), len(right)
    costs = np.full((n + 1, m + 1), np.inf)
    costs[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - band) if band is not None else 1,
                       min(m, i + band) + 1 if band is not None else m + 1):
            a, b, c = costs[i - 1, j], costs[i, j - 1], costs[i - 1, j - 1]
            smallest = min(a, b, c)
            smooth_min = smallest - gamma * np.log(
                np.exp(-(a - smallest) / gamma) + np.exp(-(b - smallest) / gamma)
                + np.exp(-(c - smallest) / gamma))
            costs[i, j] = (left[i - 1] - right[j - 1]) ** 2 + smooth_min
    return float(costs[n, m] / (n + m))


def template_forecast(train_ids: tuple[int, ...], test_trace: pd.DataFrame, traces: dict, method: str) -> float:
    test = test_trace.loc[test_trace.time_min < HORIZON]
    t = test.time_min.to_numpy(dtype=float) - float(test.time_min.iloc[0])
    signal = test.blue.to_numpy(dtype=float).copy()
    baseline = float(np.median(signal[:3]))
    signal -= baseline
    grid = np.linspace(t[0], t[-1], 24)
    observed = np.interp(grid, t, signal)
    options = []
    for scenario in train_ids:
        reference = traces[scenario]
        ref_t = reference.time_min.to_numpy(dtype=float) - float(reference.time_min.iloc[0])
        ref_b = reference.blue.to_numpy(dtype=float) - float(np.median(reference.blue.iloc[:3]))
        duration = float(ref_t[-1])
        for rate in (0.8, 0.9, 1.0, 1.1, 1.2):
            mapped = grid * rate
            if mapped[-1] > duration:
                continue
            warps = (-0.8, 0.0, 0.8) if method == "local_warp" else (0.0,)
            for warp in warps:
                warped = mapped + warp * np.sin(np.linspace(0, np.pi, len(mapped)))
                if np.any(np.diff(warped) <= 0):
                    continue
                template = np.interp(warped, ref_t, ref_b)
                if method in ("lsq", "local_warp"):
                    scale = float(np.clip(np.dot(observed, template) / max(np.dot(template, template), 1), 0.25, 4.0))
                    discrepancy = float(np.mean((observed - scale * template) ** 2) / max(np.var(observed), 4))
                else:
                    observed_normal = observed / max(float(np.ptp(observed)), 3)
                    template_normal = template / max(float(np.ptp(template)), 3)
                    discrepancy = _soft_dtw(observed_normal, template_normal,
                                            band=4 if method == "constrained_dtw" else None)
                discrepancy += 0.1 * (rate - 1) ** 2 + 0.02 * warp**2
                predicted = float(test.time_min.iloc[0] + duration / rate)
                options.append((discrepancy, predicted, scenario))
    options.sort()
    # One estimate per training trial: avoid allowing one template to dominate.
    distinct = []
    used = set()
    for discrepancy, predicted, scenario in options:
        if scenario not in used:
            distinct.append((discrepancy, predicted))
            used.add(scenario)
        if len(distinct) == 3:
            break
    distances = np.asarray([row[0] for row in distinct])
    weights = np.exp(-2 * (distances - distances.min()))
    return float(np.average([row[1] for row in distinct], weights=weights))


def fit_predict(spec: dict, train_ids: tuple[int, ...], test_ids: tuple[int, ...],
                traces: dict, frames: dict) -> dict[int, float]:
    if spec["family"] == "incumbent":
        base_spec = {"name": "legacy_ridge_all", "model": "legacy"}
        base_cache = build_frame_cache(traces, [base_spec])
        paths = fit_and_forecast(base_spec, train_ids, test_ids, traces, base_cache)
        return {i: replay_committed(traces[i], paths[i], {"mode": "freeze", "deadline": HORIZON}).alarm_min
                for i in test_ids}
    if spec["family"] == "template":
        return {i: template_forecast(train_ids, traces[i], traces, spec["distance"]) for i in test_ids}
    feature_set = spec["features"]
    columns = columns_for(feature_set)
    augmentation = spec.get("augmentation", "none")
    x_parts, y_parts, w_parts = [], [], []
    for scenario in train_ids:
        variants = [traces[scenario]]
        if augmentation == "duplicate":
            variants.append(traces[scenario])
        elif augmentation != "none":
            variants.append(local_augmentation(traces[scenario], augmentation, 824 + scenario))
        for index, variant in enumerate(variants):
            frame = frames[(feature_set, scenario)] if index == 0 else frame_for(variant, feature_set)
            selected = np.unique(np.linspace(2, len(frame) - 2, min(14, len(frame) - 3), dtype=int))
            x_parts.append(frame.iloc[selected][columns].to_numpy(dtype=float))
            y_parts.append(float(variant.time_min.iloc[-1]) - variant.time_min.iloc[selected].to_numpy(dtype=float))
            w_parts.append(np.full(len(selected), 1 / (len(train_ids) * len(variants) * len(selected))))
    x, y, weights = np.vstack(x_parts), np.concatenate(y_parts), np.concatenate(w_parts)
    weights *= len(weights)
    model = make_pipeline(StandardScaler(), Ridge(alpha=spec.get("alpha", 1.0)))
    model.fit(x, y, ridge__sample_weight=weights)
    result = {}
    for scenario in test_ids:
        trace = traces[scenario]
        prior = np.flatnonzero(trace.time_min.to_numpy(dtype=float)[:-1] < HORIZON)
        index = int(prior[-1])
        frame = frames[(feature_set, scenario)]
        remaining = float(model.predict(frame.iloc[[index]][columns].to_numpy(dtype=float))[0])
        result[scenario] = max(HORIZON, float(trace.time_min.iloc[index]) + remaining)
    return result


def frame_cache(traces: dict, specs: list[dict]) -> dict:
    sets = {spec.get("features", "base") for spec in specs if spec["family"] == "ridge"}
    return {(feature_set, scenario): frame_for(trace, feature_set)
            for feature_set in sets for scenario, trace in traces.items()}


def cached_fold(spec: dict, train_ids: tuple[int, ...], test_ids: tuple[int, ...],
                traces: dict, frames: dict, directory: Path, data_signature: str) -> pd.DataFrame:
    identity = hashlib.sha256(json.dumps({"version": 4, "data": data_signature,
                                         "spec": spec, "train": train_ids, "test": test_ids},
                                         sort_keys=True).encode()).hexdigest()[:20]
    path = directory / f"{identity}.joblib"
    if path.exists():
        return joblib.load(path)
    predictions = fit_predict(spec, train_ids, test_ids, traces, frames)
    rows = [{"scenario": scenario, "candidate": spec["name"],
             "actual_cut_min": float(traces[scenario].time_min.iloc[-1]),
             "alarm_min": float(predictions[scenario]),
             "absolute_error_min": abs(float(predictions[scenario]) - float(traces[scenario].time_min.iloc[-1]))}
            for scenario in test_ids]
    result = pd.DataFrame(rows)
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(result, path)
    return result


def evaluate(traces: dict, output: Path, specs: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = frame_cache(traces, specs)
    cache = output / "real_cut_followup_cache"
    source = hashlib.sha256()
    for scenario in sorted(traces):
        source.update(str(scenario).encode())
        source.update(traces[scenario][["time_min", "blue"]].to_numpy(dtype="float64").tobytes())
    data_signature = source.hexdigest()
    outer_rows, individual_rows, selection_rows = [], [], []
    for outer in traces:
        train = tuple(i for i in traces if i != outer)
        inner_scores = []
        for spec in specs:
            inner_parts = []
            for validation in (tuple(train[k::3]) for k in range(3)):
                inner_train = tuple(i for i in train if i not in validation)
                inner_parts.append(cached_fold(spec, inner_train, validation, traces, frames, cache, data_signature))
            inner_scores.append(float(pd.concat(inner_parts).absolute_error_min.mean()))
        choice = int(np.argmin(inner_scores))
        chosen = specs[choice]
        result = cached_fold(chosen, train, (outer,), traces, frames, cache, data_signature).iloc[0].to_dict()
        result["inner_mae_min"] = inner_scores[choice]
        outer_rows.append(result)
        for index, spec in enumerate(specs):
            selection_rows.append({"outer_scenario": outer, "candidate": spec["name"],
                                   "inner_mae_min": inner_scores[index], "selected": index == choice})
            individual_rows.extend(cached_fold(spec, train, (outer,), traces, frames, cache,
                                               data_signature).to_dict("records"))
        pd.DataFrame(outer_rows).to_csv(output / "real_cut_followup_outer.csv", index=False)
        pd.DataFrame(individual_rows).to_csv(output / "real_cut_followup_individual.csv", index=False)
        pd.DataFrame(selection_rows).to_csv(output / "real_cut_followup_inner.csv", index=False)
        print(f"Externo {len(outer_rows)}/{len(traces)}: {outer} → {chosen['name']}", flush=True)
    outer = pd.DataFrame(outer_rows)
    individual = pd.DataFrame(individual_rows)
    ranking = individual.groupby("candidate", as_index=False).agg(
        mae_min=("absolute_error_min", "mean"), median_min=("absolute_error_min", "median"),
        max_min=("absolute_error_min", "max"))
    ranking = ranking.sort_values(["mae_min", "candidate"])
    ranking.to_csv(output / "real_cut_followup_ranking.csv", index=False)
    return outer, ranking


def plot(outer: pd.DataFrame, ranking: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    best = ranking.head(14).iloc[::-1]
    axes[0].barh(best.candidate, best.mae_min, color="#1971c2")
    axes[0].axvline(float(ranking.loc[ranking.candidate == "incumbent_ridge", "mae_min"].iloc[0]),
                    color="#e03131", ls="--", label="Ridge atual")
    axes[0].set(xlabel="MAE (min)", title="Métodos individuais (exploratório)")
    axes[0].legend()
    axes[1].scatter(outer.actual_cut_min, outer.alarm_min, color="#1971c2")
    low = min(outer.actual_cut_min.min(), outer.alarm_min.min()) - 1
    high = max(outer.actual_cut_min.max(), outer.alarm_min.max()) + 1
    axes[1].plot([low, high], [low, high], "k--")
    for row in outer.itertuples():
        axes[1].annotate(str(row.scenario), (row.actual_cut_min, row.alarm_min), xytext=(3, 3), textcoords="offset points")
    axes[1].set(xlabel="Última leitura (min)", ylabel="Alerta (min)", title="Seleção aninhada")
    fig.savefig(output / "real_cut_followup_summary.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def paired_comparison(output: Path) -> pd.DataFrame:
    individual = pd.read_csv(output / "real_cut_followup_individual.csv")
    prediction = individual.pivot(index="scenario", columns="candidate", values="alarm_min")
    actual = individual.drop_duplicates("scenario").set_index("scenario").actual_cut_min
    comparison = pd.DataFrame({
        "actual_cut_min": actual,
        "incumbent_alarm_min": prediction.incumbent_ridge,
        "linear_half_min_alarm_min": prediction["interpolate_linear_0.5_nogap"],
    })
    comparison["incumbent_error_min"] = abs(comparison.incumbent_alarm_min - comparison.actual_cut_min)
    comparison["linear_half_min_error_min"] = abs(comparison.linear_half_min_alarm_min - comparison.actual_cut_min)
    comparison["improvement_min"] = comparison.incumbent_error_min - comparison.linear_half_min_error_min
    comparison.to_csv(output / "real_cut_followup_paired.csv")
    rng = np.random.default_rng(824)
    improvements = comparison.improvement_min.to_numpy()
    indices = rng.integers(0, len(improvements), (10000, len(improvements)))
    means = improvements[indices].mean(axis=1)
    summary = pd.DataFrame([{
        "exploratory_mean_improvement_min": float(improvements.mean()),
        "bootstrap_95_low_min": float(np.quantile(means, .025)),
        "bootstrap_95_high_min": float(np.quantile(means, .975)),
        "improved_trials": int(sum(improvements > 0)),
        "worsened_trials": int(sum(improvements < 0)),
    }])
    summary.to_csv(output / "real_cut_followup_paired_summary.csv", index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=ROOT / "TestesReais09Setembro.xlsx")
    parser.add_argument("--output", type=Path, default=ROOT / "coalhada" / "output")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    traces, _ = load_traces(args.workbook)
    specs = specifications()
    print(f"{len(traces)} ensaios; {len(specs)} novos candidatos/controles", flush=True)
    outer, ranking = evaluate(traces, args.output, specs)
    plot(outer, ranking, args.output)
    paired = paired_comparison(args.output)
    incumbent = ranking.loc[ranking.candidate == "incumbent_ridge"].iloc[0]
    print(f"Seleção aninhada: MAE {outer.absolute_error_min.mean():.3f}, pior {outer.absolute_error_min.max():.3f}; "
          f"Ridge fixo: MAE {incumbent.mae_min:.3f}, pior {incumbent.max_min:.3f}", flush=True)
    print(ranking.to_string(index=False), flush=True)
    print(paired.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
