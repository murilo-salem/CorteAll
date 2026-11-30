"""Reproducible, group-held-out evaluation of committed cut alarms.

Run: python -m coalhada.analysis.real_cut_operational
The final reading is used as the reference cut time, never as a model input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.linear_model import HuberRegressor, LogisticRegression, QuantileRegressor, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.svm import SVR

from coalhada.analysis.real_cut_benchmark import FEATURES, ROOT, causal_despike, causal_features, event_index, fit_candidate
from coalhada.analysis.real_cut_extended import (
    SEQ_COLUMNS, _dtw, augment_trace, build_frame, mixup_trace,
)
from coalhada.data.real_blue import load_traces


MULTI = tuple(f"{stat}_{width:g}" for width in (1.0, 2.0, 3.0)
              for stat in ("rise", "slope", "volatility", "curvature"))
EVALUATION_VERSION = 2
PIECEWISE = ("time_after_8", "time_after_15", "rise_after_5", "rise_after_12",
             "phase_time_rise")
CLOCK = ("time_min",)
OPTICAL = tuple(column for column in FEATURES if column != "time_min")
FULL = FEATURES + MULTI


def multiscale_features(trace: pd.DataFrame) -> pd.DataFrame:
    """Compute each row strictly from readings available at that instant."""
    frame = causal_features(trace, 5)
    time_values = trace.time_min.to_numpy(dtype=float)
    signal = trace.blue.to_numpy(dtype=float)
    for width in (1.0, 2.0, 3.0):
        rises, slopes, variations, curvatures = [], [], [], []
        for end in range(len(trace)):
            begin = int(np.searchsorted(time_values[:end + 1], time_values[end] - width))
            indices = np.arange(begin, end + 1)
            local_t, local_y = time_values[indices], signal[indices]
            rise = float(local_y[-1] - local_y[0])
            duration = max(float(local_t[-1] - local_t[0]), 1e-8)
            slope = float(np.polyfit(local_t - local_t[0], local_y, 1)[0]) if len(indices) >= 2 else 0.0
            curvature = float(np.polyfit(local_t - local_t[0], local_y, 2)[0]) if len(indices) >= 3 else 0.0
            rises.append(rise)
            slopes.append(slope)
            variations.append(float(np.std(local_y)))
            curvatures.append(curvature)
        for stat, values in zip(("rise", "slope", "volatility", "curvature"),
                                (rises, slopes, variations, curvatures)):
            frame[f"{stat}_{width:g}"] = values
    return frame


def frame_for(trace: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    if feature_set == "phase":
        return build_frame(trace, phase=True)
    if feature_set in {"shape", "rocket", "neural", "rocket64"}:
        if feature_set == "rocket64":
            frame = build_frame(trace)
            sequences = frame[list(SEQ_COLUMNS)].to_numpy(dtype=float) / 20.0
            rng = np.random.default_rng(824)
            kernels = rng.normal(size=(64, 5))
            kernels -= kernels.mean(axis=1, keepdims=True)
            for k, kernel in enumerate(kernels):
                transformed = np.array([np.convolve(row, kernel, mode="valid") for row in sequences])
                frame[f"rocket64_{2*k:03d}"] = (transformed > 0).mean(axis=1)
                frame[f"rocket64_{2*k+1:03d}"] = transformed.max(axis=1)
            return frame
        return build_frame(trace, rocket=feature_set == "rocket")
    if feature_set == "piecewise":
        frame = causal_features(trace, 5)
        time_value = frame.time_min.to_numpy(dtype=float)
        rise = frame.delta_blue.to_numpy(dtype=float)
        frame["time_after_8"] = np.maximum(time_value - 8, 0)
        frame["time_after_15"] = np.maximum(time_value - 15, 0)
        frame["rise_after_5"] = np.maximum(rise - 5, 0)
        frame["rise_after_12"] = np.maximum(rise - 12, 0)
        frame["phase_time_rise"] = time_value * rise / 30
        return frame
    return multiscale_features(trace) if feature_set == "full" else causal_features(trace, 5)


def columns_for(spec: dict) -> list[str]:
    feature_set = spec.get("features", "base")
    if feature_set == "clock":
        return list(CLOCK)
    if feature_set == "optical":
        return list(OPTICAL)
    if feature_set == "full":
        return list(FULL)
    if feature_set == "phase":
        return list(FEATURES) + ["phase_amplitude", "phase_center", "phase_steepness", "phase_rmse"]
    if feature_set == "piecewise":
        return list(FEATURES) + list(PIECEWISE)
    if feature_set in {"shape", "neural"}:
        return ["time_min", "delta_blue", *SEQ_COLUMNS]
    if feature_set == "rocket":
        return ["time_min", "delta_blue", *(f"rocket_{k:02d}" for k in range(48))]
    if feature_set == "rocket64":
        return ["time_min", "delta_blue", *(f"rocket64_{k:03d}" for k in range(128))]
    return list(FEATURES)


def specifications(include_slow: bool = True) -> list[dict]:
    specs = [
        {"name": "clock_median", "model": "clock"},
        {"name": "legacy_ridge_all", "model": "legacy"},
    ]
    for features in ("clock", "optical", "base", "full"):
        for alpha in (0.1, 1.0, 10.0, 100.0):
            specs.append({"name": f"ridge_{features}_a{alpha:g}", "model": "ridge", "features": features, "alpha": alpha})
    for name, model, features in (
        ("huber_full", "huber", "full"),
        ("median_full", "median", "full"),
        ("spline_clock", "spline", "clock"),
        ("extra_full", "extra", "full"),
        ("boost_full", "boost", "full"),
        ("svr_full", "svr", "full"),
        ("knn_full", "knn", "full"),
        ("phase_ridge", "ridge", "phase"),
        ("piecewise_ridge", "ridge", "piecewise"),
        ("rocket_ridge", "ridge", "rocket"),
        ("rocket64_ridge", "ridge", "rocket64"),
        ("dtw_knn", "dtw", "shape"),
        ("gp_matern", "gp", "base"),
        ("mlp_16", "mlp", "base"),
    ):
        specs.append({"name": name, "model": model, "features": features})
    for preprocessing in ("despike4", "despike7", "ema03"):
        specs.append({"name": f"ridge_full_{preprocessing}", "model": "ridge", "features": "full", "alpha": 10.0, "preprocessing": preprocessing})
    for augmentation in ("duplicate", "amplitude", "noise", "noise_empirical", "dropout", "time_scale", "mixup"):
        specs.append({"name": f"ridge_aug_{augmentation}", "model": "ridge", "features": "base", "alpha": 1.0,
                      "augmentation": augmentation})
    for family, setting, value in (("onset", "threshold", 3.0), ("onset", "threshold", 5.0),
                                    ("peak", "fraction", 0.4), ("peak", "fraction", 0.6),
                                    ("plateau", "slope", 0.5), ("plateau", "slope", 1.0),
                                    ("beta", "beta", "fitted")):
        specs.append({"name": f"event_{family}_{value}", "model": "event", "family": family,
                      "window": 5, setting: value})
    specs.append({"name": "hazard_latched", "model": "hazard", "features": "base"})
    if not include_slow:
        specs = [s for s in specs if s["model"] not in {"gp", "dtw", "mlp", "median", "rocket"}]
    return specs


def prepared_traces(traces: dict[int, pd.DataFrame], preprocessing: str) -> dict[int, pd.DataFrame]:
    if preprocessing == "raw":
        return traces
    if preprocessing == "ema03":
        output = {}
        for scenario, trace in traces.items():
            result = trace.copy()
            raw = trace.blue.to_numpy(dtype=float)
            filtered = np.empty_like(raw)
            filtered[0] = raw[0]
            for index in range(1, len(raw)):
                filtered[index] = 0.3 * raw[index] + 0.7 * filtered[index - 1]
            result["blue"] = filtered
            output[scenario] = result
        return output
    floor = 4.0 if preprocessing == "despike4" else 7.0
    return {i: causal_despike(trace, floor)[0] for i, trace in traces.items()}


def training_rows(spec: dict, ids: tuple[int, ...], traces: dict, frames: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    columns = columns_for(spec)
    augmentation = spec.get("augmentation", "none")
    x_parts, y_parts, weights = [], [], []
    for scenario in ids:
        original = traces[scenario]
        variants = [original]
        if augmentation == "duplicate":
            variants.append(original)
        elif augmentation == "mixup":
            other = min((i for i in ids if i != scenario),
                        key=lambda i: abs(traces[i].time_min.iloc[-1] - original.time_min.iloc[-1]))
            if abs(traces[other].time_min.iloc[-1] - original.time_min.iloc[-1]) <= 3:
                variants.append(mixup_trace(original, traces[other]))
        elif augmentation == "noise_empirical":
            variants.append(empirical_noise_trace(original, 824 + scenario))
        elif augmentation != "none":
            variants.append(augment_trace(original, augmentation, 824 + scenario))
        for variant_index, variant in enumerate(variants):
            frame = frames[scenario] if variant_index == 0 else frame_for(variant, spec.get("features", "base"))
            if spec["model"] == "legacy":
                indices = np.arange(2, len(frame) - 1)
            else:
                indices = np.unique(np.linspace(2, len(frame) - 2, min(14, len(frame) - 3), dtype=int))
            if not len(indices):
                continue
            x_parts.append(frame.iloc[indices][columns].to_numpy(dtype=float))
            y_parts.append(float(variant.time_min.iloc[-1]) - frame.time_min.iloc[indices].to_numpy(dtype=float))
            weights.append(np.full(len(indices), 1.0 / (len(ids) * len(variants) * len(indices))))
    x = np.concatenate(x_parts)
    y = np.concatenate(y_parts)
    w = np.concatenate(weights) * len(x)
    return x, y, w


def empirical_noise_trace(trace: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Correlated perturbation scaled from this training trial, excluding its endpoint."""
    result = trace.copy().reset_index(drop=True)
    raw = trace.blue.iloc[:-1].to_numpy(dtype=float)
    residual = raw[1:-1] - (raw[:-2] + raw[2:]) / 2
    center = float(np.median(residual))
    sigma = float(np.clip(1.4826 * np.median(np.abs(residual - center)), 0.05, 2.0))
    rng = np.random.default_rng(seed)
    innovations = rng.normal(0, sigma, len(result))
    noise = np.empty(len(result))
    noise[0] = innovations[0]
    for index in range(1, len(result)):
        noise[index] = 0.5 * noise[index - 1] + innovations[index]
    result["blue"] = result.blue.to_numpy(dtype=float) + noise
    return result


def build_estimator(spec: dict):
    model = spec["model"]
    if model == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=spec.get("alpha", 10.0)))
    if model == "huber":
        return make_pipeline(StandardScaler(), HuberRegressor(alpha=10, max_iter=1000))
    if model == "median":
        return make_pipeline(StandardScaler(), QuantileRegressor(quantile=0.5, alpha=0.1, solver="highs"))
    if model == "spline":
        return make_pipeline(SplineTransformer(n_knots=5, degree=2), Ridge(alpha=10))
    if model == "extra":
        return ExtraTreesRegressor(n_estimators=80, min_samples_leaf=3, max_features=0.8, n_jobs=1, random_state=824)
    if model == "boost":
        return HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=7, min_samples_leaf=8, l2_regularization=3, random_state=824)
    if model == "svr":
        return make_pipeline(StandardScaler(), SVR(C=10, epsilon=0.5))
    if model == "knn":
        return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5, weights="distance"))
    if model == "gp":
        return make_pipeline(StandardScaler(), GaussianProcessRegressor(kernel=Matern(nu=1.5) + WhiteKernel(noise_level=0.5),
                             alpha=0.1, normalize_y=True, n_restarts_optimizer=0, random_state=824))
    if model == "mlp":
        return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(16,), alpha=1, max_iter=1200,
                             early_stopping=True, validation_fraction=0.15, n_iter_no_change=30, random_state=824))
    raise ValueError(model)


def dtw_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    shape_train = x_train[:, 2::2] / 20
    answers = []
    for row in x_test:
        shape = row[2::2] / 20
        distances = np.array([_dtw(shape, other) + 0.02 * abs(row[0] - training[0])
                              for other, training in zip(shape_train, x_train)])
        best = np.argsort(distances)[:3]
        answers.append(float(np.average(y_train[best], weights=1 / (distances[best] + 0.01))))
    return np.asarray(answers)


def fit_and_forecast(spec: dict, train_ids: tuple[int, ...], test_ids: tuple[int, ...], traces: dict,
                     frame_cache: dict) -> dict[int, np.ndarray]:
    prep = spec.get("preprocessing", "raw")
    prepared = prepared_traces(traces, prep)
    fallback = float(np.median([traces[i].time_min.iloc[-1] for i in train_ids]))
    if spec["model"] == "clock":
        return {i: np.full(len(traces[i]) - 1, fallback) for i in test_ids}
    if spec["model"] == "event":
        old_spec = {"name": spec["name"], "family": spec["family"], "window": 5,
                    **{key: spec[key] for key in ("threshold", "fraction", "slope", "beta") if key in spec}}
        cache = {5: {i: frame_cache[("raw", "base", i)] for i in traces}}
        artifact = fit_candidate(old_spec, train_ids, traces, cache)
        answer = {}
        for scenario in test_ids:
            frame = cache[5][scenario]
            proposed = np.full(len(frame) - 1, fallback)
            for index in range(3, len(proposed)):
                event = event_index(frame, old_spec, index)
                if event is None or not artifact["has_event_calibration"]:
                    continue
                event_time = float(frame.time_min.iloc[event])
                proposed[index] = event_time * artifact["factor"] if spec["family"] == "beta" else event_time + artifact["lag_min"]
            answer[scenario] = proposed
        return answer
    if spec["model"] == "legacy":
        base = {"name": "ridge_w5_a1", "family": "ridge", "window": 5, "alpha": 1.0}
        cache = {5: {i: frame_cache[("raw", "base", i)] for i in traces}}
        artifact = fit_candidate(base, train_ids, traces, cache)
        return {i: np.r_[np.full(2, fallback),
                         traces[i].time_min.iloc[2:-1].to_numpy() + artifact["model"].predict(
                             cache[5][i].iloc[2:-1][list(FEATURES)])] for i in test_ids}
    feature_set = spec.get("features", "base")
    frames = {i: frame_cache[(prep, feature_set, i)] for i in traces}
    x, y, w = training_rows(spec, train_ids, prepared, frames)
    if spec["model"] == "hazard":
        y = (y <= 1.5).astype(int)
        estimator = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000))
        estimator.fit(x, y)
    else:
        estimator = None if spec["model"] == "dtw" else build_estimator(spec)
    if estimator is not None and spec["model"] != "hazard":
        if spec["model"] in {"ridge", "huber", "median", "spline", "extra", "boost"}:
            if hasattr(estimator, "steps"):
                estimator.fit(x, y, **{f"{estimator.steps[-1][0]}__sample_weight": w})
            else:
                estimator.fit(x, y, sample_weight=w)
        else:
            estimator.fit(x, y)
    predictions = {}
    for scenario in test_ids:
        frame = frames[scenario]
        indices = np.arange(2, len(frame) - 1)
        answer = np.full(len(frame) - 1, fallback)
        if len(indices):
            test_x = frame.iloc[indices][columns_for(spec)].to_numpy(dtype=float)
            if spec["model"] == "hazard":
                answer[indices] = estimator.predict_proba(test_x)[:, 1]
            else:
                remaining = dtw_predict(x, y, test_x) if estimator is None else estimator.predict(test_x)
                answer[indices] = frame.time_min.iloc[indices].to_numpy(dtype=float) + remaining
        if spec["model"] == "hazard":
            answer[:2] = 0.0
        predictions[scenario] = answer
    return predictions


@dataclass(frozen=True)
class Alarm:
    committed_at_min: float | None
    alarm_min: float | None
    status: str


def replay_committed(trace: pd.DataFrame, forecasts: np.ndarray, policy: dict, *,
                     exclude_last: bool = True, clock_min: float | None = None) -> Alarm:
    """Clock events fire independently of future sensor readings after commitment."""
    times = trace.time_min.iloc[:-1 if exclude_last else None].to_numpy(dtype=float)
    if len(times) != len(forecasts):
        raise ValueError("Uma previsão por leitura disponível, excluindo a leitura final.")
    if len(times) == 0:
        return Alarm(None, None, "unobservable")
    current_clock = float((trace.time_min.iloc[-1] if exclude_last else times[-1]) if clock_min is None else clock_min)
    if current_clock < times[-1]:
        raise ValueError("O relógio não pode anteceder a última leitura disponível.")
    mode = policy["mode"]
    deadline = policy.get("deadline", None)
    recent: list[float] = []
    for index, now in enumerate(times):
        estimate = float(forecasts[index])
        if not np.isfinite(estimate):
            continue
        recent.append(estimate)
        commit = False
        commit_time = now
        if mode == "freeze" and deadline is not None and now >= deadline:
            # A timer at the exact horizon uses the most recent available reading.
            prior = np.flatnonzero(times[:index + 1] < deadline)
            if not len(prior):
                continue
            commit_time = float(deadline)
            estimate = float(forecasts[prior[-1]])
            commit = True
        elif mode == "stable" and now >= policy.get("minimum", 5.0) and len(recent) >= 3:
            commit = max(recent[-3:]) - min(recent[-3:]) <= policy["tolerance"]
        elif mode == "remaining" and len(recent) >= 2:
            limit = policy["threshold"]
            commit = all(recent[-k] - times[index - k + 1] <= limit for k in (1, 2))
        if not commit and deadline is not None and now >= deadline and mode != "freeze":
            prior = np.flatnonzero(times[:index + 1] < deadline)
            if len(prior):
                commit_time = float(deadline)
                estimate = float(forecasts[prior[-1]])
                commit = True
        if commit:
            alarm = max(commit_time, estimate)
            return Alarm(commit_time, alarm, "fired" if alarm <= current_clock else "scheduled")
    if deadline is not None and times[-1] < deadline <= current_clock:
        # A configured deadline can fire without another sensor reading.
        prior = np.flatnonzero(times < deadline)
        if len(prior):
            estimate = float(forecasts[prior[-1]])
            if np.isfinite(estimate):
                alarm = max(float(deadline), estimate)
                return Alarm(float(deadline), alarm, "fired" if alarm <= current_clock else "scheduled")
    return Alarm(None, None, "unobservable" if exclude_last else "observing")


def fit_operational_baseline(traces: dict[int, pd.DataFrame]) -> dict:
    """Fit the retained Ridge and bind a nonrevisable 15-minute commitment."""
    spec = {"name": "ridge_w5_a1", "family": "ridge", "window": 5, "alpha": 1.0}
    cache = {5: {i: causal_features(trace, 5) for i, trace in traces.items()}}
    return {"version": 1, "model": fit_candidate(spec, tuple(traces), traces, cache),
            "policy": {"name": "freeze_15", "mode": "freeze", "deadline": 15.0},
            "reference": "Agregado de dados; última leitura por cenário"}


def predict_live(prefix: pd.DataFrame, artifact: dict, *, clock_min: float | None = None) -> Alarm:
    """Return the committed alert state for all readings received so far.

    Call again as the clock advances, even when no new sensor reading arrives.
    Once committed, additional readings cannot change the alert time.
    """
    if len(prefix) == 0 or not {"time_min", "blue"}.issubset(prefix):
        raise ValueError("O prefixo requer colunas time_min e blue e ao menos uma leitura.")
    t = prefix.time_min.to_numpy(dtype=float)
    b = prefix.blue.to_numpy(dtype=float)
    if not np.isfinite(t).all() or not np.isfinite(b).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Tempo e Blue precisam ser finitos; tempo estritamente crescente.")
    model = artifact["model"]
    frame = causal_features(prefix, 5)
    fallback = float(model["fallback_min"])
    forecasts = np.full(len(prefix), fallback)
    if len(prefix) > 2:
        indices = np.arange(2, len(prefix))
        forecasts[indices] = t[indices] + model["model"].predict(frame.iloc[indices][list(FEATURES)])
    return replay_committed(prefix, forecasts, artifact["policy"], exclude_last=False, clock_min=clock_min)


@dataclass
class OperationalAlarmSession:
    """Stateful stream interface: clock ticks commit first, then readings arrive."""

    artifact: dict
    clock_min: float = 0.0
    committed_at_min: float | None = None
    alarm_min: float | None = None

    def __post_init__(self):
        self._readings: list[tuple[float, float]] = []

    def state(self) -> Alarm:
        if self.alarm_min is None:
            return Alarm(None, None, "observing")
        return Alarm(self.committed_at_min, self.alarm_min,
                     "fired" if self.clock_min >= self.alarm_min else "scheduled")

    def advance_clock(self, minute: float) -> Alarm:
        minute = float(minute)
        if not np.isfinite(minute) or minute < self.clock_min:
            raise ValueError("O relógio deve ser finito e não pode retroceder.")
        deadline = float(self.artifact["policy"]["deadline"])
        if self.alarm_min is None and self.clock_min <= deadline <= minute and self._readings:
            prefix = pd.DataFrame(self._readings, columns=["time_min", "blue"])
            committed = predict_live(prefix, self.artifact, clock_min=deadline)
            self.committed_at_min, self.alarm_min = committed.committed_at_min, committed.alarm_min
        self.clock_min = minute
        return self.state()

    def ingest(self, minute: float, blue: float) -> Alarm:
        minute, blue = float(minute), float(blue)
        if not np.isfinite(minute) or not np.isfinite(blue) or minute < self.clock_min:
            raise ValueError("Leitura deve ser finita e não pode chegar antes do relógio atual.")
        if self._readings and minute <= self._readings[-1][0]:
            raise ValueError("Tempos de leitura precisam crescer estritamente.")
        self.advance_clock(minute)
        self._readings.append((minute, blue))
        return self.state()


def policies() -> list[dict]:
    result = [{"name": f"freeze_{h:g}", "mode": "freeze", "deadline": h} for h in (5.0, 10.0, 12.5, 15.0)]
    result += [{"name": f"stable_{tol:g}", "mode": "stable", "tolerance": tol, "minimum": 5.0, "deadline": 15.0}
               for tol in (0.25, 0.5, 1.0)]
    result += [{"name": f"remaining_{h:g}", "mode": "remaining", "threshold": h, "deadline": 15.0}
               for h in (1.0, 2.0, 3.0)]
    result += [{"name": "remaining_2_late", "mode": "remaining", "threshold": 2.0}]
    result += [{"name": "hazard_first", "mode": "hazard", "deadline": 15.0},
               {"name": "hazard_first_late", "mode": "hazard"}]
    return result


def replay_hazard(trace: pd.DataFrame, probabilities: np.ndarray, *, deadline: float | None,
                  fallback: float) -> Alarm:
    times = trace.time_min.iloc[:-1].to_numpy(dtype=float)
    for index, now in enumerate(times):
        if deadline is not None and now >= deadline:
            prior = np.flatnonzero(times[:index + 1] < deadline)
            if len(prior):
                return Alarm(deadline, max(deadline, fallback), "fired" if max(deadline, fallback) <= times[-1] else "clock_after_last_input")
        if probabilities[index] >= 0.5:
            alarm = float(now + 0.75)
            return Alarm(float(now), alarm, "fired" if alarm <= times[-1] else "clock_after_last_input")
    if deadline is not None and len(times) and times[-1] < deadline:
        return Alarm(deadline, max(deadline, fallback), "clock_after_last_input")
    return Alarm(None, None, "unobservable")


def score_rows(spec: dict, train_ids: tuple[int, ...], test_ids: tuple[int, ...], traces: dict,
               frame_cache: dict, policies_list: list[dict]) -> list[dict]:
    forecasts = fit_and_forecast(spec, train_ids, test_ids, traces, frame_cache)
    fallback = float(np.median([traces[i].time_min.iloc[-1] for i in train_ids]))
    rows = []
    for scenario in test_ids:
        actual = float(traces[scenario].time_min.iloc[-1])
        for policy in policies_list:
            if spec["model"] == "hazard":
                if policy["mode"] != "hazard":
                    continue
                alarm = replay_hazard(traces[scenario], forecasts[scenario], deadline=policy.get("deadline"), fallback=fallback)
            else:
                if policy["mode"] == "hazard":
                    continue
                alarm = replay_committed(traces[scenario], forecasts[scenario], policy)
            rows.append({"scenario": scenario, "candidate": spec["name"], "policy": policy["name"],
                         "actual_cut_min": actual, "committed_at_min": alarm.committed_at_min,
                         "alarm_min": alarm.alarm_min, "status": alarm.status,
                         "signed_error_min": None if alarm.alarm_min is None else alarm.alarm_min - actual,
                         "absolute_error_min": None if alarm.alarm_min is None else abs(alarm.alarm_min - actual)})
    return rows


def build_frame_cache(traces: dict, specs: list[dict]) -> dict:
    needed = {("raw", "base")}
    needed |= {(s.get("preprocessing", "raw"), s.get("features", "base")) for s in specs}
    prepared = {pre: prepared_traces(traces, pre) for pre, _ in needed}
    return {(pre, features, scenario): frame_for(trace, features)
            for pre, features in needed for scenario, trace in prepared[pre].items()}


def fold_rows(spec: dict, train: tuple[int, ...], validation: tuple[int, ...], traces: dict,
              frame_cache: dict, policy_list: list[dict], cache_dir: Path) -> pd.DataFrame:
    token = hashlib.sha256(json.dumps({"version": EVALUATION_VERSION, "spec": spec, "train": train, "validation": validation,
                                       "policies": policy_list}, sort_keys=True).encode()).hexdigest()[:20]
    path = cache_dir / f"{token}.joblib"
    if path.exists():
        return joblib.load(path)
    result = pd.DataFrame(score_rows(spec, train, validation, traces, frame_cache, policy_list))
    cache_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(result, path)
    return result


def nested_experiment(traces: dict, specs: list[dict], output: Path, *, seconds: float = 14400) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ids = tuple(traces)
    policy_list = policies()
    frame_cache = build_frame_cache(traces, specs)
    cache_dir = output / "real_cut_operational_cache"
    start = time.monotonic()
    outer_rows, inner_rows, individual_rows = [], [], []
    for outer_index, outer in enumerate(ids):
        train_ids = tuple(i for i in ids if i != outer)
        folds = [tuple(train_ids[k::3]) for k in range(3)]
        scores = []
        for spec in specs:
            grouped = []
            for validation in folds:
                inner_train = tuple(i for i in train_ids if i not in validation)
                grouped.append(fold_rows(spec, inner_train, validation, traces, frame_cache, policy_list, cache_dir))
            scored = pd.concat(grouped, ignore_index=True)
            scores.append(scored)
        inner = pd.concat(scores, ignore_index=True)
        ranking = inner.loc[~inner.policy.str.endswith("_late")].groupby(["candidate", "policy"], sort=False).absolute_error_min.mean()
        selected = ranking.idxmin()
        inner_rows.append({"outer_scenario": outer, "candidate": selected[0], "policy": selected[1], "inner_mae_min": ranking.min()})
        selected_spec = next(s for s in specs if s["name"] == selected[0])
        selected_policy = next(p for p in policy_list if p["name"] == selected[1])
        selected_row = fold_rows(selected_spec, train_ids, (outer,), traces, frame_cache, [selected_policy], cache_dir).iloc[0].to_dict()
        selected_row.update({"outer_scenario": outer, "inner_mae_min": ranking.min()})
        outer_rows.append(selected_row)
        for spec in specs:
            individual_rows.extend(fold_rows(spec, train_ids, (outer,), traces, frame_cache, policy_list, cache_dir).to_dict("records"))
        pd.DataFrame(outer_rows).to_csv(output / "real_cut_operational_outer.csv", index=False)
        pd.DataFrame(inner_rows).to_csv(output / "real_cut_operational_selection.csv", index=False)
        pd.DataFrame(individual_rows).to_csv(output / "real_cut_operational_individual.csv", index=False)
        print(f"Externo {outer_index + 1}/{len(ids)}: cenário {outer}, {selected[0]} + {selected[1]}; {time.monotonic()-start:.0f}s", flush=True)
        if time.monotonic() - start > seconds and outer_index + 1 < len(ids):
            print("Limite de tempo atingido: resultados parciais persistidos; execute novamente para retomar.", flush=True)
            break
    return pd.DataFrame(outer_rows), pd.DataFrame(inner_rows), pd.DataFrame(individual_rows)


def summarize(outer: pd.DataFrame, individual: pd.DataFrame, output: Path) -> pd.DataFrame:
    grouped = individual.groupby(["candidate", "policy"], sort=False).agg(
        n=("scenario", "count"), coverage=("alarm_min", lambda x: x.notna().mean()),
        mae_min=("absolute_error_min", "mean"), median_error_min=("absolute_error_min", "median"),
        max_error_min=("absolute_error_min", "max"), signed_bias_min=("signed_error_min", "mean"),
        within_half=("absolute_error_min", lambda x: (x <= 0.5).mean()),
        within_one=("absolute_error_min", lambda x: (x <= 1).mean()),
        within_two=("absolute_error_min", lambda x: (x <= 2).mean()),
    ).reset_index().sort_values(["coverage", "mae_min"], ascending=[False, True])
    grouped.to_csv(output / "real_cut_operational_ranking.csv", index=False)
    return grouped


def finalize_recommendation(traces: dict, outer: pd.DataFrame, ranking: pd.DataFrame, output: Path) -> dict:
    """Package the stable Ridge policy when the broad selector fails the paired gate."""
    incumbent = ranking.loc[(ranking.candidate == "legacy_ridge_all") & (ranking.policy == "freeze_15")].iloc[0]
    complete = len(outer) == len(traces)
    improved = (complete and outer.absolute_error_min.mean() < incumbent.mae_min
                and outer.absolute_error_min.max() <= incumbent.max_error_min)
    decision = {"evaluation_complete": complete, "selector_accepted": improved,
                "selector_mae_min": float(outer.absolute_error_min.mean()) if complete else None,
                "selector_max_error_min": float(outer.absolute_error_min.max()) if complete else None,
                "incumbent_mae_min": float(incumbent.mae_min),
                "incumbent_max_error_min": float(incumbent.max_error_min),
                "recommended": "legacy_ridge_all + freeze_15" if not improved else "selector_requires_packaging"}
    pd.DataFrame([decision]).to_csv(output / "real_cut_operational_decision.csv", index=False)
    # The current study does not meet the gate. Keep a usable, causal model
    # even if an incomplete or future selector would require separate packaging.
    artifact = fit_operational_baseline(traces)
    joblib.dump(artifact, output / "real_cut_operational_model.joblib")
    return decision


def plot_results(outer: pd.DataFrame, individual: pd.DataFrame, ranking: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    fixed = ranking.loc[(ranking.policy == "freeze_15") & (ranking.coverage == 1)].head(10).iloc[::-1]
    axes[0].barh(fixed.candidate, fixed.mae_min, color="#1971c2")
    axes[0].set(xlabel="MAE (min)", title="Modelos com compromisso aos 15 min")
    baseline = individual.loc[(individual.candidate == "legacy_ridge_all") &
                              (individual.policy == "freeze_15")][["scenario", "absolute_error_min"]]
    comparison = outer.merge(baseline.rename(columns={"absolute_error_min": "baseline_error_min"}), on="scenario")
    positions = np.arange(len(comparison))
    axes[1].bar(positions - 0.2, comparison.baseline_error_min, width=0.4, label="Ridge fixo")
    axes[1].bar(positions + 0.2, comparison.absolute_error_min, width=0.4, label="Seleção interna")
    axes[1].set(xticks=positions, xticklabels=comparison.scenario.astype(str), xlabel="Cenário",
                ylabel="Erro absoluto (min)", title="Previsões externas por ensaio")
    axes[1].legend(fontsize=8)
    late = ranking.loc[ranking.policy.str.endswith("_late")].dropna(subset=["mae_min"])
    axes[2].scatter(late.coverage, late.mae_min, s=24, alpha=0.7)
    axes[2].set(xlim=(-0.03, 1.03), xlabel="Cobertura observável", ylabel="MAE condicional (min)",
                title="Políticas tardias: erro × cobertura")
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle("Alarmes de corte com tempo confirmado; última leitura como referência")
    fig.savefig(output / "real_cut_operational_summary.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def save_baseline_forecast_paths(traces: dict, output: Path) -> pd.DataFrame:
    """Causal held-out forecasts at every available reading, before the label."""
    spec = {"name": "legacy_ridge_all", "model": "legacy"}
    cache = build_frame_cache(traces, [spec])
    rows = []
    for scenario, trace in traces.items():
        train = tuple(i for i in traces if i != scenario)
        predictions = fit_and_forecast(spec, train, (scenario,), traces, cache)[scenario]
        for index, predicted in enumerate(predictions):
            rows.append({"scenario": scenario, "reading_index": index,
                         "time_min": float(trace.time_min.iloc[index]),
                         "predicted_cut_min": float(predicted),
                         "actual_cut_min": float(trace.time_min.iloc[-1]),
                         "absolute_forecast_error_min": abs(float(predicted) - float(trace.time_min.iloc[-1]))})
    result = pd.DataFrame(rows)
    result.to_csv(output / "real_cut_operational_forecasts.csv", index=False)
    fig, axes = plt.subplots(5, 3, figsize=(15, 17), constrained_layout=True)
    for ax, (scenario, group) in zip(axes.flat, result.groupby("scenario", sort=True)):
        ax.plot(group.time_min, group.predicted_cut_min, color="#1971c2", lw=1.4, label="Estimativa até agora")
        ax.axhline(group.actual_cut_min.iloc[0], color="#e03131", ls="--", label="Última leitura")
        ax.axvline(15, color="#2f9e44", ls=":", label="Compromisso")
        ax.set(title=f"Cenário {scenario}", xlabel="Tempo observado (min)", ylabel="Corte previsto (min)")
        ax.grid(alpha=0.2)
    axes.flat[0].legend(fontsize=8)
    fig.savefig(output / "real_cut_operational_forecast_paths.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=ROOT / "TestesReais09Setembro.xlsx")
    parser.add_argument("--output", type=Path, default=ROOT / "coalhada" / "output")
    parser.add_argument("--hours", type=float, default=4.0)
    parser.add_argument("--fast", action="store_true", help="Omit the most expensive exploratory models")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    traces, inferred = load_traces(args.workbook)
    specs = specifications(include_slow=not args.fast)
    print(f"{len(traces)} ensaios, {len(specs)} modelos, {len(policies())} políticas, {inferred} tempos inferidos", flush=True)
    outer, _, individual = nested_experiment(traces, specs, args.output, seconds=args.hours * 3600)
    ranking = summarize(outer, individual, args.output)
    decision = finalize_recommendation(traces, outer, ranking, args.output)
    plot_results(outer, individual, ranking, args.output)
    save_baseline_forecast_paths(traces, args.output)
    if len(outer) == len(traces):
        print(f"Validação aninhada corrigida: MAE={outer.absolute_error_min.mean():.3f} min, "
              f"mediana={outer.absolute_error_min.median():.3f}, pior={outer.absolute_error_min.max():.3f}", flush=True)
    else:
        print(f"Incompleto: {len(outer)}/{len(traces)} ensaios; sem pontuação final.", flush=True)
    print(ranking.head(10).to_string(index=False), flush=True)
    print(f"Recomendação: {decision['recommended']}", flush=True)


if __name__ == "__main__":
    main()
