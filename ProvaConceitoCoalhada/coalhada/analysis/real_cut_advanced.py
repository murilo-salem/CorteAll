"""Advanced grouped search for a sub-minute operational cut estimate.

Compares observation deadlines, functional representations and nonlinear
regressors with leave-one-trial-out outer / grouped 3-fold inner evaluation.
Every test prediction uses only readings strictly before its deadline and
excludes the trial's last reading, which is used solely as the target.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.compose import TransformedTargetRegressor

from coalhada.analysis.real_cut_benchmark import FEATURES, ROOT
from coalhada.analysis.real_cut_followup import frame_for
from coalhada.analysis.real_cut_operational import build_frame_cache, fit_and_forecast, replay_committed
from coalhada.data.real_blue import load_traces


REPRS = {"native": "base", "linear": "interpolate_linear_0.5_nogap",
         "pchip": "interpolate_pchip_0.5_nogap"}


def candidates() -> list[dict]:
    specs = []
    for horizon in (15.0, 16.0, 17.0, 18.0):
        specs.append({"name": f"control_{horizon:g}", "family": "control", "horizon": horizon})
        for representation in REPRS:
            for alpha in (1.0, 10.0):
                specs.append({"name": f"pooled_{representation}_{horizon:g}_a{alpha:g}",
                              "family": "ridge", "mode": "pooled", "representation": representation,
                              "horizon": horizon, "alpha": alpha})
        for representation in ("native", "linear"):
            for width in (4.0, 8.0):
                specs.append({"name": f"local_{representation}_{horizon:g}_w{width:g}",
                              "family": "ridge", "mode": "local", "representation": representation,
                              "horizon": horizon, "alpha": 10.0, "width": width})
            for alpha in (10.0, 100.0):
                specs.append({"name": f"fixed_ridge_{representation}_{horizon:g}_a{alpha:g}",
                              "family": "ridge", "mode": "fixed", "representation": representation,
                              "horizon": horizon, "alpha": alpha})
            for components in (2, 4):
                specs.append({"name": f"pls_{representation}_{horizon:g}_c{components}",
                              "family": "pls", "mode": "fixed", "representation": representation,
                              "horizon": horizon, "components": components})
            for gamma, alpha in ((0.002, 0.1), (0.002, 0.5), (0.02, 0.1),
                                 (0.02, 0.5), (0.2, 0.5)):
                specs.append({"name": f"krr_{representation}_{horizon:g}_g{gamma:g}_a{alpha:g}",
                              "family": "krr", "mode": "fixed", "representation": representation,
                              "horizon": horizon, "gamma": gamma, "alpha": alpha})
            for c in (1.0, 10.0):
                specs.append({"name": f"svr_{representation}_{horizon:g}_c{c:g}",
                              "family": "svr", "mode": "fixed", "representation": representation,
                              "horizon": horizon, "c": c})
            for length_scale in (3.0, 10.0):
                specs.append({"name": f"gp_{representation}_{horizon:g}_l{length_scale:g}", "family": "gp",
                              "mode": "fixed", "representation": representation, "horizon": horizon,
                              "length_scale": length_scale})
    return specs


def frame_cache(traces: dict) -> dict:
    return {(representation, scenario): frame_for(trace, feature_set)
            for representation, feature_set in REPRS.items() for scenario, trace in traces.items()}


def eligible_index(trace: pd.DataFrame, horizon: float) -> int:
    indices = np.flatnonzero(trace.time_min.to_numpy(dtype=float)[:-1] < horizon)
    if len(indices) < 3:
        raise ValueError("O prazo requer pelo menos três leituras anteriores.")
    return int(indices[-1])


def training_indices(trace: pd.DataFrame, spec: dict) -> np.ndarray:
    length = len(trace)
    mode = spec["mode"]
    if mode == "fixed":
        return np.array([eligible_index(trace, spec["horizon"])])
    if mode == "pooled":
        return np.unique(np.linspace(2, length - 2, min(14, length - 3), dtype=int))
    time = trace.time_min.to_numpy(dtype=float)
    candidate = np.flatnonzero((time[:-1] >= spec["horizon"] - spec["width"])
                               & (time[:-1] < spec["horizon"] + 3))
    candidate = candidate[candidate >= 2]
    return candidate if len(candidate) else np.array([eligible_index(trace, spec["horizon"])])


def estimator(spec: dict):
    family = spec["family"]
    if family == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=spec["alpha"]))
    if family == "pls":
        return make_pipeline(StandardScaler(), PLSRegression(n_components=spec["components"], scale=False))
    if family == "krr":
        model = make_pipeline(StandardScaler(), KernelRidge(alpha=spec["alpha"], kernel="rbf",
                                                           gamma=spec["gamma"]))
        return TransformedTargetRegressor(regressor=model, transformer=StandardScaler())
    if family == "svr":
        return make_pipeline(StandardScaler(), SVR(C=spec["c"], epsilon=0.4, gamma="scale"))
    if family == "gp":
        kernel = ConstantKernel(1.0, constant_value_bounds="fixed") * Matern(length_scale=spec["length_scale"],
                 length_scale_bounds="fixed", nu=1.5) + WhiteKernel(0.1, noise_level_bounds="fixed")
        return make_pipeline(StandardScaler(), GaussianProcessRegressor(kernel=kernel, optimizer=None,
                                                                         normalize_y=True, alpha=0.05))
    raise ValueError(family)


def predict(spec: dict, train_ids: tuple[int, ...], test_ids: tuple[int, ...], traces: dict,
            frames: dict, control_cache: dict) -> dict[int, float]:
    horizon = spec["horizon"]
    if spec["family"] == "control":
        base = {"name": "legacy_ridge_all", "model": "legacy"}
        paths = fit_and_forecast(base, train_ids, test_ids, traces, control_cache)
        return {i: float(replay_committed(traces[i], paths[i], {"mode": "freeze", "deadline": horizon}).alarm_min)
                for i in test_ids}
    representation = spec["representation"]
    x_parts, y_parts, weights = [], [], []
    for scenario in train_ids:
        trace = traces[scenario]
        frame = frames[(representation, scenario)]
        indices = training_indices(trace, spec)
        x_parts.append(frame.iloc[indices][list(FEATURES)].to_numpy(dtype=float))
        labels = np.full(len(indices), float(trace.time_min.iloc[-1]))
        if spec["mode"] != "fixed":
            labels -= trace.time_min.iloc[indices].to_numpy(dtype=float)
        y_parts.append(labels)
        weights.extend([1.0 / len(indices)] * len(indices))
    x = np.vstack(x_parts)
    y = np.concatenate(y_parts)
    model = estimator(spec)
    kwargs = {"ridge__sample_weight": np.asarray(weights) * len(train_ids)} if spec["family"] == "ridge" else {}
    model.fit(x, y, **kwargs)
    predictions = {}
    for scenario in test_ids:
        trace = traces[scenario]
        index = eligible_index(trace, horizon)
        row = frames[(representation, scenario)].iloc[[index]][list(FEATURES)].to_numpy(dtype=float)
        prediction = float(np.asarray(model.predict(row)).ravel()[0])
        if spec["mode"] != "fixed":
            prediction += float(trace.time_min.iloc[index])
        predictions[scenario] = max(horizon, prediction)
    return predictions


def cached_score(spec: dict, train: tuple[int, ...], test: tuple[int, ...], traces: dict,
                 frames: dict, control_cache: dict, cache: Path, signature: str) -> pd.DataFrame:
    key = hashlib.sha256(json.dumps({"version": 2, "data": signature, "spec": spec,
                                     "train": train, "test": test}, sort_keys=True).encode()).hexdigest()[:24]
    path = cache / f"{key}.joblib"
    if path.exists():
        return joblib.load(path)
    forecast = predict(spec, train, test, traces, frames, control_cache)
    rows = [{"scenario": i, "candidate": spec["name"], "actual_cut_min": float(traces[i].time_min.iloc[-1]),
             "alarm_min": forecast[i], "absolute_error_min": abs(forecast[i] - float(traces[i].time_min.iloc[-1]))}
            for i in test]
    result = pd.DataFrame(rows)
    cache.mkdir(parents=True, exist_ok=True)
    joblib.dump(result, path)
    return result


def evaluate(traces: dict, output: Path, specs: list[dict]):
    frames = frame_cache(traces)
    control_spec = {"name": "legacy_ridge_all", "model": "legacy"}
    control_cache = build_frame_cache(traces, [control_spec])
    digest = hashlib.sha256()
    for i in traces:
        digest.update(str(i).encode())
        digest.update(traces[i][["time_min", "blue"]].to_numpy(dtype="float64").tobytes())
    signature = digest.hexdigest()
    cache = output / "real_cut_advanced_cache"
    outer_rows, individual_rows, selection_rows = [], [], []
    for outer in traces:
        train = tuple(i for i in traces if i != outer)
        scores = []
        for spec in specs:
            folds = [tuple(train[k::3]) for k in range(3)]
            parts = []
            for validation in folds:
                inner_train = tuple(i for i in train if i not in validation)
                parts.append(cached_score(spec, inner_train, validation, traces, frames,
                                          control_cache, cache, signature))
            scores.append(float(pd.concat(parts).absolute_error_min.mean()))
        choice = int(np.argmin(scores))
        selected = specs[choice]
        result = cached_score(selected, train, (outer,), traces, frames, control_cache, cache, signature).iloc[0].to_dict()
        result["inner_mae_min"] = scores[choice]
        outer_rows.append(result)
        for j, spec in enumerate(specs):
            selection_rows.append({"outer_scenario": outer, "candidate": spec["name"],
                                   "inner_mae_min": scores[j], "selected": j == choice})
            individual_rows.extend(cached_score(spec, train, (outer,), traces, frames,
                                                control_cache, cache, signature).to_dict("records"))
        pd.DataFrame(outer_rows).to_csv(output / "real_cut_advanced_outer.csv", index=False)
        pd.DataFrame(individual_rows).to_csv(output / "real_cut_advanced_individual.csv", index=False)
        pd.DataFrame(selection_rows).to_csv(output / "real_cut_advanced_inner.csv", index=False)
        print(f"Externo {len(outer_rows)}/{len(traces)}: {outer} -> {selected['name']}", flush=True)
    ranking = pd.DataFrame(individual_rows).groupby("candidate", as_index=False).agg(
        mae_min=("absolute_error_min", "mean"), max_min=("absolute_error_min", "max"))
    ranking.sort_values("mae_min").to_csv(output / "real_cut_advanced_ranking.csv", index=False)
    return pd.DataFrame(outer_rows), ranking.sort_values("mae_min")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=ROOT / "TestesReais09Setembro.xlsx")
    parser.add_argument("--output", type=Path, default=ROOT / "coalhada" / "output")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    traces, _ = load_traces(args.workbook)
    specs = candidates()
    print(f"{len(traces)} ensaios; {len(specs)} candidatos", flush=True)
    outer, ranking = evaluate(traces, args.output, specs)
    print(f"Seleção aninhada: MAE={outer.absolute_error_min.mean():.3f}, "
          f"máximo={outer.absolute_error_min.max():.3f}", flush=True)
    print(ranking.head(25).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
