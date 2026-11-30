"""Extended, trial-grouped benchmark of prospective single cut alarms.

Run ``python -m coalhada.analysis.real_cut_extended``. The terminal Blue reading
is a provisional cut label and is never an input to the held-out replay.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF, WhiteKernel
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from coalhada.analysis.real_cut_benchmark import (
    FEATURES, ROOT, causal_features, feature_cache, fit_candidate,
    replay_alarm, summary_metrics,
)
from coalhada.data.real_blue import load_traces

try:
    import torch
    from torch import nn
except ImportError:  # The original benchmark remains usable without PyTorch.
    torch = None
    nn = None


SEQ_N = 32
SEQ_COLUMNS = tuple(f"seq_{j:02d}" for j in range(SEQ_N))
BASELINE = {"name": "ridge_w5_a1", "family": "baseline"}
CLOCK = {"name": "clock_median", "family": "clock"}


def candidates(include_torch: bool = True) -> list[dict]:
    specs = [BASELINE, CLOCK]
    for family in ("gp_rbf", "gp_matern", "phase_ridge", "dtw_knn", "hazard", "rocket", "mlp"):
        specs.append({"name": family, "family": family, "augmentation": "none"})
    for augmentation in ("amplitude", "noise", "dropout", "time_scale"):
        specs.append({"name": f"ridge_{augmentation}", "family": "ridge", "augmentation": augmentation})
    for augmentation in ("amplitude", "time_scale"):
        specs.append({"name": f"mlp_{augmentation}", "family": "mlp", "augmentation": augmentation})
    if include_torch and torch is not None:
        for family in ("cnn", "gru"):
            for augmentation in ("none", "amplitude"):
                specs.append({"name": f"{family}_{augmentation}", "family": family, "augmentation": augmentation})
    return specs


def augment_trace(trace: pd.DataFrame, kind: str, seed: int) -> pd.DataFrame:
    """One label-preserving synthetic training trial; never used for held-out data."""
    rng = np.random.default_rng(seed)
    result = trace.copy().reset_index(drop=True)
    if kind == "amplitude":
        result["blue"] = result["blue"].to_numpy() * rng.uniform(0.95, 1.05) + rng.uniform(-2, 2)
    elif kind == "noise":
        innovations = rng.normal(0, 0.35, len(result))
        correlated = np.empty(len(result))
        correlated[0] = innovations[0]
        for j in range(1, len(result)):
            correlated[j] = 0.5 * correlated[j - 1] + innovations[j]
        result["blue"] = result["blue"].to_numpy() + correlated
    elif kind == "dropout":
        keep = np.ones(len(result), dtype=bool)
        keep[3:-1] = rng.random(len(result) - 4) >= 0.1
        result = result.loc[keep].reset_index(drop=True)
    elif kind == "time_scale":
        factor = rng.uniform(0.95, 1.05)
        start = float(result["time_min"].iloc[0])
        result["time_min"] = start + (result["time_min"] - start) * factor
    else:
        raise ValueError(f"Augmentation desconhecida: {kind}")
    return result


def mixup_trace(first: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
    """Exploratory whole-trial mixup; both source cut labels are training-only."""
    progress = np.linspace(0, 1, min(len(first), len(second)))
    signals = []
    durations = []
    for trace in (first, second):
        time = trace["time_min"].to_numpy(dtype=float)
        duration = time[-1] - time[0]
        signals.append(np.interp(progress, (time - time[0]) / duration, trace["blue"]))
        durations.append(duration)
    return pd.DataFrame({"time_min": progress * np.mean(durations) + first["time_min"].iloc[0],
                         "blue": (signals[0] + signals[1]) / 2,
                         "time_inferred": False})


def _sigmoid(t, baseline, amplitude, center, steepness):
    return baseline + amplitude / (1 + np.exp(np.clip(-steepness * (t - center), -50, 50)))


def _phase_features(time: np.ndarray, blue: np.ndarray) -> np.ndarray:
    """Four parameters fit only to the currently observed prefix."""
    output = np.zeros((len(time), 4))
    for j in range(7, len(time)):
        x, y = time[:j + 1], blue[:j + 1]
        spread = max(float(np.ptp(y)), 1.0)
        guess = (float(y[0]), spread, float(x[len(x) // 2]), 0.5)
        try:
            params, _ = curve_fit(
                _sigmoid, x, y, p0=guess,
                bounds=([y.min() - 20, 0, x[0] - 10, 0.02],
                        [y.max() + 20, 100, x[-1] + 20, 3.0]),
                maxfev=250,
            )
            output[j] = (params[1], params[2], params[3], float(np.sqrt(np.mean((_sigmoid(x, *params) - y) ** 2))))
        except (RuntimeError, ValueError):
            output[j] = output[j - 1]
    return output


def _rocket_features(sequence: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(824)
    kernels = rng.normal(size=(24, 5))
    kernels -= kernels.mean(axis=1, keepdims=True)
    result = np.empty((len(sequence), 48))
    for i, row in enumerate(sequence):
        for k, kernel in enumerate(kernels):
            convolution = np.convolve(row, kernel, mode="valid")
            result[i, 2 * k] = np.mean(convolution > 0)
            result[i, 2 * k + 1] = np.max(convolution)
    return result


def build_frame(trace: pd.DataFrame, *, phase: bool = False, rocket: bool = False) -> pd.DataFrame:
    """Every row is a function only of readings through that row."""
    frame = causal_features(trace, 5)
    time = trace["time_min"].to_numpy(dtype=float)
    blue = trace["blue"].to_numpy(dtype=float)
    sequence = np.zeros((len(trace), SEQ_N))
    grid = np.linspace(0, 1, SEQ_N)
    for j in range(len(trace)):
        if j == 0:
            sequence[j] = blue[0]
        else:
            relative = (time[:j + 1] - time[0]) / (time[j] - time[0])
            sequence[j] = np.interp(grid, relative, blue[:j + 1])
        sequence[j] -= np.median(blue[:min(j + 1, 3)])
    for k, column in enumerate(SEQ_COLUMNS):
        frame[column] = sequence[:, k]
    if phase:
        fitted = _phase_features(time, blue)
        for k, name in enumerate(("phase_amplitude", "phase_center", "phase_steepness", "phase_rmse")):
            frame[name] = fitted[:, k]
    if rocket:
        transformed = _rocket_features(sequence / 20)
        for k in range(transformed.shape[1]):
            frame[f"rocket_{k:02d}"] = transformed[:, k]
    return frame


def _columns(family: str) -> list[str]:
    if family in {"cnn", "gru", "dtw_knn", "mlp"}:
        return ["time_min", "delta_blue", *SEQ_COLUMNS]
    if family == "phase_ridge":
        return [*FEATURES, "phase_amplitude", "phase_center", "phase_steepness", "phase_rmse"]
    if family == "rocket":
        return ["time_min", "delta_blue", *(f"rocket_{k:02d}" for k in range(48))]
    return list(FEATURES)


def _sample_indices(frame: pd.DataFrame) -> np.ndarray:
    return np.unique(np.linspace(2, len(frame) - 2, min(14, len(frame) - 3), dtype=int))


def _dtw(a: np.ndarray, b: np.ndarray, band: int = 4) -> float:
    n = len(a)
    prior = np.full(n + 1, np.inf)
    prior[0] = 0.0
    for i in range(1, n + 1):
        current = np.full(n + 1, np.inf)
        for j in range(max(1, i - band), min(n, i + band) + 1):
            current[j] = abs(a[i - 1] - b[j - 1]) + min(prior[j], current[j - 1], prior[j - 1])
        prior = current
    return float(prior[n] / n)


class DTWKNN:
    def fit(self, x: np.ndarray, y: np.ndarray):
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.shape = self.x[:, 2:][:, ::2] / 20
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        answer = []
        for row in x:
            shape = row[2::2] / 20
            coarse = np.mean((self.shape - shape) ** 2, axis=1) + 0.002 * np.abs(self.x[:, 0] - row[0])
            nearby = np.argpartition(coarse, min(11, len(coarse) - 1))[:min(12, len(coarse))]
            distances = np.array([_dtw(shape, self.shape[i]) + 0.02 * abs(row[0] - self.x[i, 0]) for i in nearby])
            best = np.argsort(distances)[:3]
            weights = 1 / (distances[best] + 0.01)
            answer.append(float(np.average(self.y[nearby[best]], weights=weights)))
        return np.asarray(answer)


if nn is not None:
    class TinySequenceNet(nn.Module):
        def __init__(self, kind: str):
            super().__init__()
            self.kind = kind
            if kind == "cnn":
                self.sequence = nn.Sequential(nn.Conv1d(1, 8, 5, padding=2), nn.ReLU(),
                                              nn.Conv1d(8, 8, 3, padding=1), nn.ReLU(),
                                              nn.AdaptiveAvgPool1d(1), nn.Flatten())
            else:
                self.sequence = nn.GRU(input_size=1, hidden_size=8, batch_first=True)
            self.head = nn.Sequential(nn.Linear(10, 16), nn.ReLU(), nn.Linear(16, 1))

        def forward(self, x):
            series = x[:, 2:].unsqueeze(1) / 20
            if self.kind == "cnn":
                embedded = self.sequence(series)
            else:
                _, hidden = self.sequence(series.transpose(1, 2))
                embedded = hidden[-1]
            return self.head(torch.cat((embedded, x[:, :2] / 30), dim=1)).squeeze(1)


@dataclass
class TorchRegressor:
    kind: str
    state: dict

    def predict(self, x: np.ndarray) -> np.ndarray:
        model = TinySequenceNet(self.kind)
        model.load_state_dict(self.state)
        model.eval()
        with torch.no_grad():
            return model(torch.as_tensor(np.asarray(x), dtype=torch.float32)).numpy()


def _fit_torch(kind: str, x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> TorchRegressor:
    if torch is None:
        raise RuntimeError("PyTorch necessário para CNN/GRU; instale o extra neural.")
    torch.set_num_threads(1)
    torch.manual_seed(824)
    x_tensor = torch.as_tensor(x, dtype=torch.float32)
    y_tensor = torch.as_tensor(y, dtype=torch.float32)
    unique = np.unique(groups)
    validation = np.isin(groups, unique[-max(1, len(unique) // 5):])
    training = ~validation
    model = TinySequenceNet(kind)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.05)
    best_loss, best_epoch, patience = np.inf, 1, 0
    for epoch in range(50):
        model.train()
        optimizer.zero_grad()
        loss = torch.mean((model(x_tensor[training]) - y_tensor[training]) ** 2)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_loss = float(torch.mean((model(x_tensor[validation]) - y_tensor[validation]) ** 2))
        if validation_loss < best_loss - 0.002:
            best_loss, best_epoch, patience = validation_loss, epoch + 1, 0
        else:
            patience += 1
            if patience >= 7:
                break
    # Refit on every training trial; validation never uses an outer/inner held-out trial.
    torch.manual_seed(824)
    model = TinySequenceNet(kind)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.05)
    for _ in range(best_epoch):
        model.train()
        optimizer.zero_grad()
        loss = torch.mean((model(x_tensor) - y_tensor) ** 2)
        loss.backward()
        optimizer.step()
    return TorchRegressor(kind, {key: value.detach().clone() for key, value in model.state_dict().items()})


def _base_spec(spec: dict) -> dict:
    return {"name": spec["name"], "family": "ridge", "window": 5, "alpha": 1.0} if spec["family"] == "baseline" else {"name": spec["name"], "family": "clock", "statistic": "median"}


def fit_spec(spec: dict, train_ids: tuple[int, ...], traces: dict, frames: dict) -> dict:
    family = spec["family"]
    if family in {"baseline", "clock"}:
        return {"spec": spec, "base": fit_candidate(_base_spec(spec), train_ids, traces, feature_cache({i: traces[i] for i in train_ids}))}
    ids = tuple(train_ids)
    augment = spec.get("augmentation", "none")
    columns = _columns(family)
    x_parts, y_parts, g_parts = [], [], []
    for scenario in ids:
        variants = [traces[scenario]]
        if augment == "mixup":
            other = min((i for i in ids if i != scenario),
                        key=lambda i: abs(traces[i]["time_min"].iloc[-1] - traces[scenario]["time_min"].iloc[-1]))
            if abs(traces[other]["time_min"].iloc[-1] - traces[scenario]["time_min"].iloc[-1]) <= 3:
                variants.append(mixup_trace(traces[scenario], traces[other]))
        elif augment != "none":
            variants.append(augment_trace(traces[scenario], augment, 824 + scenario))
        for variant_index, trace in enumerate(variants):
            frame = frames[scenario] if variant_index == 0 else build_frame(trace, phase=family == "phase_ridge", rocket=family == "rocket")
            selected = _sample_indices(frame)
            x_parts.append(frame.iloc[selected][columns].to_numpy(dtype=float))
            end = float(trace["time_min"].iloc[-1])
            if family == "hazard":
                y_parts.append(((end - frame["time_min"].iloc[selected].to_numpy()) <= 1.5).astype(float))
            else:
                y_parts.append(end - frame["time_min"].iloc[selected].to_numpy())
            g_parts.append(np.full(len(selected), scenario))
    x = np.concatenate(x_parts)
    y = np.concatenate(y_parts)
    groups = np.concatenate(g_parts)
    if family in {"ridge", "phase_ridge", "rocket"}:
        model = make_pipeline(StandardScaler(), Ridge(alpha=10 if family != "ridge" else 1.0))
        model.fit(x, y)
    elif family.startswith("gp_"):
        kernel = (Matern(nu=1.5) if family == "gp_matern" else RBF()) + WhiteKernel(noise_level=0.5)
        model = make_pipeline(StandardScaler(), GaussianProcessRegressor(kernel=kernel, alpha=0.1,
                                                                          normalize_y=True, optimizer=None))
        model.fit(x, y)
    elif family == "dtw_knn":
        model = DTWKNN().fit(x, y)
    elif family == "hazard":
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=500))
        model.fit(x, y)
    elif family == "mlp":
        model = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(16,), alpha=10,
                                                              max_iter=250, random_state=824, early_stopping=True,
                                                              n_iter_no_change=12))
        model.fit(x, y)
    elif family in {"cnn", "gru"}:
        model = _fit_torch(family, x, y, groups)
    else:
        raise ValueError(f"Família desconhecida: {family}")
    return {"spec": spec, "model": model, "columns": columns,
            "fallback_min": float(np.median([traces[i]["time_min"].iloc[-1] for i in ids]))}


def replay_spec(artifact: dict, trace: pd.DataFrame, frame: pd.DataFrame, *, exclude_last: bool = True) -> float:
    spec = artifact["spec"]
    if spec["family"] in {"baseline", "clock"}:
        return replay_alarm(artifact["base"], causal_features(trace, 5), exclude_last=exclude_last)
    last = len(trace) - 2 if exclude_last else len(trace) - 1
    scheduled = artifact["fallback_min"]
    if last < 2:
        return scheduled
    x = frame.iloc[2:last + 1][artifact["columns"]].to_numpy(dtype=float)
    if spec["family"] == "hazard":
        estimates = artifact["model"].predict_proba(x)[:, 1]
    else:
        estimates = artifact["model"].predict(x)
    for j in range(last + 1):
        now = float(trace["time_min"].iloc[j])
        if scheduled <= now:
            return float(scheduled)
        if j < 2:
            continue
        if spec["family"] == "hazard":
            if estimates[j - 2] >= 0.5:
                scheduled = now + 0.75
        else:
            scheduled = now + max(0.0, float(estimates[j - 2]))
            if scheduled <= now:
                return now
    return float(scheduled)


def evaluate_spec(spec: dict, train_ids: tuple[int, ...], test_ids: tuple[int, ...], traces: dict, frames: dict) -> dict[int, float]:
    artifact = fit_spec(spec, train_ids, traces, frames)
    return {i: replay_spec(artifact, traces[i], frames[i]) for i in test_ids}


def _folds(ids: tuple[int, ...]) -> list[tuple[int, ...]]:
    return [tuple(ids[k::3]) for k in range(3)]


def nested_validation(specs: list[dict], traces: dict, frames: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    ids = tuple(traces)
    rows, scores = [], []
    for outer in ids:
        training = tuple(i for i in ids if i != outer)
        inner_scores = []
        for spec in specs:
            errors = []
            for validation in _folds(training):
                inner_train = tuple(i for i in training if i not in validation)
                alarms = evaluate_spec(spec, inner_train, validation, traces, frames)
                errors.extend(abs(alarms[i] - float(traces[i]["time_min"].iloc[-1])) for i in validation)
            inner_scores.append(float(np.mean(errors)))
        chosen_index = int(np.argmin(inner_scores))
        chosen = specs[chosen_index]
        alarm = evaluate_spec(chosen, training, (outer,), traces, frames)[outer]
        actual = float(traces[outer]["time_min"].iloc[-1])
        rows.append({"scenario": outer, "actual_cut_min": actual, "alarm_min": alarm,
                     "signed_error_min": alarm - actual, "absolute_error_min": abs(alarm - actual),
                     "selected_candidate": chosen["name"], "selected_family": chosen["family"],
                     "inner_mae_min": inner_scores[chosen_index],
                     "cut_time_inferred": bool(traces[outer]["time_inferred"].iloc[-1])})
        scores.extend({"outer_scenario": outer, "candidate": spec["name"], "family": spec["family"],
                       "augmentation": spec.get("augmentation", "none"), "inner_mae_min": inner_scores[k],
                       "selected": k == chosen_index} for k, spec in enumerate(specs))
        print(f"Validação externa: {len(rows)}/{len(ids)} — {chosen['name']}", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(scores)


def individual_ranking(specs: list[dict], traces: dict, frames: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    ids = tuple(traces)
    all_rows = []
    for spec in specs:
        for heldout in ids:
            training = tuple(i for i in ids if i != heldout)
            alarm = evaluate_spec(spec, training, (heldout,), traces, frames)[heldout]
            actual = float(traces[heldout]["time_min"].iloc[-1])
            all_rows.append({"candidate": spec["name"], "family": spec["family"],
                             "augmentation": spec.get("augmentation", "none"), "scenario": heldout,
                             "alarm_min": alarm, "absolute_error_min": abs(alarm - actual)})
    predictions = pd.DataFrame(all_rows)
    ranking = predictions.groupby(["candidate", "family", "augmentation"], as_index=False).agg(
        mae_min=("absolute_error_min", "mean"),
        median_absolute_error_min=("absolute_error_min", "median"),
        max_absolute_error_min=("absolute_error_min", "max"),
    ).sort_values(["mae_min", "candidate"])
    return ranking, predictions


def mixup_exploratory(traces: dict, frames: dict) -> pd.DataFrame:
    """Fixed Ridge, paired LOSO; deliberately excluded from nested selection."""
    ids = tuple(traces)
    spec = {"name": "ridge_mixup_exploratory", "family": "ridge", "augmentation": "mixup"}
    rows = []
    for heldout in ids:
        train = tuple(i for i in ids if i != heldout)
        alarm = evaluate_spec(spec, train, (heldout,), traces, frames)[heldout]
        rows.append({"scenario": heldout, "alarm_min": alarm,
                     "absolute_error_min": abs(alarm - float(traces[heldout]["time_min"].iloc[-1]))})
    return pd.DataFrame(rows)


def predict_cut_from_prefix(prefix: pd.DataFrame, artifact: dict) -> float:
    if not {"time_min", "blue"}.issubset(prefix.columns) or len(prefix) < 1:
        raise ValueError("Prefixo requer ao menos uma leitura e colunas time_min, blue.")
    time = prefix["time_min"].to_numpy(dtype=float)
    blue = prefix["blue"].to_numpy(dtype=float)
    if not np.isfinite(time).all() or not np.isfinite(blue).all() or np.any(np.diff(time) <= 0):
        raise ValueError("Tempo crescente e leituras finitas são necessários.")
    family = artifact["spec"]["family"]
    frame = build_frame(prefix, phase=family == "phase_ridge", rocket=family == "rocket")
    return replay_spec(artifact, prefix, frame, exclude_last=False)


def plot_results(outer: pd.DataFrame, ranking: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    low = min(outer["actual_cut_min"].min(), outer["alarm_min"].min()) - 1
    high = max(outer["actual_cut_min"].max(), outer["alarm_min"].max()) + 1
    axes[0].plot([low, high], [low, high], "k--", lw=1)
    axes[0].scatter(outer["actual_cut_min"], outer["alarm_min"], color="#1971c2")
    for row in outer.itertuples(index=False):
        axes[0].annotate(str(row.scenario), (row.actual_cut_min, row.alarm_min), xytext=(3, 3), textcoords="offset points")
    axes[0].set(xlim=(low, high), ylim=(low, high), xlabel="Corte registrado (min)",
                ylabel="Alerta (min)", title="Seleção aninhada")
    top = ranking.head(12).iloc[::-1]
    axes[1].barh(top["candidate"], top["mae_min"], color="#1971c2")
    axes[1].set(xlabel="Erro absoluto médio (min)", title="Métodos individuais (exploratório)")
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.savefig(output / "real_cut_extended_summary.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def finalize_models(outer: pd.DataFrame, ranking: pd.DataFrame, specs: list[dict],
                    traces: dict, frames: dict, output: Path) -> dict:
    """Keep the incumbent unless the extended selector improves MAE and worst error."""
    challenger = next(s for s in specs if s["name"] == ranking.iloc[0]["candidate"])
    improved = (outer["absolute_error_min"].mean() < outer["original_absolute_error_min"].mean()
                and outer["absolute_error_min"].max() <= outer["original_absolute_error_min"].max())
    deployed = challenger if improved else BASELINE
    joblib.dump(fit_spec(deployed, tuple(traces), traces, frames), output / "real_cut_extended_model.joblib")
    pd.DataFrame([{"deployment_candidate": deployed["name"],
                   "best_individual_candidate_exploratory": challenger["name"],
                   "extended_selector_accepted": improved,
                   "extended_nested_mae_min": outer["absolute_error_min"].mean(),
                   "incumbent_mae_min": outer["original_absolute_error_min"].mean(),
                   "extended_max_error_min": outer["absolute_error_min"].max(),
                   "incumbent_max_error_min": outer["original_absolute_error_min"].max()}]).to_csv(
                       output / "real_cut_extended_decision.csv", index=False)
    return deployed


def run(workbook: Path, output: Path, *, no_torch: bool = False) -> pd.DataFrame:
    traces, inferred = load_traces(workbook)
    specs = candidates(include_torch=not no_torch)
    frames = {i: build_frame(trace, phase=True, rocket=True) for i, trace in traces.items()}
    print(f"{len(traces)} ensaios; {len(specs)} candidatos; {inferred} tempos inferidos; PyTorch={torch is not None and not no_torch}", flush=True)
    outer, inner = nested_validation(specs, traces, frames)
    ranking, predictions = individual_ranking(specs, traces, frames)
    baseline = predictions.loc[predictions["candidate"] == BASELINE["name"]]
    clock = predictions.loc[predictions["candidate"] == CLOCK["name"]]
    outer = outer.merge(baseline[["scenario", "absolute_error_min", "alarm_min"]].rename(columns={
        "absolute_error_min": "original_absolute_error_min", "alarm_min": "original_alarm_min"}), on="scenario")
    outer = outer.merge(clock[["scenario", "absolute_error_min"]].rename(columns={
        "absolute_error_min": "clock_absolute_error_min"}), on="scenario")
    output.mkdir(parents=True, exist_ok=True)
    outer.to_csv(output / "real_cut_extended_outer_predictions.csv", index=False)
    inner.to_csv(output / "real_cut_extended_inner_selection.csv", index=False)
    ranking.to_csv(output / "real_cut_extended_candidate_ranking.csv", index=False)
    predictions.to_csv(output / "real_cut_extended_individual_predictions.csv", index=False)
    deployed = finalize_models(outer, ranking, specs, traces, frames, output)
    sensitivity = summary_metrics(outer)
    sensitivity.to_csv(output / "real_cut_extended_sensitivity.csv", index=False)
    comparison = predictions.groupby(["family", "augmentation"], as_index=False).agg(mae_min=("absolute_error_min", "mean"))
    comparison.to_csv(output / "real_cut_extended_augmentation_comparison.csv", index=False)
    mixup_exploratory(traces, frames).to_csv(output / "real_cut_extended_mixup_exploratory.csv", index=False)
    plot_results(outer, ranking, output)
    difference = (outer["original_absolute_error_min"] - outer["absolute_error_min"]).to_numpy()
    bootstrap = np.random.default_rng(824).choice(difference, (5000, len(difference)), replace=True).mean(axis=1)
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    print("MAE aninhado={:.3f} min; Ridge anterior={:.3f} min; maior erro={:.3f} min".format(
        outer["absolute_error_min"].mean(), outer["original_absolute_error_min"].mean(), outer["absolute_error_min"].max()))
    print("Melhora pareada vs Ridge (bootstrap descritivo 95%): [{:.3f}, {:.3f}] min; recomendado={}".format(low, high, deployed["name"]))
    return outer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=ROOT / "TestesReais09Setembro.xlsx")
    parser.add_argument("--output", type=Path, default=ROOT / "coalhada" / "output")
    parser.add_argument("--no-torch", action="store_true", help="Run classical methods only")
    args = parser.parse_args()
    run(args.workbook, args.output, no_torch=args.no_torch)


if __name__ == "__main__":
    main()
