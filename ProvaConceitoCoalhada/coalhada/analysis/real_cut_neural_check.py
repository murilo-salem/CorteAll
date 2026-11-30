"""Grouped neural sensitivity experiment at a fixed 15-minute commitment.

This is an exploratory comparison of CNN/GRU capacity and training quality.
It never chooses the operational model from the outer scores.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from coalhada.analysis.real_cut_benchmark import ROOT
from coalhada.analysis.real_cut_extended import SEQ_COLUMNS, build_frame
from coalhada.analysis.real_cut_operational import replay_committed
from coalhada.data.real_blue import load_traces

try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = None


if nn is not None:
    class SequenceRegressor(nn.Module):
        def __init__(self, kind: str, width: int):
            super().__init__()
            self.kind = kind
            if kind == "cnn":
                self.encoder = nn.Sequential(nn.Conv1d(1, width, 5, padding=2), nn.ReLU(),
                                             nn.Conv1d(width, width, 3, padding=1), nn.ReLU(),
                                             nn.AdaptiveAvgPool1d(1), nn.Flatten())
            else:
                self.encoder = nn.GRU(input_size=1, hidden_size=width, batch_first=True)
            self.head = nn.Sequential(nn.Linear(width + 2, width), nn.ReLU(), nn.Linear(width, 1))

        def forward(self, x):
            sequence = x[:, 2:]
            if self.kind == "cnn":
                hidden = self.encoder(sequence.unsqueeze(1))
            else:
                _, state = self.encoder(sequence.unsqueeze(-1))
                hidden = state[-1]
            return self.head(torch.cat((x[:, :2], hidden), dim=1)).squeeze(-1)


@dataclass
class FittedNeural:
    model: object
    scale_x: StandardScaler
    mean_y: float
    std_y: float
    epochs: int
    train_rmse_min: float
    validation_rmse_min: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        values = torch.as_tensor(self.scale_x.transform(x), dtype=torch.float32)
        self.model.eval()
        with torch.no_grad():
            return self.model(values).numpy() * self.std_y + self.mean_y


def training_data(ids: tuple[int, ...], traces: dict, frames: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    columns = ["time_min", "delta_blue", *SEQ_COLUMNS]
    x_parts, y_parts, groups = [], [], []
    for scenario in ids:
        frame = frames[scenario]
        selected = np.unique(np.linspace(2, len(frame) - 2, min(14, len(frame) - 3), dtype=int))
        x_parts.append(frame.iloc[selected][columns].to_numpy(dtype=float))
        y_parts.append(float(traces[scenario].time_min.iloc[-1]) - frame.time_min.iloc[selected].to_numpy(dtype=float))
        groups.append(np.full(len(selected), scenario))
    return np.vstack(x_parts), np.concatenate(y_parts), np.concatenate(groups)


def fit_neural(kind: str, width: int, train_ids: tuple[int, ...], traces: dict, frames: dict,
               *, seed: int = 824, max_epochs: int = 300) -> FittedNeural:
    if torch is None:
        raise RuntimeError("PyTorch não instalado")
    torch.set_num_threads(1)
    x, y, groups = training_data(train_ids, traces, frames)
    validation_ids = tuple(train_ids[::5])
    validation = np.isin(groups, validation_ids)
    training = ~validation
    scale_x = StandardScaler().fit(x[training])
    mean_y, std_y = float(y[training].mean()), max(float(y[training].std()), 1.0)
    tensor_x = torch.as_tensor(scale_x.transform(x), dtype=torch.float32)
    tensor_y = torch.as_tensor((y - mean_y) / std_y, dtype=torch.float32)
    torch.manual_seed(seed)
    model = SequenceRegressor(kind, width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    best_loss, best_epoch, patience = np.inf, 0, 0
    best_state = None
    for epoch in range(max_epochs):
        model.train()
        optimizer.zero_grad()
        loss = torch.mean((model(tensor_x[training]) - tensor_y[training]) ** 2)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(torch.mean((model(tensor_x[validation]) - tensor_y[validation]) ** 2))
        if val_loss < best_loss - 0.0001:
            best_loss, best_epoch, patience = val_loss, epoch + 1, 0
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 30:
                break
    model.load_state_dict(best_state)
    with torch.no_grad():
        train_rmse = float(torch.sqrt(torch.mean((model(tensor_x[training]) - tensor_y[training]) ** 2))) * std_y
        val_rmse = float(torch.sqrt(torch.mean((model(tensor_x[validation]) - tensor_y[validation]) ** 2))) * std_y
    # Validation determines the epoch count; the final fit uses every training trial.
    scale_all = StandardScaler().fit(x)
    mean_all, std_all = float(y.mean()), max(float(y.std()), 1.0)
    all_x = torch.as_tensor(scale_all.transform(x), dtype=torch.float32)
    all_y = torch.as_tensor((y - mean_all) / std_all, dtype=torch.float32)
    torch.manual_seed(seed)
    final_model = SequenceRegressor(kind, width)
    final_optimizer = torch.optim.AdamW(final_model.parameters(), lr=0.003, weight_decay=0.01)
    for _ in range(best_epoch):
        final_model.train()
        final_optimizer.zero_grad()
        final_loss = torch.mean((final_model(all_x) - all_y) ** 2)
        final_loss.backward()
        final_optimizer.step()
    return FittedNeural(final_model, scale_all, mean_all, std_all, best_epoch, train_rmse, val_rmse)


def evaluate(traces: dict, output: Path, *, seed: int = 824) -> pd.DataFrame:
    if torch is None:
        raise RuntimeError("Instale coalhada/requirements-neural.txt")
    frames = {i: build_frame(trace) for i, trace in traces.items()}
    columns = ["time_min", "delta_blue", *SEQ_COLUMNS]
    rows = []
    for kind in ("cnn", "gru"):
        for width in (8, 16):
            for heldout in traces:
                train_ids = tuple(i for i in traces if i != heldout)
                fitted = fit_neural(kind, width, train_ids, traces, frames, seed=seed)
                frame = frames[heldout]
                prior = frame.iloc[:-1]
                remaining = fitted.predict(prior[columns].to_numpy(dtype=float))
                forecasts = prior.time_min.to_numpy(dtype=float) + remaining
                alarm = replay_committed(traces[heldout], forecasts, {"mode": "freeze", "deadline": 15.0})
                actual = float(traces[heldout].time_min.iloc[-1])
                rows.append({"scenario": heldout, "family": kind, "width": width, "seed": seed,
                             "actual_cut_min": actual, "committed_at_min": alarm.committed_at_min,
                             "alarm_min": alarm.alarm_min, "absolute_error_min": abs(alarm.alarm_min - actual),
                             "best_epoch": fitted.epochs, "train_rmse_min": fitted.train_rmse_min,
                             "validation_rmse_min": fitted.validation_rmse_min})
            pd.DataFrame(rows).to_csv(output / "real_cut_neural_diagnostics.csv", index=False)
            subset = pd.DataFrame(rows).query("family == @kind and width == @width")
            print(f"{kind} width={width}: MAE={subset.absolute_error_min.mean():.3f}, "
                  f"max={subset.absolute_error_min.max():.3f}, "
                  f"trainRMSE={subset.train_rmse_min.mean():.3f}, valRMSE={subset.validation_rmse_min.mean():.3f}", flush=True)
    return pd.DataFrame(rows)


def nested_neural(traces: dict, output: Path, *, seed: int = 824) -> pd.DataFrame:
    """Choose neural architecture inside grouped folds; report outer holdouts."""
    frames = {i: build_frame(trace) for i, trace in traces.items()}
    columns = ["time_min", "delta_blue", *SEQ_COLUMNS]
    configurations = [(kind, width) for kind in ("cnn", "gru") for width in (8, 16)]
    outer_rows, inner_rows = [], []

    def alarms_for(kind: str, width: int, train_ids: tuple[int, ...], test_ids: tuple[int, ...]) -> list[dict]:
        fitted = fit_neural(kind, width, train_ids, traces, frames, seed=seed)
        rows = []
        for scenario in test_ids:
            frame = frames[scenario].iloc[:-1]
            remaining = fitted.predict(frame[columns].to_numpy(dtype=float))
            forecasts = frame.time_min.to_numpy(dtype=float) + remaining
            alarm = replay_committed(traces[scenario], forecasts, {"mode": "freeze", "deadline": 15.0})
            actual = float(traces[scenario].time_min.iloc[-1])
            rows.append({"scenario": scenario, "family": kind, "width": width,
                         "actual_cut_min": actual, "alarm_min": alarm.alarm_min,
                         "absolute_error_min": abs(alarm.alarm_min - actual),
                         "train_rmse_min": fitted.train_rmse_min,
                         "validation_rmse_min": fitted.validation_rmse_min})
        return rows

    for outer in traces:
        train_ids = tuple(i for i in traces if i != outer)
        folds = [tuple(train_ids[k::3]) for k in range(3)]
        scores = []
        for kind, width in configurations:
            errors = []
            for validation in folds:
                inner_train = tuple(i for i in train_ids if i not in validation)
                errors += [row["absolute_error_min"] for row in alarms_for(kind, width, inner_train, validation)]
            scores.append(float(np.mean(errors)))
            inner_rows.append({"outer_scenario": outer, "family": kind, "width": width, "inner_mae_min": scores[-1]})
        selected = configurations[int(np.argmin(scores))]
        result = alarms_for(*selected, train_ids, (outer,))[0]
        result["inner_mae_min"] = min(scores)
        outer_rows.append(result)
        pd.DataFrame(outer_rows).to_csv(output / "real_cut_neural_nested_outer.csv", index=False)
        pd.DataFrame(inner_rows).to_csv(output / "real_cut_neural_nested_selection.csv", index=False)
        print(f"Neural externo {len(outer_rows)}/{len(traces)}: {outer} → {selected}", flush=True)
    return pd.DataFrame(outer_rows)


def seed_sensitivity(traces: dict, output: Path) -> pd.DataFrame:
    """Descriptive LOSO stability for fixed neural configurations and seeds."""
    frames = {i: build_frame(trace) for i, trace in traces.items()}
    columns = ["time_min", "delta_blue", *SEQ_COLUMNS]
    rows = []
    for kind, width in (("cnn", 8), ("cnn", 16), ("gru", 16)):
        for seed in (824, 825, 826):
            for scenario in traces:
                train = tuple(i for i in traces if i != scenario)
                fitted = fit_neural(kind, width, train, traces, frames, seed=seed)
                frame = frames[scenario].iloc[:-1]
                forecasts = frame.time_min.to_numpy(dtype=float) + fitted.predict(frame[columns].to_numpy(dtype=float))
                alarm = replay_committed(traces[scenario], forecasts, {"mode": "freeze", "deadline": 15.0})
                actual = float(traces[scenario].time_min.iloc[-1])
                rows.append({"family": kind, "width": width, "seed": seed, "scenario": scenario,
                             "alarm_min": alarm.alarm_min, "absolute_error_min": abs(alarm.alarm_min - actual)})
            pd.DataFrame(rows).to_csv(output / "real_cut_neural_seed_sensitivity.csv", index=False)
            subset = pd.DataFrame(rows).query("family == @kind and width == @width and seed == @seed")
            print(f"{kind}/{width}/seed{seed}: MAE={subset.absolute_error_min.mean():.3f}", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=ROOT / "TestesReais09Setembro.xlsx")
    parser.add_argument("--output", type=Path, default=ROOT / "coalhada" / "output")
    parser.add_argument("--nested", action="store_true", help="Select architecture in inner grouped folds")
    parser.add_argument("--seeds", action="store_true", help="Three-seed exploratory stability check")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    traces, _ = load_traces(args.workbook)
    if args.seeds:
        seed_sensitivity(traces, args.output)
    elif args.nested:
        outer = nested_neural(traces, args.output)
        print(f"Neural aninhado: MAE={outer.absolute_error_min.mean():.3f}, pior={outer.absolute_error_min.max():.3f}")
    else:
        evaluate(traces, args.output)


if __name__ == "__main__":
    main()
