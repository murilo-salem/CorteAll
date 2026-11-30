"""Exploratory neural controlled-differential model on irregular observed paths.

The piecewise-linear control is integrated by Euler steps between *observed*
readings. Training/validation groups are independent trials; the held-out
trial contributes only readings before the 15-minute commitment.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from coalhada.analysis.real_cut_benchmark import ROOT
from coalhada.data.real_blue import load_traces


HORIZON = 15.0


class NeuralCDE(nn.Module):
    """Controlled hidden state dh = f(h) d(time, blue), Euler integration."""

    def __init__(self, width: int):
        super().__init__()
        self.initial = nn.Parameter(torch.zeros(width))
        self.field = nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Linear(width, width * 2))
        self.head = nn.Sequential(nn.Linear(width + 2, width), nn.Tanh(), nn.Linear(width, 1))
        self.width = width

    def forward(self, increments: torch.Tensor, mask: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
        h = self.initial.expand(increments.shape[0], -1)
        for index in range(increments.shape[1]):
            vector = torch.tanh(self.field(h)).reshape(-1, self.width, 2)
            step = (vector * increments[:, index, None, :]).sum(-1)
            h = h + mask[:, index, None] * step
        return self.head(torch.cat((h, current), dim=1)).squeeze(-1)


def encode_prefix(trace: pd.DataFrame, end: int) -> tuple[np.ndarray, np.ndarray]:
    times = trace.time_min.iloc[:end + 1].to_numpy(dtype=float)
    blue = trace.blue.iloc[:end + 1].to_numpy(dtype=float)
    baseline = float(np.median(blue[:3]))
    increments = np.column_stack((np.diff(times) / 30, np.diff(blue) / 20)).astype("float32")
    current = np.array([times[-1] / 30, (blue[-1] - baseline) / 20], dtype="float32")
    return increments, current


def make_samples(ids: tuple[int, ...], traces: dict, *, predict: bool = False) -> list[tuple]:
    rows = []
    for scenario in ids:
        trace = traces[scenario]
        if predict:
            eligible = np.flatnonzero(trace.time_min.to_numpy(dtype=float)[:-1] < HORIZON)
            ends = [int(eligible[-1])]
        else:
            ends = np.unique(np.linspace(2, len(trace) - 2, min(14, len(trace) - 3), dtype=int))
        for end in ends:
            increments, current = encode_prefix(trace, int(end))
            remaining = float(trace.time_min.iloc[-1] - trace.time_min.iloc[end])
            rows.append((scenario, increments, current, remaining, float(trace.time_min.iloc[end])))
    return rows


def tensorize(rows: list[tuple], max_steps: int | None = None):
    max_steps = max_steps or max(len(row[1]) for row in rows)
    increments = np.zeros((len(rows), max_steps, 2), dtype="float32")
    mask = np.zeros((len(rows), max_steps), dtype="float32")
    for i, row in enumerate(rows):
        count = min(len(row[1]), max_steps)
        increments[i, :count] = row[1][:count]
        mask[i, :count] = 1
    current = np.stack([row[2] for row in rows])
    return tuple(torch.from_numpy(array) for array in (increments, mask, current))


def fit_predict(width: int, seed: int, train_ids: tuple[int, ...], test_ids: tuple[int, ...], traces: dict,
                *, max_epochs: int = 120) -> dict[int, float]:
    torch.set_num_threads(1)
    rows = make_samples(train_ids, traces)
    validation_ids = set(train_ids[::5])
    train_rows = [r for r in rows if r[0] not in validation_ids]
    val_rows = [r for r in rows if r[0] in validation_ids]
    max_steps = max(len(row[1]) for row in rows)
    train_x, val_x, all_x = (tensorize(group, max_steps) for group in (train_rows, val_rows, rows))
    target_mean = float(np.mean([row[3] for row in train_rows]))
    target_std = max(float(np.std([row[3] for row in train_rows])), 1.0)
    target_train = torch.tensor([(row[3] - target_mean) / target_std for row in train_rows], dtype=torch.float32)
    target_val = torch.tensor([(row[3] - target_mean) / target_std for row in val_rows], dtype=torch.float32)
    torch.manual_seed(seed)
    model = NeuralCDE(width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
    best, best_epoch, stale = np.inf, 1, 0
    for epoch in range(max_epochs):
        model.train()
        optimizer.zero_grad()
        loss = ((model(*train_x) - target_train) ** 2).mean()
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            current = float(((model(*val_x) - target_val) ** 2).mean())
        if current < best - 1e-4:
            best, best_epoch, stale = current, epoch + 1, 0
        else:
            stale += 1
            if stale >= 15:
                break
    # Refit on all training trials for the group-selected epoch count.
    all_y = np.array([row[3] for row in rows])
    mean_all, std_all = float(all_y.mean()), max(float(all_y.std()), 1.0)
    target_all = torch.tensor((all_y - mean_all) / std_all, dtype=torch.float32)
    torch.manual_seed(seed)
    model = NeuralCDE(width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
    for _ in range(best_epoch):
        model.train()
        optimizer.zero_grad()
        loss = ((model(*all_x) - target_all) ** 2).mean()
        loss.backward()
        optimizer.step()
    model.eval()
    result = {}
    with torch.no_grad():
        for scenario in test_ids:
            row = make_samples((scenario,), traces, predict=True)[0]
            predicted = float(model(*tensorize([row], max_steps)).item() * std_all + mean_all)
            result[scenario] = max(HORIZON, row[4] + predicted)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=ROOT / "TestesReais09Setembro.xlsx")
    parser.add_argument("--output", type=Path, default=ROOT / "coalhada" / "output")
    parser.add_argument("--seeds", action="store_true", help="Repeat both widths with three initialization seeds")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    traces, _ = load_traces(args.workbook)
    rows = []
    seeds = (824, 825, 826) if args.seeds else (824,)
    path = args.output / ("real_cut_cde_seed_individual.csv" if args.seeds else "real_cut_cde_individual.csv")
    for seed in seeds:
        for width in (8, 16):
            for scenario in traces:
                train = tuple(other for other in traces if other != scenario)
                prediction = fit_predict(width, seed, train, (scenario,), traces)[scenario]
                actual = float(traces[scenario].time_min.iloc[-1])
                rows.append({"scenario": scenario, "width": width, "seed": seed, "actual_cut_min": actual,
                             "alarm_min": prediction, "absolute_error_min": abs(actual - prediction)})
                pd.DataFrame(rows).to_csv(path, index=False)
                print(f"CDE seed={seed} width={width}: {scenario} ({len(rows)}/{len(seeds)*30})", flush=True)
    ranking = pd.DataFrame(rows).groupby(["seed", "width"], as_index=False).agg(
        mae_min=("absolute_error_min", "mean"), max_min=("absolute_error_min", "max"))
    ranking.to_csv(args.output / ("real_cut_cde_seed_ranking.csv" if args.seeds else "real_cut_cde_ranking.csv"), index=False)
    print(ranking.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
