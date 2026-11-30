"""Read the consolidated real blue-channel traces without altering the workbook."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd


SHEET = "Agregado de dados"


def load_traces(workbook: str | Path) -> tuple[dict[int, pd.DataFrame], int]:
    """Return scenario traces and the number of timestamps inferred after the time column ends.

    Each trace contains ``time_min``, ``blue``, and ``time_inferred``. Missing
    signal readings remain missing; they are never interpolated.
    """
    data = pd.read_excel(workbook, sheet_name=SHEET)
    measured_time = pd.to_numeric(data["t(min)"], errors="coerce")
    valid_time = measured_time.dropna()
    if len(valid_time) < 2 or not valid_time.is_monotonic_increasing:
        raise ValueError("A coluna t(min) precisa ter pelo menos dois tempos crescentes.")

    cadence = float(valid_time.diff().dropna().median())
    if cadence <= 0:
        raise ValueError("A cadência temporal precisa ser positiva.")

    traces: dict[int, pd.DataFrame] = {}
    inferred_points = 0
    for column in data.columns:
        match = re.fullmatch(r"(\d+)\. Blue", str(column))
        if not match:
            continue
        scenario = int(match.group(1))
        signal = pd.to_numeric(data[column], errors="coerce")
        rows = np.flatnonzero(signal.notna().to_numpy())
        if len(rows) < 3:
            continue

        times = measured_time.iloc[rows].to_numpy(dtype=float).copy()
        missing = np.isnan(times)
        inferred_points += int(missing.sum())
        if missing.any():
            measured_rows = rows[~missing]
            if len(measured_rows) == 0 or np.any(rows[missing] < measured_rows[-1]):
                raise ValueError(f"Cenário {scenario} tem tempos ausentes no meio da curva.")
            last_row = measured_rows[-1]
            last_time = float(measured_time.iloc[last_row])
            times[missing] = last_time + (rows[missing] - last_row) * cadence

        trace = pd.DataFrame(
            {
                "time_min": times,
                "blue": signal.iloc[rows].to_numpy(dtype=float),
                "time_inferred": missing,
            }
        )
        if not trace["time_min"].is_monotonic_increasing or trace["time_min"].duplicated().any():
            raise ValueError(f"Tempos não crescentes no cenário {scenario}.")
        traces[scenario] = trace

    if not traces:
        raise ValueError("Nenhuma coluna de sinal no formato '<cenário>. Blue' foi encontrada.")
    return dict(sorted(traces.items())), inferred_points
