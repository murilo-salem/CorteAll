"""Avaliação fixa, por ensaio deixado fora, para as coletas de 30 de outubro.

Métrica: MAE em minutos entre corte previsto aos 12 min e corte anotado.
O corte vem da planilha, jamais da última linha do log. Todos os prefixos são
truncados aos 12 min antes de serem entregues ao modelo candidato.

Uso: ``python -m coalhada.analysis.oct30_evaluation`` (última linha = MAE).
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import pandas as pd

from coalhada.analysis.oct30_candidate import predict_cut
from coalhada.analysis.real_cut_benchmark import ROOT


DATA_DIR = ROOT / "30OutDados"
HORIZON_MIN = 12.0


def load_trials(directory: Path = DATA_DIR) -> list[dict]:
    metadata = pd.read_excel(directory / "Repeticoes 30_10.xlsx")
    trials: list[dict] = []
    for path in sorted(directory.glob("Log*.txt")):
        match = re.match(r"Log(\d+)", path.name, re.IGNORECASE)
        if match is None:
            continue
        log_name = f"log{match.group(1)}"
        rows = metadata.loc[metadata.ArquivoLog.str.lower() == log_name]
        marked = rows.loc[rows["Tempo de Corte"].notna()]
        if len(marked) != 1:
            raise ValueError(f"{log_name}: esperado exatamente um corte anotado")
        cut = float(marked.tempo.iloc[0])
        if cut <= HORIZON_MIN:
            raise ValueError(f"{log_name}: corte não posterior à decisão de 12 min")

        temperatures = rows.loc[rows.tempo <= HORIZON_MIN, ["tempo", "temepratura Celsius"]].copy()
        temperatures["temepratura Celsius"] = pd.to_numeric(
            temperatures["temepratura Celsius"], errors="coerce")
        temperatures = temperatures.dropna(subset=["temepratura Celsius"])
        if temperatures.empty:
            raise ValueError(f"{log_name}: temperatura até 12 min indisponível")
        temperature = float(temperatures.iloc[-1]["temepratura Celsius"])

        raw = pd.read_csv(path, sep=";", skiprows=6).rename(columns={
            "t(min)": "time_min", "Red": "red", "Green": "green", "Blue": "blue"})
        required = ["time_min", "red", "green", "blue"]
        if not set(required).issubset(raw.columns):
            raise ValueError(f"{log_name}: colunas de leituras incompletas")
        raw = raw[required].apply(pd.to_numeric, errors="raise")
        if raw.isna().any().any() or not raw.time_min.is_monotonic_increasing:
            raise ValueError(f"{log_name}: leituras inválidas ou fora de ordem")
        prefix = raw.loc[raw.time_min <= HORIZON_MIN].groupby("time_min", as_index=False).mean()
        if len(prefix) < 10:
            raise ValueError(f"{log_name}: prefixo até 12 min insuficiente")
        trials.append({"name": log_name, "prefix": prefix, "cut_min": cut,
                       "temperature_c": temperature})
    if len(trials) != 8:
        raise ValueError(f"Esperados oito ensaios; encontrados {len(trials)}")
    return trials


def evaluate(trials: list[dict]) -> tuple[float, list[dict]]:
    rows: list[dict] = []
    for index, trial in enumerate(trials):
        training = [other for number, other in enumerate(trials) if number != index]
        prediction = float(predict_cut(training, trial["prefix"].copy(),
                                       trial["temperature_c"]))
        if not math.isfinite(prediction) or prediction < HORIZON_MIN:
            raise ValueError(f"{trial['name']}: previsão inválida ou anterior à decisão")
        rows.append({"name": trial["name"], "actual_min": trial["cut_min"],
                     "predicted_min": prediction,
                     "absolute_error_min": abs(prediction - trial["cut_min"])})
    mae = sum(row["absolute_error_min"] for row in rows) / len(rows)
    return mae, rows


def main() -> None:
    mae, _ = evaluate(load_trials())
    print(f"{mae:.9f}")


if __name__ == "__main__":
    main()
