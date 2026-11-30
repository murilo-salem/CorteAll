"""Avaliação fixa dos 15 ensaios reais de setembro por ensaio deixado fora.

O alvo é o último instante registrado, um rótulo *provisório*, não uma
medição independente do ponto físico de corte. A decisão usa somente o
prefixo até 12 minutos; a última leitura nunca é entregue ao candidato.

``python -m coalhada.analysis.sep09_evaluation`` imprime o MAE em minutos.
"""

from __future__ import annotations

import math
from pathlib import Path

from coalhada.analysis.real_cut_benchmark import ROOT
from coalhada.analysis.sep09_candidate import predict_cut
from coalhada.data.real_blue import load_traces


WORKBOOK = ROOT / "TestesReais09Setembro.xlsx"
HORIZON_MIN = 12.0


def load_trials(workbook: Path = WORKBOOK) -> list[dict]:
    traces, _ = load_traces(workbook)
    trials = []
    for scenario, trace in traces.items():
        cut = float(trace.time_min.iloc[-1])
        if cut <= HORIZON_MIN:
            raise ValueError(f"Cenário {scenario}: último registro anterior à decisão")
        prefix = trace.loc[trace.time_min <= HORIZON_MIN, ["time_min", "blue"]].copy()
        if len(prefix) < 5 or not prefix.time_min.is_unique:
            raise ValueError(f"Cenário {scenario}: prefixo insuficiente ou repetido")
        trials.append({"scenario": scenario, "prefix": prefix.reset_index(drop=True),
                       "cut_min": cut})
    if len(trials) != 15:
        raise ValueError(f"Esperados 15 ensaios; encontrados {len(trials)}")
    return trials


def evaluate(trials: list[dict]) -> tuple[float, list[dict]]:
    rows = []
    for index, trial in enumerate(trials):
        train = [other for i, other in enumerate(trials) if i != index]
        prediction = float(predict_cut(train, trial["prefix"].copy()))
        if not math.isfinite(prediction) or prediction < HORIZON_MIN:
            raise ValueError(f"Cenário {trial['scenario']}: previsão inválida")
        rows.append({"scenario": trial["scenario"], "actual_min": trial["cut_min"],
                     "predicted_min": prediction,
                     "absolute_error_min": abs(prediction - trial["cut_min"])})
    mae = sum(row["absolute_error_min"] for row in rows) / len(rows)
    return mae, rows


def main() -> None:
    mae, _ = evaluate(load_trials())
    print(f"{mae:.9f}")


if __name__ == "__main__":
    main()
