"""Modelo candidato para a busca causal nas oito repetições de 30 de outubro.

Este arquivo é o único escopo modificável pelo AutoResearch. A função recebe
somente prefixos observados até 12 min; nunca recebe a curva futura do ensaio
de teste nem o seu corte anotado.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from coalhada.analysis.real_cut_benchmark import ROOT
from coalhada.data.real_blue import load_traces


def blue_signature(prefix: pd.DataFrame) -> np.ndarray:
    time = prefix.time_min.to_numpy(dtype=float)
    blue = prefix.blue.to_numpy(dtype=float)
    baseline = float(np.median(np.interp([2, 2.5, 3, 3.5], time, blue)))
    return np.interp(np.arange(3, 12.1, 1), time, blue) / baseline - 1


def features(prefix: pd.DataFrame, temperature_c: float) -> list[float]:
    result = []
    for channel in ("red", "green", "blue"):
        early = float(prefix.loc[prefix.time_min.between(2, 4, inclusive="left"), channel].median())
        late = float(prefix.loc[prefix.time_min.between(11.9, 12, inclusive="left"), channel].median())
        result.append((late - early) / early)
    return result


def predict_cut(train: list[dict], prefix: pd.DataFrame, temperature_c: float) -> float:
    """Ridge da cinética RGB com rótulos tardios winsorizados em 20 min."""
    slopes = []
    for channel in ("red", "green", "blue"):
        earlier = float(prefix.loc[prefix.time_min.between(10, 11, inclusive="left"), channel].median())
        later = float(prefix.loc[prefix.time_min.between(11, 12, inclusive="left"), channel].median())
        slopes.append((later - earlier) / earlier)
    if all(slope < 0 for slope in slopes):
        historical, _ = load_traces(ROOT / "TestesReais09Setembro.xlsx")
        signature = blue_signature(prefix)
        analogs = []
        for trace in historical.values():
            distance = float(np.linalg.norm(signature - blue_signature(trace)))
            analogs.append((distance, float(trace.time_min.iloc[-1])))
        nearest = sorted(analogs)[:4]
        return float(round(np.median([cut for _, cut in nearest])))
    x = np.asarray([features(row["prefix"], row["temperature_c"]) for row in train])
    y = np.asarray([min(row["cut_min"], 21.0) for row in train])
    model = make_pipeline(StandardScaler(), Ridge(alpha=0.05))
    model.fit(x, y)
    estimate = float(model.predict([features(prefix, temperature_c)])[0])
    return max(12.0, float(round(estimate)))
