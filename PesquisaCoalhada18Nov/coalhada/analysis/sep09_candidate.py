"""Candidato modificável pelo AutoResearch para os ensaios de setembro.

Cada previsão recebe apenas a própria série até 12 minutos. Os rótulos e
prefixos dos outros ensaios estão em ``train`` para calibração causal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from coalhada.analysis.real_cut_benchmark import FEATURES
from coalhada.analysis.real_cut_followup import frame_for


def features(prefix: pd.DataFrame) -> pd.DataFrame:
    return frame_for(prefix, "interpolate_pchip_1_nogap")[list(FEATURES)]


def predict_cut(train: list[dict], prefix: pd.DataFrame) -> float:
    """Ridge do tempo restante com vários prefixos causais por ensaio."""
    x_parts, y_parts, weights = [], [], []
    for row in train:
        frame = features(row["prefix"]).loc[lambda data: data.time_min >= 9.0]
        x_parts.append(frame.to_numpy(dtype=float))
        y_parts.append(np.full(len(frame), row["cut_min"], dtype=float))
        weights.extend([1 / len(frame)] * len(frame))
    model = make_pipeline(StandardScaler(), HuberRegressor(epsilon=1.01, alpha=1.0,
                                                           max_iter=1000))
    model.fit(np.vstack(x_parts), np.concatenate(y_parts),
              huberregressor__sample_weight=np.asarray(weights) * len(train))
    last = features(prefix).iloc[[-1]]
    predicted_cut = float(model.predict(last.to_numpy(dtype=float))[0])
    cadence = float(np.median(np.diff(prefix.time_min.to_numpy(dtype=float))))
    origin = float(prefix.time_min.iloc[-1])
    quantized_cut = origin + cadence * round((predicted_cut - origin) / cadence)
    return max(12.0, quantized_cut)
