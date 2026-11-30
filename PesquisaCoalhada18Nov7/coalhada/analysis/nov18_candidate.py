"""Previsão causal inicial por Ridge e curvas históricas de Blue."""
from functools import lru_cache
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from coalhada.analysis.real_cut_benchmark import ROOT
from coalhada.data.real_blue import load_traces


def signature(prefix):
    data = prefix.drop_duplicates('time_min')
    baseline = float(data.loc[data.time_min.between(2, 4, inclusive='left'), 'blue'].median())
    # Log-relative intensity expresses proportional color change on a scale
    # that is less sensitive to the absolute starting intensity.
    relative = np.log(data.blue.to_numpy(dtype=float) / baseline)
    times = data.time_min.to_numpy(dtype=float)
    # Include the observed horizon explicitly: unavailable later samples are not
    # treated as if the last known value had persisted until the training horizon.
    recent = times >= times[-1] - 2.0
    slope = float(np.polyfit(times[recent], relative[recent], 1)[0]) if recent.sum() >= 2 else 0.0
    return [*[float(np.interp(minute, times, relative)) for minute in (4, 6, 8, 10, 12)],
            float(times[-1]), float(relative[-1]), slope]


@lru_cache(maxsize=1)
def fit_model():
    from coalhada.analysis.oct30_evaluation import load_trials
    old, _ = load_traces(ROOT / 'TestesReais09Setembro.xlsx')
    train = load_trials()
    x = [signature(t) for t in old.values()] + [signature(t['prefix']) for t in train]
    y = [float(t.time_min.iloc[-1]) for t in old.values()] + [t['cut_min'] for t in train]
    model = make_pipeline(StandardScaler(), Ridge(alpha=5.0))
    model.fit(x, y, ridge__sample_weight=[0.2]*len(old)+[1.0]*len(train))
    return model, float(np.median(y))


def predict_cut(train, prefix, temperature_c):
    model, historical_median = fit_model()
    ridge_prediction = float(model.predict([signature(prefix)])[0])
    # A small prior blend limits downward extrapolation from sparse historical
    # signatures while keeping each forecast responsive to the observed prefix.
    return 0.9 * ridge_prediction + 0.1 * historical_median
