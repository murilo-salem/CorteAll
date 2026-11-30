"""Simulação causal de alarme a cada 15 s, com penalidade para alarme ausente."""
from pathlib import Path
import numpy as np
import pandas as pd
from coalhada.analysis.nov18_candidate import predict_cut
from coalhada.analysis.oct30_evaluation import load_trials
ROOT = Path(__file__).resolve().parents[2]
WORKBOOK = ROOT / '18NovDados' / 'Repetiçoes 18.11.xlsx'
STEP = 0.25
START = 4.0
MISS_PENALTY_MIN = 60.0


def load_november():
    results = []
    for name in pd.ExcelFile(WORKBOOK).sheet_names:
        if name in {'Rodada 1', 'Rodada 6'}:
            continue
        df = pd.read_excel(WORKBOOK, sheet_name=name)
        marked = df[df.iloc[:, 4].notna()]
        if len(marked) != 1:
            raise ValueError(f'{name}: expected one cut annotation')
        raw = df.iloc[:, :4].copy()
        raw.columns = ['time_min', 'red', 'green', 'blue']
        raw = raw.apply(pd.to_numeric, errors='raise')
        cut = float(marked.iloc[0, 0])
        raw = raw.loc[raw.time_min <= cut]
        if raw.isna().any().any() or not raw.time_min.is_monotonic_increasing:
            raise ValueError(f'{name}: invalid observations before cut')
        raw = raw.groupby('time_min', as_index=False).mean()
        results.append({'name': name, 'trace': raw, 'cut_min': cut})
    if len(results) != 7:
        raise ValueError('expected seven November trials, excluding rounds 1 and 6')
    return results


def simulate(train, row):
    cut, trace = row['cut_min'], row['trace']
    # The cut only terminates the evaluation; neither time nor label reaches the model.
    for t in np.arange(START, cut + 1e-9, STEP):
        prefix = trace.loc[trace.time_min <= t].copy()
        prediction = float(predict_cut(train, prefix, float('nan')))
        if not np.isfinite(prediction):
            raise ValueError(f"{row['name']}: invalid prediction")
        if prediction <= t:
            return {'alarm_min': float(t), 'error_min': float(cut - t), 'miss': False}
    return {'alarm_min': None, 'error_min': MISS_PENALTY_MIN, 'miss': True}


def main():
    train = load_trials()
    scores = [simulate(train, row)['error_min'] for row in load_november()]
    print(f'{np.mean(scores):.9f}')

if __name__ == '__main__':
    main()
