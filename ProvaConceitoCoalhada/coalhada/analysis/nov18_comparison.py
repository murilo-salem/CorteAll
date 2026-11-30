"""Compara alternativas anteriores nos ensaios de 18/11, com decisão aos 12 min.

Por padrão, treina apenas nos dados anteriores; --incluir-outras-rodadas também
avalia leave-one-out em novembro, incluindo as outras oito rodadas no treino.
O segundo modo é exploratório e não simula a primeira aplicação em novembro.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from coalhada.analysis.oct30_evaluation import load_trials

ROOT = Path(__file__).resolve().parents[2]
WORKBOOK = ROOT / '18NovDados' / 'Repetiçoes 18.11.xlsx'
MODELS = {
    'Relógio fixo (17 min)': '67510f4',
    'Ridge RGB + razões ópticas': '0b56b00',
    'Ridge Blue isolado': 'bbf677a',
    'SVR RGB': '19c5dc4',
    'Ridge Blue com histórico': '3fd1834',
    'Pipeline outubro (arredondada)': 'eea5409',
}


def load_november():
    trials = []
    for name in pd.ExcelFile(WORKBOOK).sheet_names:
        data = pd.read_excel(WORKBOOK, sheet_name=name)
        marked = data.loc[data.iloc[:, 4].notna()]
        if len(marked) != 1:
            raise ValueError(f'{name}: esperado um ponto de corte anotado')
        raw = data.iloc[:, :4].copy()
        raw.columns = ['time_min', 'red', 'green', 'blue']
        raw = raw.apply(pd.to_numeric, errors='raise')
        if raw.time_min.isna().any() or not raw.time_min.is_monotonic_increasing:
            raise ValueError(f'{name}: tempo ausente ou fora de ordem')
        prefix = raw.loc[raw.time_min <= 12].copy()
        if prefix.isna().any().any():
            raise ValueError(f'{name}: dados ausentes antes de 12 minutos')
        prefix = prefix.groupby('time_min', as_index=False).mean()
        trials.append({'name': name, 'prefix': prefix, 'cut_min': float(marked.iloc[0, 0]),
                       'temperature_c': float('nan')})
    return trials


def load_candidate(commit):
    source = subprocess.check_output(
        ['git', 'show', f'{commit}:coalhada/analysis/oct30_candidate.py'],
        cwd=ROOT, text=True,
    )
    namespace = {'__name__': f'candidate_{commit}', '__file__': str(ROOT / 'candidate.py')}
    exec(compile(source, f'{commit}:oct30_candidate.py', 'exec'), namespace)
    return namespace['predict_cut']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--incluir-outras-rodadas', action='store_true')
    args = parser.parse_args()
    october, november = load_trials(), load_november()
    results = []
    for name, commit in MODELS.items():
        predict = load_candidate(commit)
        for i, row in enumerate(november):
            train = october + ([other for j, other in enumerate(november) if i != j]
                               if args.incluir_outras_rodadas else [])
            value = float(predict(train, row['prefix'].copy(), float('nan')))
            if not np.isfinite(value):
                raise ValueError(f'{name}: previsão inválida em {row["name"]}')
            results.append({'modelo': name, 'commit': commit, 'rodada': row['name'],
                            'corte_min': row['cut_min'], 'previsto_min': value,
                            'erro_absoluto_min': abs(value-row['cut_min'])})
    df = pd.DataFrame(results)
    print(df.groupby(['modelo','commit'], sort=False).erro_absoluto_min.agg(['mean','max']).sort_values('mean').to_string())
    print('\nDetalhes da alternativa com histórico:')
    print(df[df.modelo == 'Ridge Blue com histórico'].to_string(index=False))
    suffix = 'outubro_e_outras_rodadas' if args.incluir_outras_rodadas else 'treino_outubro'
    output = ROOT / 'coalhada/output' / f'nov18_comparacao_{suffix}.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(f'\nResultados: {output}')


if __name__ == '__main__':
    main()
