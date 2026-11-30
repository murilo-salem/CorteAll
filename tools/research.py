"""Export canonical trials and compare the two historical Ridge policies to C++."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument('research', type=Path)
parser.add_argument('seven', type=Path)
parser.add_argument('output', type=Path)
parser.add_argument('--binary', default='build/replay_ridge')
args = parser.parse_args()
root = args.research.resolve()
sys.path.insert(0, str(root))
import pandas as pd
import joblib
from coalhada.data.real_blue import load_traces
from coalhada.analysis import real_cut_operational as op, real_cut_quantized as quant
from coalhada.analysis import oct30_evaluation as octo, nov18_evaluation as nov
out = args.output
out.mkdir(parents=True, exist_ok=True)
manifest = []


def save(name, data, cut, label, temp=None):
    df = data.rename(columns={'time_min': 'time_s'}).copy()
    df['time_s'] *= 60
    df.to_csv(out / (name + '.csv'), index=False)
    manifest.append(dict(id=name, cut_s=cut * 60, source=label, temperature_c=temp))


calls, expected = [], []
traces, _ = load_traces(root / 'TestesReais09Setembro.xlsx')
for id, trace in traces.items():
    save(f'sep-{id}', trace, trace.time_min.iloc[-1], 'fim_provisorio')
for h, module, fname in [(15, op, 'operational'), (17, quant, 'quantized')]:
    artifact = joblib.load(root / f'coalhada/output/real_cut_{fname}_model.joblib')
    pipeline = artifact['model'] if h == 17 else artifact['model']['model']
    scale, ridge = pipeline[0], pipeline[1]
    for id, trace in traces.items():
        prefix = trace[trace.time_min < h]
        fn = quant.predict_live_quantized if h == 17 else op.predict_live
        alarm = fn(prefix, artifact, clock_min=h).alarm_min
        calls.append(dict(time=prefix.time_min.tolist(), blue=prefix.blue.tolist(), horizon=h,
                          coef=ridge.coef_.tolist(), mean=scale.mean_.tolist(), scale=scale.scale_.tolist(),
                          intercept=float(ridge.intercept_), fallback=28.54))
        expected.append((id,h,alarm))
result = subprocess.run([args.binary], input='\n'.join(map(json.dumps,calls)),text=True,capture_output=True,check=True)
actual = list(map(float,result.stdout.split()))
assert len(actual)==len(expected)
with (out/'ridge_parity.csv').open('w') as fp:
    w=csv.writer(fp);w.writerow(['scenario','horizon_min','reference_min','cpp_min'])
    for row,value in zip(expected,actual):
        w.writerow([*row,value])
        if abs(row[2]-value)>1.e-6:
            raise ValueError(f'Divergência Ridge {row}: {value}')
for trial in octo.load_trials():
    save('oct-'+trial['name'],trial['prefix'],trial['cut_min'],'anotado_prefixo_12min',trial['temperature_c'])
for trial in nov.load_november():
    save('nov-'+trial['name'],trial['trace'],trial['cut_min'],'anotado')
(out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
for folder,mod,name in [(root,'oct30_evaluation','oct8'),(root,'nov18_evaluation','nov9'),(args.seven,'nov18_evaluation','nov7')]:
    result=subprocess.run([sys.executable,'-m','coalhada.analysis.'+mod],cwd=folder,capture_output=True,text=True,check=True)
    (out/(name+'.txt')).write_text(result.stdout)
