"""Causal two-stage alarm: forecast at 17 min, optionally update later.

The early forecast is committed immediately if it precedes the next decision
deadline. Otherwise, only continuing trials supply a second forecast.
Unobservable held-out trials incur a selection penalty and are reported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from coalhada.analysis.real_cut_advanced import frame_cache, predict
from coalhada.analysis.real_cut_benchmark import ROOT
from coalhada.data.real_blue import load_traces


EARLY = {"name": "pooled_linear_17_a1", "family": "ridge", "mode": "pooled",
         "representation": "linear", "horizon": 17.0, "alpha": 1.0}


def specifications() -> list[dict]:
    return [{"name": f"two_stage_{late:g}_m{margin:g}", "late": float(late), "margin": float(margin)}
            for late in (19, 20, 21, 22, 23, 24) for margin in (0.0, 1.0)]


def forecast(spec: dict, train: tuple[int, ...], test: tuple[int, ...], traces: dict, frames: dict) -> pd.DataFrame:
    first = predict(EARLY, train, test, traces, frames, None)
    second_ids = tuple(i for i in test if first[i] >= spec["late"] + spec["margin"])
    late_train = tuple(i for i in train if traces[i].time_min.iloc[-1] > spec["late"])
    late_spec = {**EARLY, "name": f"pooled_linear_{spec['late']:g}_a1", "horizon": spec["late"]}
    later = predict(late_spec, late_train, second_ids, traces, frames, None) if second_ids else {}
    rows = []
    for scenario in test:
        actual = float(traces[scenario].time_min.iloc[-1])
        early_branch = scenario not in second_ids
        observable = early_branch or actual > spec["late"]
        alarm = first[scenario] if early_branch else later[scenario]
        error = abs(alarm - actual) if observable else 10.0 + spec["late"] - actual
        rows.append({"scenario": scenario, "candidate": spec["name"], "actual_cut_min": actual,
                     "alarm_min": alarm if observable else np.nan, "absolute_error_min": error,
                     "observable": observable, "branch": "early" if early_branch else "late",
                     "early_forecast_min": first[scenario]})
    return pd.DataFrame(rows)


def evaluate(traces: dict, output: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    specs = specifications()
    frames = frame_cache(traces)
    digest = hashlib.sha256()
    for i in traces:
        digest.update(str(i).encode())
        digest.update(traces[i][["time_min", "blue"]].to_numpy(dtype="float64").tobytes())
    signature = digest.hexdigest()
    cache = output / "real_cut_adaptive_cache"

    def scored(spec, train, test):
        key = hashlib.sha256(json.dumps({"version": 1, "data": signature, "spec": spec,
                                         "train": train, "test": test}, sort_keys=True).encode()).hexdigest()[:24]
        path = cache / f"{key}.joblib"
        if path.exists():
            return joblib.load(path)
        result = forecast(spec, train, test, traces, frames)
        cache.mkdir(parents=True, exist_ok=True)
        joblib.dump(result, path)
        return result

    outer_rows, individual_rows, inner_rows = [], [], []
    for outer in traces:
        train = tuple(i for i in traces if i != outer)
        scores = []
        for spec in specs:
            parts = []
            for k in range(3):
                validation = tuple(train[k::3])
                inner_train = tuple(i for i in train if i not in validation)
                parts.append(scored(spec, inner_train, validation))
            scores.append(float(pd.concat(parts).absolute_error_min.mean()))
        choice = int(np.argmin(scores))
        selected = specs[choice]
        result = scored(selected, train, (outer,)).iloc[0].to_dict()
        result["inner_mae_min"] = scores[choice]
        outer_rows.append(result)
        for j, spec in enumerate(specs):
            inner_rows.append({"outer_scenario": outer, "candidate": spec["name"],
                               "inner_mae_min": scores[j], "selected": j == choice})
            individual_rows.extend(scored(spec, train, (outer,)).to_dict("records"))
        pd.DataFrame(outer_rows).to_csv(output / "real_cut_adaptive_outer.csv", index=False)
        pd.DataFrame(individual_rows).to_csv(output / "real_cut_adaptive_individual.csv", index=False)
        pd.DataFrame(inner_rows).to_csv(output / "real_cut_adaptive_inner.csv", index=False)
        print(f"Externo {len(outer_rows)}/{len(traces)}: {outer} -> {selected['name']}", flush=True)
    ranking = pd.DataFrame(individual_rows).groupby("candidate", as_index=False).agg(
        mae_min=("absolute_error_min", "mean"), max_min=("absolute_error_min", "max"),
        coverage=("observable", "sum"))
    ranking.sort_values("mae_min").to_csv(output / "real_cut_adaptive_ranking.csv", index=False)
    return pd.DataFrame(outer_rows), ranking.sort_values("mae_min")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=ROOT / "TestesReais09Setembro.xlsx")
    parser.add_argument("--output", type=Path, default=ROOT / "coalhada" / "output")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    traces, _ = load_traces(args.workbook)
    outer, ranking = evaluate(traces, args.output)
    print(f"Seleção aninhada: MAE={outer.absolute_error_min.mean():.3f}, "
          f"pior={outer.absolute_error_min.max():.3f}, cobertura={outer.observable.sum()}/{len(outer)}", flush=True)
    print(ranking.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
