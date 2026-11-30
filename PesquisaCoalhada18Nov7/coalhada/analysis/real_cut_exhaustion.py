"""Bounded exploration of later and online cut alarms on the existing trials.

Run with ``python -m coalhada.analysis.real_cut_exhaustion``. All metrics are
retrospective: earlier work already selected model features on this workbook.
No held-out trial's endpoint or final signal reading is used to issue an alarm.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from coalhada.analysis.real_cut_advanced import training_indices
from coalhada.analysis.real_cut_benchmark import FEATURES, ROOT
from coalhada.analysis.real_cut_followup import frame_for
from coalhada.analysis.real_cut_quantized import apply_grid, model_spec
from coalhada.analysis.real_cut_raw_audit import audit
from coalhada.data.real_blue import load_traces


HORIZONS = (17.0, 17.5, 18.0, 18.5, 19.0, 19.5)
POLICIES = ("advance_only", "bounded_revision", "confirmed_revision")
CANDIDATES = ("fixed_17",) + tuple(f"fixed_{h:g}" for h in HORIZONS[1:]) + POLICIES


def feature_cache(traces: dict[int, pd.DataFrame]) -> dict[int, pd.DataFrame]:
    return {i: frame_for(trace, "interpolate_linear_0.5_nogap") for i, trace in traces.items()}


def fit_ridge(train_ids: tuple[int, ...], traces: dict, frames: dict):
    """Match the incumbent's pooled, trial-balanced training exactly."""
    x_parts, y_parts, weights = [], [], []
    for scenario in train_ids:
        trace = traces[scenario]
        indices = training_indices(trace, model_spec(17.0))
        x_parts.append(frames[scenario].iloc[indices][list(FEATURES)].to_numpy(dtype=float))
        y_parts.append(float(trace.time_min.iloc[-1]) - trace.time_min.iloc[indices].to_numpy(dtype=float))
        weights.extend([1 / len(indices)] * len(indices))
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    model.fit(np.vstack(x_parts), np.concatenate(y_parts),
              ridge__sample_weight=np.asarray(weights) * len(train_ids))
    return model


def prediction_path(model, trace: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    """One causal forecast per available reading; exclude the final reading."""
    times = trace.time_min.iloc[2:-1].to_numpy(dtype=float)
    x = frame.iloc[2:-1][list(FEATURES)].to_numpy(dtype=float)
    forecast = times + model.predict(x)
    return pd.DataFrame({"reading_min": times, "forecast_min": forecast})


def fixed_alarm(path: pd.DataFrame, horizon: float) -> tuple[float, float]:
    eligible = path.loc[path.reading_min < horizon]
    if eligible.empty:
        raise ValueError(f"Menos de três leituras antes de {horizon:g} min.")
    estimate = float(eligible.forecast_min.iloc[-1])
    return apply_grid(estimate, horizon, 0.5), horizon


def online_alarm(path: pd.DataFrame, policy: str) -> tuple[float, float, int]:
    """Replay clock and readings without observing stream termination.

    The alert is always scheduled at 17 min. A reading cannot revise an alert
    that the clock would already have fired. Clock ticks need no new reading.
    """
    if policy not in POLICIES:
        raise ValueError(policy)
    scheduled, committed = fixed_alarm(path, 17.0)
    previous_forecast = float(path.loc[path.reading_min < 17, "forecast_min"].iloc[-1])
    revisions = 0
    for row in path.loc[path.reading_min >= 17].itertuples(index=False):
        now = float(row.reading_min)
        if scheduled <= now:
            break  # Clock alarm fired before this reading was acquired.
        proposed = apply_grid(float(row.forecast_min), now, 0.5)
        if policy == "advance_only":
            updated = min(scheduled, proposed)
        elif policy == "bounded_revision":
            updated = max(now, scheduled + float(np.clip(proposed - scheduled, -0.5, 0.5)))
        else:
            agreed = abs(float(row.forecast_min) - previous_forecast) <= 1.0
            updated = proposed if agreed else scheduled
        previous_forecast = float(row.forecast_min)
        if abs(updated - scheduled) > 1e-9:
            scheduled = updated
            revisions += 1
        if scheduled <= now:
            break
    return float(scheduled), committed, revisions


def candidate_alarms(path: pd.DataFrame) -> dict[str, tuple[float, float, int]]:
    result = {f"fixed_{h:g}": (*fixed_alarm(path, h), 0) for h in HORIZONS}
    result.update({name: online_alarm(path, name) for name in POLICIES})
    return result


def predict_many(train_ids: tuple[int, ...], test_ids: tuple[int, ...], traces: dict,
                 frames: dict) -> dict[int, dict[str, tuple[float, float, int]]]:
    model = fit_ridge(train_ids, traces, frames)
    return {i: candidate_alarms(prediction_path(model, traces[i], frames[i])) for i in test_ids}


def evaluate(traces: dict, frames: dict, output: Path, deadline: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """External LOSO plus 3-fold trial-grouped candidate selection."""
    ids = tuple(traces)
    individual, selected_rows, inner_rows = [], [], []
    for heldout in ids:
        if time.monotonic() > deadline:
            break
        train = tuple(i for i in ids if i != heldout)
        inner = {}
        for fold in range(3):
            valid = tuple(train[fold::3])
            inner_train = tuple(i for i in train if i not in valid)
            inner.update(predict_many(inner_train, valid, traces, frames))
        scores = {candidate: float(np.mean([
            abs(inner[i][candidate][0] - float(traces[i].time_min.iloc[-1])) for i in train
        ])) for candidate in CANDIDATES}
        choice = min(CANDIDATES, key=lambda name: (scores[name], CANDIDATES.index(name)))
        outer = predict_many(train, (heldout,), traces, frames)[heldout]
        actual = float(traces[heldout].time_min.iloc[-1])
        for candidate in CANDIDATES:
            alarm, committed, revisions = outer[candidate]
            row = {"scenario": heldout, "candidate": candidate, "actual_cut_min": actual,
                   "committed_at_min": committed, "alarm_min": alarm,
                   "signed_error_min": alarm - actual, "absolute_error_min": abs(alarm - actual),
                   "revisions": revisions, "inner_mae_min": scores[candidate],
                   "selected_by_inner_cv": candidate == choice}
            individual.append(row)
            inner_rows.append({"outer_scenario": heldout, "candidate": candidate,
                               "inner_mae_min": scores[candidate], "selected": candidate == choice})
            if candidate == choice:
                selected_rows.append(row)
        # Checkpoint after each independent held-out trial.
        pd.DataFrame(individual).to_csv(output / "real_cut_exhaustion_individual.csv", index=False)
        pd.DataFrame(inner_rows).to_csv(output / "real_cut_exhaustion_inner.csv", index=False)
        pd.DataFrame(selected_rows).to_csv(output / "real_cut_exhaustion_selected.csv", index=False)
        print(f"LOSO {len(selected_rows)}/{len(ids)}: {heldout} -> {choice}", flush=True)
    return pd.DataFrame(individual), pd.DataFrame(selected_rows)


def ranking(individual: pd.DataFrame, selected: pd.DataFrame, output: Path) -> pd.DataFrame:
    rows = []
    for name in CANDIDATES:
        subset = individual.loc[individual.candidate == name]
        errors = subset.absolute_error_min.to_numpy()
        rows.append({"candidate": name, "mae_min": float(errors.mean()),
                     "median_min": float(np.median(errors)), "max_min": float(errors.max()),
                     "within_1min": int(sum(errors <= 1)), "coverage": len(errors),
                     "mean_revisions": float(subset.revisions.mean())})
    if len(selected):
        errors = selected.absolute_error_min.to_numpy()
        rows.append({"candidate": "inner_selection", "mae_min": float(errors.mean()),
                     "median_min": float(np.median(errors)), "max_min": float(errors.max()),
                     "within_1min": int(sum(errors <= 1)), "coverage": len(errors),
                     "mean_revisions": float(selected.revisions.mean())})
    result = pd.DataFrame(rows).sort_values("mae_min")
    result.to_csv(output / "real_cut_exhaustion_ranking.csv", index=False)
    return result


def influence_and_paired(individual: pd.DataFrame, selected: pd.DataFrame, output: Path) -> None:
    wide = individual.pivot(index="scenario", columns="candidate", values="absolute_error_min")
    baseline = wide.fixed_17.to_numpy()
    rng = np.random.default_rng(825)
    samples = rng.integers(0, len(wide), (20000, len(wide)))
    paired, influence = [], []
    for name in list(CANDIDATES) + ["inner_selection"]:
        if name == "inner_selection":
            errors = selected.set_index("scenario").loc[wide.index, "absolute_error_min"].to_numpy()
        else:
            errors = wide[name].to_numpy()
        delta = baseline - errors
        means = delta[samples].mean(axis=1)
        paired.append({"candidate": name, "mean_improvement_min": float(delta.mean()),
                       "improved": int(sum(delta > 0)), "worsened": int(sum(delta < 0)),
                       "tied": int(sum(delta == 0)), "bootstrap_descriptive_low": float(np.quantile(means, .025)),
                       "bootstrap_descriptive_high": float(np.quantile(means, .975))})
        for k, scenario in enumerate(wide.index):
            keep = np.arange(len(wide)) != k
            influence.append({"candidate": name, "omitted_scenario": scenario,
                              "mae_without_min": float(errors[keep].mean()),
                              "improvement_without_min": float(delta[keep].mean())})
    pd.DataFrame(paired).to_csv(output / "real_cut_exhaustion_paired.csv", index=False)
    pd.DataFrame(influence).to_csv(output / "real_cut_exhaustion_influence.csv", index=False)


def audit_data(workbook: Path, traces: dict, output: Path) -> dict:
    audit_rows, recovered = audit(workbook)
    audit_rows.to_csv(output / "real_cut_exhaustion_raw_audit.csv", index=False)
    rows = []
    for scenario, trace in traces.items():
        t = trace.time_min.to_numpy(dtype=float)
        match = audit_rows.loc[audit_rows.scenario == scenario].iloc[0]
        rows.append({"scenario": scenario, "readings": len(trace), "final_min": float(t[-1]),
                     "final_time_inferred": bool(trace.time_inferred.iloc[-1]),
                     "max_gap_min": float(np.diff(t).max()),
                     "raw_log_exact_blue_match": bool(match.complete_exact_blue_match),
                     "raw_time_recovered": int(match.recovered_timestamps)})
    pd.DataFrame(rows).to_csv(output / "real_cut_exhaustion_data_quality.csv", index=False)
    book = load_workbook(workbook, read_only=True, data_only=True)
    inventory = []
    for sheet_name in ("Agregado de dados", "Normalizacao de dados"):
        if sheet_name not in book.sheetnames:
            continue
        header = next(book[sheet_name].values)
        for column in header:
            if column is None:
                continue
            name = str(column)
            source = ("Blue bruto" if name.endswith(". Blue") and sheet_name == "Agregado de dados" else
                      "cópia de Blue" if name.endswith(". Blue") else
                      "derivado de Blue" if any(token in name for token in ("d(B)/d(T)", "B(t)-B(0)", "Norm"))
                      else "identificador ou tempo")
            inventory.append({"sheet": sheet_name, "column": name, "source_class": source,
                              "used_as_independent_signal": source == "Blue bruto"})
    book.close()
    pd.DataFrame(inventory).to_csv(output / "real_cut_exhaustion_input_inventory.csv", index=False)
    # Derivatives and normalizations are transformations of Blue, not additional
    # sensors. We recompute all features causally rather than reading these cells.
    return recovered


def jittered(traces: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    changed = {}
    for i, trace in traces.items():
        alternative = trace.copy()
        t = trace.time_min.to_numpy(dtype=float).copy()
        t[1:-1] += rng.uniform(-0.05, 0.05, len(t) - 2)
        if np.any(np.diff(t) <= 0):
            raise ValueError("Perturbação criou tempos não crescentes.")
        alternative["time_min"] = t
        changed[i] = alternative
    return changed


def one_reading_missing(traces: dict) -> dict:
    changed = {}
    for i, trace in traces.items():
        candidates = np.arange(2, len(trace) - 1)
        index = int(min(candidates, key=lambda k: abs(float(trace.time_min.iloc[k]) - 16.5)))
        changed[i] = trace.drop(trace.index[index]).reset_index(drop=True)
    return changed


def robustness(traces: dict, recovered: dict, names: tuple[str, ...], output: Path,
               deadline: float) -> pd.DataFrame:
    variants = (("recovered_exact_logs", recovered), ("clock_jitter_825", jittered(traces, 825)),
                ("clock_jitter_826", jittered(traces, 826)),
                ("drop_one_reading", one_reading_missing(traces)))
    rows = []
    for variant, changed in variants:
        if time.monotonic() > deadline:
            break
        frames = feature_cache(changed)
        for scenario in changed:
            train = tuple(i for i in changed if i != scenario)
            model = fit_ridge(train, changed, frames)
            alarms = candidate_alarms(prediction_path(model, changed[scenario], frames[scenario]))
            actual = float(changed[scenario].time_min.iloc[-1])
            for name in names:
                alarm = alarms[name][0]
                rows.append({"variant": variant, "scenario": scenario, "candidate": name,
                             "actual_cut_min": actual, "alarm_min": alarm,
                             "absolute_error_min": abs(alarm - actual)})
        pd.DataFrame(rows).to_csv(output / "real_cut_exhaustion_robustness.csv", index=False)
        print(f"Sensibilidade: {variant}", flush=True)
    return pd.DataFrame(rows)


def make_plots(individual: pd.DataFrame, selected: pd.DataFrame, output: Path) -> None:
    wide = individual.pivot(index="scenario", columns="candidate", values="absolute_error_min")
    fixed = [f"fixed_{h:g}" for h in HORIZONS]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    axes[0].plot(HORIZONS, [wide[name].mean() for name in fixed], "o-")
    axes[0].axhline(wide.fixed_17.mean(), color="gray", linestyle="--")
    axes[0].set(xlabel="Compromisso (min)", ylabel="MAE (min)", title="Decisão fixa mais tardia")
    best_later = min(fixed[1:], key=lambda name: wide[name].mean())
    best_online = min(POLICIES, key=lambda name: wide[name].mean())
    x = np.arange(len(wide))
    axes[1].plot(x, wide.fixed_17, "ko-", label="Atual: 17 min")
    axes[1].plot(x, wide[best_later], "o-", label=f"Mais tarde: {best_later}")
    axes[1].plot(x, wide[best_online], ".-", alpha=.7, label=f"Online: {best_online}")
    if len(selected) == len(wide):
        axes[1].plot(x, selected.set_index("scenario").loc[wide.index, "absolute_error_min"],
                     "x-", label="Escolha interna")
    axes[1].set_xticks(x, wide.index)
    axes[1].set(xlabel="Ensaio", ylabel="Erro absoluto (min)", title="Erro por ensaio")
    axes[1].legend(fontsize=8)
    fig.savefig(output / "real_cut_exhaustion_summary.png", dpi=160)
    plt.close(fig)


def forecast_paths(traces: dict, frames: dict, output: Path) -> pd.DataFrame:
    """LOSO forecast trajectory for diagnosis, never used to select a policy."""
    rows = []
    for scenario, trace in traces.items():
        train = tuple(i for i in traces if i != scenario)
        model = fit_ridge(train, traces, frames)
        path = prediction_path(model, trace, frames[scenario])
        for reading, forecast in path.itertuples(index=False):
            rows.append({"scenario": scenario, "reading_min": float(reading),
                         "forecast_min": float(forecast),
                         "actual_cut_min": float(trace.time_min.iloc[-1])})
    result = pd.DataFrame(rows)
    result.to_csv(output / "real_cut_exhaustion_forecast_paths.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for ax, scenario in zip(axes, (8, 11, 21)):
        subset = result.loc[result.scenario == scenario]
        ax.plot(subset.reading_min, subset.forecast_min, ".-", label="Previsão causal")
        ax.axhline(float(subset.actual_cut_min.iloc[0]), color="tab:red", linestyle="--",
                   label="Última leitura")
        ax.axvline(17, color="gray", linestyle=":", label="Decisão atual")
        ax.set(xlabel="Leitura disponível até (min)", ylabel="Corte previsto (min)",
               title=f"Ensaio {scenario}")
    axes[0].legend(fontsize=8)
    fig.savefig(output / "real_cut_exhaustion_difficult_paths.png", dpi=160)
    plt.close(fig)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=ROOT / "TestesReais09Setembro.xlsx")
    parser.add_argument("--output", type=Path, default=ROOT / "coalhada" / "output")
    parser.add_argument("--time-budget-min", type=float, default=240.0)
    args = parser.parse_args()
    if args.time_budget_min <= 0:
        parser.error("--time-budget-min precisa ser positivo")
    deadline = time.monotonic() + 60 * args.time_budget_min
    args.output.mkdir(parents=True, exist_ok=True)
    traces, _ = load_traces(args.workbook)
    if min(float(t.time_min.iloc[-1]) for t in traces.values()) <= max(HORIZONS):
        raise ValueError("Há corte antes do último compromisso fixo predefinido.")
    recovered = audit_data(args.workbook, traces, args.output)
    frames = feature_cache(traces)
    individual, selected = evaluate(traces, frames, args.output, deadline)
    result = ranking(individual, selected, args.output)
    if selected.scenario.nunique() != len(traces):
        print("Limite de tempo atingido: avaliação parcial; sem promoção de candidato.")
        return
    influence_and_paired(individual, selected, args.output)
    best = str(result.loc[result.candidate != "inner_selection", "candidate"].iloc[0])
    best_later = min((f"fixed_{h:g}" for h in HORIZONS[1:]),
                     key=lambda name: float(result.loc[result.candidate == name, "mae_min"].iloc[0]))
    best_online = min(POLICIES,
                      key=lambda name: float(result.loc[result.candidate == name, "mae_min"].iloc[0]))
    robust = robustness(traces, recovered,
                        tuple(dict.fromkeys(("fixed_17", best, best_later, best_online))),
                        args.output, deadline)
    make_plots(individual, selected, args.output)
    if time.monotonic() <= deadline:
        forecast_paths(traces, frames, args.output)
    print(result.to_string(index=False))
    if len(robust):
        print(robust.groupby(["variant", "candidate"]).absolute_error_min.mean().unstack().round(3))


if __name__ == "__main__":
    main()
