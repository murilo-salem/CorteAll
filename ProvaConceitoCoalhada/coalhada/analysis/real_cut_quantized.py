"""Avalia alertas de corte com arredondamento à cadência das leituras.

O Ridge aprende o tempo restante a partir de prefixos interpolados causalmente.
A validação interna escolhe horário de compromisso e grade de arredondamento,
sempre separando ensaios inteiros. Como essas opções foram descobertas nesta
mesma planilha, os resultados continuam exploratórios.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from coalhada.analysis.real_cut_advanced import frame_cache, predict, training_indices
from coalhada.analysis.real_cut_benchmark import FEATURES, ROOT
from coalhada.analysis.real_cut_followup import frame_for
from coalhada.analysis.real_cut_operational import (
    Alarm, build_frame_cache, fit_and_forecast, replay_committed,
)
from coalhada.data.real_blue import load_traces


def specifications() -> list[dict]:
    """Combina dois horários de compromisso com quatro grades de alerta."""
    return [{"name": f"linear_{horizon:g}_grid_{step:g}", "horizon": horizon, "step": step}
            for horizon in (15.0, 17.0) for step in (0.0, 0.25, 0.5, 1.0)]


def model_spec(horizon: float) -> dict:
    """Especificação compartilhada com o avaliador de modelos avançados."""
    return {"name": f"pooled_linear_{horizon:g}_a1", "family": "ridge", "mode": "pooled",
            "representation": "linear", "horizon": horizon, "alpha": 1.0}


def apply_grid(value: float, horizon: float, step: float) -> float:
    """Arredonda o alerta sem permitir horário anterior ao compromisso."""
    return max(horizon, step * round(value / step) if step else value)


def fit_operational_model(traces: dict) -> dict:
    """Ajusta nos ensaios disponíveis a mesma regra avaliada por LOSO."""
    spec = model_spec(17.0)
    x_parts, y_parts, weights = [], [], []
    for scenario, trace in traces.items():
        frame = frame_for(trace, "interpolate_linear_0.5_nogap")
        indices = training_indices(trace, spec)
        # O último instante entra somente no alvo (tempo restante); a última
        # leitura de Blue nunca integra os atributos usados para treinamento.
        x_parts.append(frame.iloc[indices][list(FEATURES)].to_numpy(dtype=float))
        y_parts.append(float(trace.time_min.iloc[-1]) - trace.time_min.iloc[indices].to_numpy(dtype=float))
        # Cada ensaio recebe peso total igual, apesar de fornecer vários prefixos.
        weights.extend([1 / len(indices)] * len(indices))
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    model.fit(np.vstack(x_parts), np.concatenate(y_parts),
              ridge__sample_weight=np.asarray(weights) * len(traces))
    return {"model": model, "columns": list(FEATURES), "horizon_min": 17.0,
            "grid_min": 0.5, "trial_count": len(traces), "target": "last_reading_provisional"}


def predict_live_quantized(prefix: pd.DataFrame, artifact: dict, *, clock_min: float | None = None) -> Alarm:
    """Confirma uma vez aos 17 min; leituras posteriores não mudam o alerta."""
    if not {"time_min", "blue"}.issubset(prefix.columns):
        raise ValueError("O prefixo precisa de time_min e blue.")
    if prefix.time_min.duplicated().any() or not prefix.time_min.is_monotonic_increasing:
        raise ValueError("Leituras precisam de tempo estritamente crescente.")
    if len(prefix) == 0:
        return Alarm(None, None, "observing")
    clock = float(prefix.time_min.iloc[-1] if clock_min is None else clock_min)
    if clock < float(prefix.time_min.iloc[-1]):
        raise ValueError("O relógio não pode anteceder a última leitura disponível.")
    horizon = float(artifact["horizon_min"])
    if clock < horizon:
        return Alarm(None, None, "observing")
    # O relógio pode chegar a 17 min sem nova leitura. Nesse caso, usa-se a
    # última leitura estritamente anterior, nunca a leitura do próprio corte.
    eligible = prefix.loc[prefix.time_min < horizon].reset_index(drop=True)
    if len(eligible) < 3:
        return Alarm(None, None, "unobservable")
    frame = frame_for(eligible, "interpolate_linear_0.5_nogap")
    remaining = float(artifact["model"].predict(frame.iloc[[-1]][artifact["columns"]].to_numpy(dtype=float))[0])
    proposal = float(eligible.time_min.iloc[-1]) + remaining
    # O valor previsto é um horário absoluto de corte, quantizado a 30 s.
    alarm = apply_grid(proposal, horizon, float(artifact["grid_min"]))
    return Alarm(horizon, alarm, "fired" if clock >= alarm else "scheduled")


def evaluate(traces: dict, output: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """LOSO externo; seleção de prazo e grade somente nos 14 ensaios internos."""
    frames = frame_cache(traces)
    specs = specifications()
    outer_rows, individual_rows, inner_rows = [], [], []
    for outer in traces:
        train = tuple(i for i in traces if i != outer)
        inner_predictions = {}
        # Em cada dobra interna, nenhum prefixo do ensaio validado entra no ajuste.
        for horizon in (15.0, 17.0):
            for k in range(3):
                validation = tuple(train[k::3])
                inner_train = tuple(i for i in train if i not in validation)
                inner_predictions.update({(horizon, i): forecast for i, forecast in predict(
                    model_spec(horizon), inner_train, validation, traces, frames, None).items()})
        scores = []
        for spec in specs:
            errors = [abs(apply_grid(inner_predictions[(spec["horizon"], i)], spec["horizon"], spec["step"])
                          - float(traces[i].time_min.iloc[-1])) for i in train]
            scores.append(float(np.mean(errors)))
        # Prefer lower complexity for exact ties: specifications() lists no grid first.
        choice = int(np.argmin(scores))
        # O ensaio externo só é previsto depois de fixada a escolha interna.
        outer_predictions = {h: predict(model_spec(h), train, (outer,), traces, frames, None)[outer]
                             for h in (15.0, 17.0)}
        actual = float(traces[outer].time_min.iloc[-1])
        for j, spec in enumerate(specs):
            alarm = apply_grid(outer_predictions[spec["horizon"]], spec["horizon"], spec["step"])
            row = {"scenario": outer, "candidate": spec["name"], "actual_cut_min": actual,
                   "alarm_min": alarm, "absolute_error_min": abs(alarm - actual)}
            individual_rows.append(row)
            inner_rows.append({"outer_scenario": outer, "candidate": spec["name"],
                               "inner_mae_min": scores[j], "selected": j == choice})
            if j == choice:
                outer_rows.append({**row, "inner_mae_min": scores[j]})
        pd.DataFrame(outer_rows).to_csv(output / "real_cut_quantized_outer.csv", index=False)
        pd.DataFrame(individual_rows).to_csv(output / "real_cut_quantized_individual.csv", index=False)
        pd.DataFrame(inner_rows).to_csv(output / "real_cut_quantized_inner.csv", index=False)
        print(f"Externo {len(outer_rows)}/{len(traces)}: {outer} -> {specs[choice]['name']}", flush=True)
    ranking = pd.DataFrame(individual_rows).groupby("candidate", as_index=False).agg(
        mae_min=("absolute_error_min", "mean"), max_min=("absolute_error_min", "max"))
    ranking.sort_values("mae_min").to_csv(output / "real_cut_quantized_ranking.csv", index=False)
    return pd.DataFrame(outer_rows), ranking.sort_values("mae_min")


def summarize(traces: dict, output: Path, outer: pd.DataFrame) -> pd.DataFrame:
    """Compara controle antigo, regra fixa de 17 min e escolha interna."""
    control = {"name": "legacy_ridge_all", "model": "legacy"}
    control_frames = build_frame_cache(traces, [control])
    baseline = {}
    for scenario in traces:
        train = tuple(i for i in traces if i != scenario)
        paths = fit_and_forecast(control, train, (scenario,), traces, control_frames)
        baseline[scenario] = float(replay_committed(
            traces[scenario], paths[scenario], {"mode": "freeze", "deadline": 15.0}).alarm_min)
    individual = pd.read_csv(output / "real_cut_quantized_individual.csv")
    fixed = individual.loc[individual.candidate == "linear_17_grid_0.5"].set_index("scenario")
    selected = outer.set_index("scenario")
    comparison = pd.DataFrame({
        "actual_cut_min": [float(traces[i].time_min.iloc[-1]) for i in traces],
        "baseline_alarm_min": [baseline[i] for i in traces],
        "fixed_alarm_min": fixed.loc[list(traces), "alarm_min"].to_numpy(),
        "nested_alarm_min": selected.loc[list(traces), "alarm_min"].to_numpy(),
    }, index=pd.Index(traces, name="scenario"))
    for key in ("baseline", "fixed", "nested"):
        comparison[f"{key}_error_min"] = abs(comparison[f"{key}_alarm_min"] - comparison.actual_cut_min)
    comparison.to_csv(output / "real_cut_quantized_comparison.csv")
    rng = np.random.default_rng(824)
    sample_indices = rng.integers(0, len(comparison), (20000, len(comparison)))
    rows = []
    base_error = comparison.baseline_error_min.to_numpy()
    for key in ("baseline", "fixed", "nested"):
        errors = comparison[f"{key}_error_min"].to_numpy()
        improvement = base_error - errors
        # Reamostra ensaios inteiros. O intervalo é descritivo: não corrige a
        # escolha retrospectiva desta regra após várias buscas na planilha.
        bootstrap = improvement[sample_indices].mean(axis=1)
        rows.append({"procedure": key, "mae_min": float(errors.mean()),
                     "median_error_min": float(np.median(errors)), "max_error_min": float(errors.max()),
                     "within_1min": int(sum(errors <= 1)), "within_2min": int(sum(errors <= 2)),
                     "improvement_vs_baseline_min": float(improvement.mean()),
                     "bootstrap_95_low_min": float(np.quantile(bootstrap, .025)),
                     "bootstrap_95_high_min": float(np.quantile(bootstrap, .975))})
    summary = pd.DataFrame(rows)
    summary.to_csv(output / "real_cut_quantized_summary.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    positions = np.arange(len(comparison))
    axes[0].plot(positions, comparison.baseline_error_min, "o-", label="Ridge aos 15 min")
    axes[0].plot(positions, comparison.fixed_error_min, "o-", label="Grade 0,5 min aos 17 min")
    axes[0].plot(positions, comparison.nested_error_min, "o-", alpha=.7, label="Escolha interna")
    axes[0].set_xticks(positions, comparison.index, rotation=45)
    axes[0].axhline(1, color="gray", ls="--", lw=1)
    axes[0].set(xlabel="Cenário", ylabel="Erro absoluto (min)", title="Erro por ensaio")
    axes[0].legend(fontsize=8)
    axes[1].scatter(comparison.actual_cut_min, comparison.fixed_alarm_min, label="Regra fixa", s=45)
    axes[1].scatter(comparison.actual_cut_min, comparison.nested_alarm_min, label="Escolha interna", s=30,
                    marker="x")
    limits = [min(comparison.actual_cut_min.min(), comparison.fixed_alarm_min.min()) - 1,
              max(comparison.actual_cut_min.max(), comparison.fixed_alarm_min.max()) + 1]
    axes[1].plot(limits, limits, "k--", lw=1)
    axes[1].set(xlabel="Última leitura (min)", ylabel="Alerta (min)", title="Previsão versus referência")
    axes[1].legend(fontsize=8)
    fig.savefig(output / "real_cut_quantized_summary.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return summary


def main():
    """Gera métricas e artefato; não sobrescreve o modelo legado."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=ROOT / "TestesReais09Setembro.xlsx")
    parser.add_argument("--output", type=Path, default=ROOT / "coalhada" / "output")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    traces, _ = load_traces(args.workbook)
    outer, ranking = evaluate(traces, args.output)
    summary = summarize(traces, args.output, outer)
    joblib.dump(fit_operational_model(traces), args.output / "real_cut_quantized_model.joblib")
    print(f"Seleção aninhada: MAE={outer.absolute_error_min.mean():.3f}, "
          f"máximo={outer.absolute_error_min.max():.3f}", flush=True)
    print(ranking.to_string(index=False), flush=True)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
