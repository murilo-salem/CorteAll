"""Plot measured cut and out-of-fold predicted cut for every real collection.

The prediction CSV must come from the leave-one-trial-out evaluation of the
fixed 17-minute/30-second-grid policy; the final reading is visualization and
reference only, not a model input for the held-out collection.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from coalhada.analysis.real_cut_benchmark import ROOT
from coalhada.data.real_blue import load_traces


POLICY = "linear_17_grid_0.5"


def comparison_rows(traces: dict[int, pd.DataFrame], predictions: pd.DataFrame) -> pd.DataFrame:
    selected = predictions.loc[predictions.candidate == POLICY].copy()
    if selected.scenario.duplicated().any() or set(selected.scenario) != set(traces):
        raise ValueError("É necessária uma previsão leave-one-ensaio-out para cada coleta.")
    selected = selected.set_index("scenario").loc[list(traces)].reset_index()
    for row in selected.itertuples():
        actual = float(traces[row.scenario].time_min.iloc[-1])
        if not np.isclose(row.actual_cut_min, actual, atol=1e-6):
            raise ValueError(f"O corte de referência do cenário {row.scenario} difere da planilha.")
        if row.alarm_min < 17:
            raise ValueError(f"A previsão do cenário {row.scenario} antecede o compromisso aos 17 min.")
    selected["signed_error_min"] = selected.alarm_min - selected.actual_cut_min
    return selected


def plot_one(ax, trace: pd.DataFrame, actual: float, predicted: float, scenario: int,
             *, detailed: bool = False) -> None:
    time = trace.time_min.to_numpy(dtype=float)
    blue = trace.blue.to_numpy(dtype=float)
    ax.plot(time, blue, color="#3267a8", lw=1.7, marker="o", ms=2.8,
            label="Blue medido", zorder=2)
    ax.scatter([actual], [blue[-1]], s=36 if detailed else 25, color="#d94841", zorder=5)
    ax.axvline(17, color="#868e96", ls=":", lw=1.3, label="Previsão fixada: 17 min", zorder=1)
    ax.axvline(actual, color="#d94841", ls="-", lw=2.2,
               label=f"Corte de referência: {actual:.2f} min", zorder=3)
    ax.axvline(predicted, color="#2b8a3e", ls="--", lw=2.2,
               label=f"Corte previsto: {predicted:.2f} min", zorder=4)
    difference = predicted - actual
    direction = "atrasado" if difference > 1e-8 else "adiantado" if difference < -1e-8 else "exato"
    ax.set_title(f"Coleta {scenario} · erro {abs(difference):.2f} min ({direction})", fontsize=10)
    ax.set_xlim(min(0, float(time[0])) - .4, max(float(time[-1]), predicted) + 1.3)
    ax.grid(alpha=.22)
    ax.set_xlabel("Tempo desde o início (min)")
    ax.set_ylabel("Blue (unidade da planilha)")
    if detailed:
        ax.legend(loc="best", fontsize=8)


def render(traces: dict[int, pd.DataFrame], rows: pd.DataFrame, output: Path) -> tuple[Path, Path]:
    output.mkdir(parents=True, exist_ok=True)
    individual = output / "real_cut_collection_plots"
    individual.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(5, 3, figsize=(18, 21), constrained_layout=True)
    for ax, row in zip(axes.flat, rows.itertuples(index=False)):
        trace = traces[row.scenario]
        plot_one(ax, trace, row.actual_cut_min, row.alarm_min, row.scenario)
        single, single_ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
        plot_one(single_ax, trace, row.actual_cut_min, row.alarm_min, row.scenario, detailed=True)
        single.savefig(individual / f"coleta_{row.scenario:02d}_corte_real_vs_previsto.png",
                       dpi=180, bbox_inches="tight")
        plt.close(single)
    overview = output / "real_cut_all_collections_actual_vs_predicted.png"
    figure.suptitle("Ponto de corte por coleta — referência × previsão fora do treino", fontsize=17)
    handles = [
        Line2D([0], [0], color="#3267a8", marker="o", ms=4, lw=1.7),
        Line2D([0], [0], color="#868e96", ls=":", lw=1.3),
        Line2D([0], [0], color="#d94841", lw=2.2),
        Line2D([0], [0], color="#2b8a3e", ls="--", lw=2.2),
    ]
    figure.legend(handles, ["Blue medido", "Previsão fixada: 17 min",
                            "Corte de referência (última leitura)", "Corte previsto (LOSO)"],
                  loc="lower center", bbox_to_anchor=(0.5, -0.015), ncol=4, fontsize=10)
    figure.savefig(overview, dpi=180, bbox_inches="tight")
    plt.close(figure)
    rows.to_csv(output / "real_cut_all_collections_actual_vs_predicted.csv", index=False)
    return overview, individual


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=ROOT / "TestesReais09Setembro.xlsx")
    parser.add_argument("--predictions", type=Path,
                        default=ROOT / "coalhada" / "output" / "real_cut_quantized_individual.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "coalhada" / "output")
    args = parser.parse_args()
    traces, _ = load_traces(args.workbook)
    predictions = pd.read_csv(args.predictions)
    rows = comparison_rows(traces, predictions)
    overview, individual = render(traces, rows, args.output)
    print(f"Painel: {overview}")
    print(f"Gráficos individuais: {individual} ({len(rows)} coletas)")
    print(f"MAE: {abs(rows.signed_error_min).mean():.3f} min; pior: {abs(rows.signed_error_min).max():.3f} min")


if __name__ == "__main__":
    main()
