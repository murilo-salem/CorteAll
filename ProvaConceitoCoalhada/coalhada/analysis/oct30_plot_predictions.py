"""Gráficos dos oito cortes de 30 de outubro previstos aos 12 minutos.

As previsões são refeitas por validação ensaio-fora. A parte da curva após
12 minutos aparece apenas para visualização e nunca entra no preditor.

Uso: ``python -m coalhada.analysis.oct30_plot_predictions``.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from coalhada.analysis.oct30_evaluation import DATA_DIR, HORIZON_MIN, evaluate, load_trials
from coalhada.analysis.real_cut_benchmark import ROOT


OUTPUT_DIR = ROOT / "coalhada" / "output"
BG = "#091522"
PANEL = "#102338"
GRID = "#2c455b"
TEXT = "#e5f1f7"
CYAN = "#45d5ed"
FUTURE = "#71869b"
ACTUAL = "#ffc266"
PREDICTED = "#57e2a0"
DECISION = "#bdc9d4"


def full_traces(directory: Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    """Lê as séries completas para desenhar o contexto após a previsão."""
    traces: dict[str, pd.DataFrame] = {}
    for path in directory.glob("Log*.txt"):
        match = re.match(r"Log(\d+)", path.name, re.IGNORECASE)
        if match is None:
            continue
        name = f"log{match.group(1)}"
        if name in traces:
            raise ValueError(f"Mais de um arquivo para {name}")
        trace = pd.read_csv(path, sep=";", skiprows=6).rename(
            columns={"t(min)": "time_min", "Blue": "blue"})
        trace = trace[["time_min", "blue"]].apply(pd.to_numeric, errors="raise")
        if trace.isna().any().any() or not trace.time_min.is_monotonic_increasing:
            raise ValueError(f"Leituras inválidas em {path.name}")
        traces[name] = trace.groupby("time_min", as_index=False).mean()
    return traces


def style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=TEXT, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.grid(color=GRID, alpha=0.7, linewidth=0.65)
    ax.set_axisbelow(True)


def draw(ax: plt.Axes, trace: pd.DataFrame, row: dict, *, detailed: bool) -> None:
    time = trace.time_min.to_numpy(dtype=float)
    blue = trace.blue.to_numpy(dtype=float)
    before = time <= HORIZON_MIN
    after = time >= HORIZON_MIN
    ax.plot(time[before], blue[before], color=CYAN, lw=2.0, zorder=3)
    if after.any():
        bridge = max(0, int(np.flatnonzero(after)[0]) - 1)
        ax.plot(time[bridge:], blue[bridge:], color=FUTURE, lw=1.45, alpha=0.9, zorder=2)

    actual = float(row["actual_min"])
    predicted = float(row["predicted_min"])
    ax.axvline(HORIZON_MIN, color=DECISION, ls=":", lw=1.45, zorder=2)
    ax.axvline(actual, color=ACTUAL, lw=3.1, zorder=4)
    ax.axvline(predicted, color=PREDICTED, ls="--", lw=2.15, zorder=5)
    ax.scatter([actual], [np.interp(actual, time, blue)], color=ACTUAL,
               marker="s", s=34 if detailed else 23, edgecolors=BG, zorder=6)

    error_sec = float(row["absolute_error_min"]) * 60
    ax.set_title(f"{row['name'].upper()}  |  real {actual:g} min  |  previsto {predicted:g} min"
                 f"  |  erro {error_sec:g} s", color=TEXT, fontsize=12 if detailed else 10,
                 fontweight="bold", pad=10)
    ax.set_xlim(0, max(28, float(time[-1]) + 0.7))
    ax.set_xlabel("Tempo desde o início (min)", color=TEXT, fontsize=9)
    ax.set_ylabel("Canal azul (unid.)", color=TEXT, fontsize=9)
    style_axis(ax)


def legend_handles() -> tuple[list[Line2D], list[str]]:
    return (
        [Line2D([0], [0], color=CYAN, lw=2),
         Line2D([0], [0], color=FUTURE, lw=1.5),
         Line2D([0], [0], color=DECISION, ls=":", lw=1.5),
         Line2D([0], [0], color=ACTUAL, lw=3),
         Line2D([0], [0], color=PREDICTED, ls="--", lw=2.2)],
        ["Blue até 12 min (entrada)", "Blue após 12 min (contexto)",
         "Previsão feita: 12 min", "Corte anotado", "Corte previsto"],
    )


def render(output: Path = OUTPUT_DIR) -> tuple[Path, Path, Path]:
    trials = load_trials()
    mae, evaluated = evaluate(trials)
    traces = full_traces()
    rows = sorted(evaluated, key=lambda row: int(row["name"][3:]))
    if set(traces) != {row["name"] for row in rows}:
        raise ValueError("Os logs completos diferem dos ensaios avaliados")

    output.mkdir(parents=True, exist_ok=True)
    individual = output / "oct30_previsoes_individuais"
    individual.mkdir(parents=True, exist_ok=True)
    handles, labels = legend_handles()

    overview, axes = plt.subplots(4, 2, figsize=(19, 16), facecolor=BG)
    for ax, row in zip(axes.flat, rows):
        draw(ax, traces[row["name"]], row, detailed=False)
        fig, single_ax = plt.subplots(figsize=(12, 5.8), facecolor=BG)
        draw(single_ax, traces[row["name"]], row, detailed=True)
        fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9,
                   labelcolor=TEXT, frameon=False, bbox_to_anchor=(0.5, 0.01))
        fig.subplots_adjust(left=0.09, right=0.98, top=0.88, bottom=0.25)
        fig.savefig(individual / f"{row['name']}_corte_real_previsto.png", dpi=170,
                    facecolor=BG, bbox_inches="tight")
        plt.close(fig)

    overview.suptitle("30 de outubro | corte anotado × previsto aos 12 min",
                      color=TEXT, fontsize=18, fontweight="bold", y=0.99)
    overview.text(0.5, 0.958, f"Validação ensaio-fora · 8 coletas · MAE {mae * 60:.1f} s",
                  color=DECISION, fontsize=11, ha="center")
    overview.legend(handles, labels, loc="lower center", ncol=5, fontsize=10,
                    labelcolor=TEXT, frameon=False, bbox_to_anchor=(0.5, 0.008))
    overview.subplots_adjust(left=0.065, right=0.985, top=0.93, bottom=0.075,
                             hspace=0.46, wspace=0.18)
    panel = output / "oct30_todas_previsoes_corte.png"
    overview.savefig(panel, dpi=170, facecolor=BG, bbox_inches="tight")
    plt.close(overview)

    table = pd.DataFrame(rows)
    table["absolute_error_sec"] = table["absolute_error_min"] * 60
    csv = output / "oct30_todas_previsoes_corte.csv"
    table.to_csv(csv, index=False)
    return panel, individual, csv


def main() -> None:
    panel, individual, csv = render()
    print(f"Painel: {panel}")
    print(f"Gráficos individuais: {individual}")
    print(f"Tabela: {csv}")


if __name__ == "__main__":
    main()
