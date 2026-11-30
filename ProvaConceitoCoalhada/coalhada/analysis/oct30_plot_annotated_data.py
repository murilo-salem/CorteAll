"""Desenha as séries RGB completas de 30OutDados e os cortes anotados.

Uso: ``python -m coalhada.analysis.oct30_plot_annotated_data``.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from coalhada.analysis.oct30_evaluation import DATA_DIR, load_trials
from coalhada.analysis.real_cut_benchmark import ROOT


OUTPUT_DIR = ROOT / "coalhada" / "output"
BACKGROUND = "#ffffff"
PANEL = "#ffffff"
GRID = "#d9e0e7"
TEXT = "#1f2937"
CUT = "#b45309"
CHANNELS = (("red", "Red", "#d62828"),
            ("green", "Green", "#138a46"),
            ("blue", "Blue", "#1764b3"))


def read_full_logs(directory: Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    logs: dict[str, pd.DataFrame] = {}
    for path in directory.glob("Log*.txt"):
        match = re.match(r"Log(\d+)", path.name, re.IGNORECASE)
        if match is None:
            continue
        name = f"log{match.group(1)}"
        if name in logs:
            raise ValueError(f"Dois arquivos correspondem a {name}")
        frame = pd.read_csv(path, sep=";", skiprows=6).rename(columns={
            "t(min)": "time_min", "Red": "red", "Green": "green", "Blue": "blue"})
        frame = frame[["time_min", "red", "green", "blue"]].apply(
            pd.to_numeric, errors="raise")
        if frame.isna().any().any() or not frame.time_min.is_monotonic_increasing:
            raise ValueError(f"Leituras inválidas em {path.name}")
        logs[name] = frame
    return logs


def style(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=TEXT, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.grid(color=GRID, alpha=0.7, linewidth=0.65)
    ax.set_axisbelow(True)


def draw_overview(ax: plt.Axes, trace: pd.DataFrame, name: str,
                  cut_min: float, channel: tuple[str, str, str]) -> None:
    column, label, color = channel
    ax.plot(trace.time_min, trace[column], color=color, lw=1.25,
            marker=".", markersize=1.8)
    ax.axvspan(cut_min, float(trace.time_min.iloc[-1]), color=CUT, alpha=0.07)
    ax.axvline(cut_min, color=CUT, ls="--", lw=2)
    ax.set_title(f"{name.upper()} · {label} · {len(trace)} leituras · corte {cut_min:g} min",
                 color=TEXT, fontsize=10, fontweight="bold", pad=7)
    ax.set_xlim(0, float(trace.time_min.iloc[-1]) + 0.3)
    ax.set_xlabel("Tempo (min)", color=TEXT)
    ax.set_ylabel(f"{label} (bruto)", color=TEXT)
    style(ax)


def draw_detail(trace: pd.DataFrame, name: str, cut_min: float) -> plt.Figure:
    figure, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True, facecolor=BACKGROUND)
    time = trace.time_min.to_numpy(dtype=float)
    for ax, (column, label, color) in zip(axes, CHANNELS):
        signal = trace[column].to_numpy(dtype=float)
        ax.plot(time, signal, color=color, lw=1.25,
                marker=".", markersize=2)
        ax.scatter([cut_min], [np.interp(cut_min, time, signal)], color=CUT,
                   s=46, edgecolors=BACKGROUND, zorder=5)
        ax.axvspan(cut_min, float(time[-1]), color=CUT, alpha=0.06)
        ax.axvline(cut_min, color=CUT, ls="--", lw=2)
        ax.set_ylabel(f"{label} (bruto)", color=TEXT)
        style(ax)
    axes[-1].set_xlabel("Tempo desde o início (min)", color=TEXT)
    axes[-1].set_xlim(0, float(time[-1]) + 0.3)
    figure.suptitle(f"{name.upper()} | séries RGB medidas | corte anotado {cut_min:g} min",
                    color=TEXT, fontsize=16, fontweight="bold", y=0.985)
    figure.subplots_adjust(left=0.09, right=0.985, top=0.93, bottom=0.08, hspace=0.22)
    return figure


def render(output: Path = OUTPUT_DIR) -> tuple[Path, Path]:
    trials = sorted(load_trials(), key=lambda row: int(row["name"][3:]))
    logs = read_full_logs()
    if set(logs) != {row["name"] for row in trials}:
        raise ValueError("Os logs não correspondem aos cortes anotados na planilha")
    output.mkdir(parents=True, exist_ok=True)
    individual = output / "oct30_series_rgb_cortes_individuais"
    individual.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(8, 3, figsize=(22, 27), facecolor=BACKGROUND)
    for row_index, trial in enumerate(trials):
        name = trial["name"]
        cut = float(trial["cut_min"])
        trace = logs[name]
        if not float(trace.time_min.iloc[0]) <= cut <= float(trace.time_min.iloc[-1]):
            raise ValueError(f"Corte de {name} fora do intervalo do log")
        for ax, channel in zip(axes[row_index], CHANNELS):
            draw_overview(ax, trace, name, cut, channel)
        detail = draw_detail(trace, name, cut)
        detail.savefig(individual / f"{name}_rgb_corte_anotado.png", dpi=180,
                       facecolor=BACKGROUND, bbox_inches="tight")
        plt.close(detail)

    total_readings = sum(len(trace) for trace in logs.values())
    figure.suptitle("30 de outubro | todas as leituras RGB brutas",
                    color=TEXT, fontsize=18, fontweight="bold", y=0.997)
    figure.text(0.5, 0.96,
                f"{total_readings} leituras em 8 logs · linha tracejada: corte anotado",
                color=TEXT, alpha=0.7, ha="center", fontsize=10)
    figure.subplots_adjust(left=0.055, right=0.985, top=0.945, bottom=0.035,
                           hspace=0.65, wspace=0.27)
    overview = output / "oct30_series_rgb_cortes_anotados.png"
    figure.savefig(overview, dpi=180, facecolor=BACKGROUND, bbox_inches="tight")
    plt.close(figure)
    return overview, individual


def main() -> None:
    overview, individual = render()
    print(f"Painel: {overview}")
    print(f"Gráficos individuais: {individual}")


if __name__ == "__main__":
    main()
