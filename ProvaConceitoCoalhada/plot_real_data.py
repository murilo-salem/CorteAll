"""Plot the measured blue-channel traces in TestesReais09Setembro.xlsx.

Usage: python plot_real_data.py [workbook.xlsx] [output_directory]
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from coalhada.data.real_blue import load_traces


ROOT = Path(__file__).resolve().parent
DEFAULT_WORKBOOK = ROOT / "TestesReais09Setembro.xlsx"
DEFAULT_OUTPUT = ROOT / "coalhada" / "output"
def plot_individual(traces: dict[int, pd.DataFrame], inferred_points: int, output: Path) -> None:
    fig, axes = plt.subplots(5, 3, figsize=(15, 17), sharex=True, constrained_layout=True)
    colors = plt.get_cmap("tab20")(np.linspace(0, 1, len(traces)))
    for ax, ((scenario, trace), color) in zip(axes.flat, zip(traces.items(), colors)):
        smoothed = trace["blue"].rolling(3, center=True, min_periods=1).mean()
        ax.plot(trace["time_min"], trace["blue"], "o", ms=2.8, alpha=0.5, color=color, label="Medido")
        ax.plot(trace["time_min"], smoothed, lw=2, color=color, label="Média móvel (3 pontos)")
        ax.set_title(f"Cenário {scenario} · {len(trace)} pontos")
        ax.set_ylabel("Blue (unidade da planilha)")
        ax.grid(alpha=0.25)
        ax.margins(x=0.03, y=0.12)
    for ax in axes[-1]:
        ax.set_xlabel("Tempo desde o início (min)")
    axes.flat[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Ensaios reais — canal azul por cenário", fontsize=17)
    if inferred_points:
        fig.supxlabel(
            f"Nota: {inferred_points} tempos finais estimados pela cadência mediana da planilha.",
            fontsize=9,
        )
    fig.savefig(output / "real_blue_por_cenario.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_comparison(traces: dict[int, pd.DataFrame], inferred_points: int, output: Path) -> None:
    fig, (raw_ax, relative_ax) = plt.subplots(2, 1, figsize=(13, 11), sharex=True, constrained_layout=True)
    colors = plt.get_cmap("tab20")(np.linspace(0, 1, len(traces)))
    for (scenario, trace), color in zip(traces.items(), colors):
        time = trace["time_min"]
        blue = trace["blue"].rolling(3, center=True, min_periods=1).mean()
        raw_ax.plot(time, blue, lw=1.7, color=color, label=str(scenario))
        relative_ax.plot(time, 100 * (blue / trace["blue"].iloc[0] - 1), lw=1.7, color=color)
    raw_ax.set(title="Sinal medido (média móvel de 3 pontos)", ylabel="Blue (unidade da planilha)")
    relative_ax.set(title="Variação em relação ao primeiro ponto", xlabel="Tempo desde o início (min)", ylabel="Variação de Blue (%)")
    for ax in (raw_ax, relative_ax):
        ax.grid(alpha=0.25)
        ax.margins(x=0.01)
    raw_ax.legend(title="Cenário", ncol=3, loc="upper left", fontsize=9)
    fig.suptitle("Comparação dos 15 ensaios reais", fontsize=17)
    if inferred_points:
        fig.supxlabel(
            f"{inferred_points} tempos finais estimados pela cadência mediana da planilha.",
            fontsize=9,
        )
    fig.savefig(output / "real_blue_comparacao.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_normalized_overlay(traces: dict[int, pd.DataFrame], output: Path) -> None:
    """Overlay all trials with per-trial min-max normalization on both axes."""
    fig, ax = plt.subplots(figsize=(12, 8), constrained_layout=True)
    colors = plt.get_cmap("tab20")(np.linspace(0, 1, len(traces)))
    for (scenario, trace), color in zip(traces.items(), colors):
        time = trace["time_min"].to_numpy(dtype=float)
        blue = trace["blue"].to_numpy(dtype=float)
        time_span = time[-1] - time[0]
        blue_span = blue.max() - blue.min()
        if time_span <= 0 or blue_span <= 0:
            raise ValueError(f"Cenário {scenario} não pode ser normalizado nos dois eixos.")
        time_normalized = (time - time[0]) / time_span
        blue_normalized = (blue - blue.min()) / blue_span
        ax.plot(time_normalized, blue_normalized, linewidth=1.8, alpha=0.85, color=color, label=f"{scenario}")

    ax.set(
        title="Ensaios reais — curvas normalizadas",
        xlabel="Tempo normalizado: (t − t inicial) / (t final − t inicial)",
        ylabel="Blue normalizado: (B − B mínimo) / (B máximo − B mínimo)",
        xlim=(0, 1),
        ylim=(-0.03, 1.03),
    )
    ax.grid(alpha=0.25)
    ax.legend(title="Cenário", ncol=2, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.savefig(output / "real_blue_curvas_normalizadas.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def aligned_trace(trace: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Align to sustained 10% rise; scale Blue by robust start/end levels."""
    time = trace["time_min"].to_numpy(dtype=float)
    blue = trace["blue"].to_numpy(dtype=float)
    smooth = savgol_filter(blue, window_length=5, polyorder=2, mode="interp")
    baseline = float(np.median(smooth[:5]))
    final_level = float(np.median(smooth[-5:]))
    amplitude = final_level - baseline
    if amplitude <= 0:
        raise ValueError("O sinal final precisa superar o basal para alinhamento.")
    normalized = (smooth - baseline) / amplitude
    sustained_rise = np.flatnonzero(
        np.convolve((normalized >= 0.1).astype(int), np.ones(3, dtype=int), mode="valid") == 3
    )
    if not len(sustained_rise):
        raise ValueError("Não foi detectada subida sustentada de 10%.")
    onset = time[sustained_rise[0]]
    return time - onset, normalized


def plot_aligned_overlay(traces: dict[int, pd.DataFrame], output: Path) -> None:
    """Compare kinetics in actual minutes relative to the first sustained rise."""
    fig, ax = plt.subplots(figsize=(13, 8), constrained_layout=True)
    colors = plt.get_cmap("tab20")(np.linspace(0, 1, len(traces)))
    aligned: list[tuple[np.ndarray, np.ndarray]] = []
    for (scenario, trace), color in zip(traces.items(), colors):
        relative_time, normalized = aligned_trace(trace)
        aligned.append((relative_time, normalized))
        ax.plot(relative_time, normalized, color=color, linewidth=1.6, alpha=0.8, label=str(scenario))
        ax.plot(relative_time[-1], normalized[-1], "o", color=color, markersize=4)

    # Interpolate only inside the measured span of each run; the aggregate is
    # shown where at least half the trials contribute.
    grid = np.arange(-15.0, 25.51, 0.5)
    matrix = np.full((len(aligned), len(grid)), np.nan)
    for row, (time, signal) in enumerate(aligned):
        inside = (grid >= time[0]) & (grid <= time[-1])
        matrix[row, inside] = np.interp(grid[inside], time, signal)
    enough = np.sum(np.isfinite(matrix), axis=0) >= (len(aligned) + 1) // 2
    common_grid = grid[enough]
    common = matrix[:, enough]
    median = np.nanmedian(common, axis=0)
    lower = np.nanpercentile(common, 25, axis=0)
    upper = np.nanpercentile(common, 75, axis=0)
    ax.fill_between(common_grid, lower, upper, color="black", alpha=0.12, label="Faixa central (25–75%)")
    ax.plot(common_grid, median, color="black", linewidth=2.7, label="Mediana")

    ax.axvline(0, color="black", linestyle="--", linewidth=1, alpha=0.6)
    ax.set(
        title="Curvas alinhadas ao início da subida do sinal",
        xlabel="Minutos desde a subida sustentada de 10%",
        ylabel="Blue normalizado pelo nível inicial e final",
        xlim=(-15, 26),
        ylim=(-0.17, 1.17),
    )
    ax.grid(alpha=0.25)
    ax.legend(title="Cenário", ncol=2, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9)
    fig.savefig(output / "real_blue_curvas_alinhadas.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    workbook = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_WORKBOOK
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    traces, inferred_points = load_traces(workbook)
    plot_individual(traces, inferred_points, output)
    plot_comparison(traces, inferred_points, output)
    plot_normalized_overlay(traces, output)
    plot_aligned_overlay(traces, output)
    print(f"{len(traces)} cenários; {sum(map(len, traces.values()))} pontos; {inferred_points} tempos estimados.")
    print(output / "real_blue_por_cenario.png")
    print(output / "real_blue_comparacao.png")
    print(output / "real_blue_curvas_normalizadas.png")
    print(output / "real_blue_curvas_alinhadas.png")


if __name__ == "__main__":
    main()
