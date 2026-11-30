"""Visualization module for milk coagulation LB profiles.
Creates plots for t_max, t_cut, derivatives, and kinetic comparisons.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from typing import List, Optional
import matplotlib

matplotlib.use('Agg')

from coalhada.analysis.cutting_point import CuttingPointResult
from coalhada.data.synthetic import CoagulationScenario


def plot_lb_profile_with_cutting_point(
    time: np.ndarray,
    lb_ratio: np.ndarray,
    result: CuttingPointResult,
    scenario: CoagulationScenario,
    lb_base: Optional[np.ndarray] = None,
    ax=None
):
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(time, lb_ratio, 'b-', linewidth=1.5, label='LB Ratio (com ruído)')

    if lb_base is not None:
        ax.plot(time, lb_base, 'g--', linewidth=1, alpha=0.7, label='LB Ratio (base)')

    ax.axvline(result.t_max, color='orange', linestyle='--', linewidth=2, label=f't_max = {result.t_max:.1f} min')
    ax.axvline(result.t_cut, color='red', linestyle='-', linewidth=2, label=f't_cut = {result.t_cut:.1f} min')

    if result.t_2min2 is not None:
        ax.axvline(result.t_2min2, color='purple', linestyle=':', linewidth=2, label=f't_2min² = {result.t_2min2:.1f} min')

    ax.axvspan(result.cutting_window[0], result.cutting_window[1], alpha=0.2, color='red', label='Janela de corte')

    ax.set_xlabel('Tempo (min)', fontsize=12)
    ax.set_ylabel('LB Ratio', fontsize=12)
    ax.set_title(f'Perfil LB - {scenario.name}\nβ={result.beta}, Proteína={scenario.protein_pct}%', fontsize=14)
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, time.max()])

    return ax


def plot_derivatives(
    time: np.ndarray,
    lb_ratio: np.ndarray,
    result: CuttingPointResult,
    smoothing: float = 0.5,
    ax=None
):
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))

    from coalhada.models.derivatives import compute_derivatives_numerical
    d1, d2 = compute_derivatives_numerical(time, lb_ratio, smoothing)

    ax.plot(time, d1, 'b-', linewidth=1.5, label='1ª Derivada')
    ax_twin = ax.twinx()
    ax_twin.plot(time, d2, 'r-', linewidth=1.5, label='2ª Derivada')

    ax.axvline(result.t_max, color='orange', linestyle='--', label=f't_max')
    if result.t_2min2 is not None:
        ax.axvline(result.t_2min2, color='purple', linestyle=':', label=f't_2min²')

    ax.set_xlabel('Tempo (min)', fontsize=12)
    ax.set_ylabel('1ª Derivada (min⁻¹)', color='blue', fontsize=12)
    ax_twin.set_ylabel('2ª Derivada (min⁻²)', color='red', fontsize=12)
    ax.set_title('Derivadas do Perfil LB', fontsize=14)
    ax.grid(True, alpha=0.3)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax_twin.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=9)

    return ax


def plot_kinetic_comparison(
    time: np.ndarray,
    lb_ratio: np.ndarray,
    lb_kinetic: np.ndarray,
    result: CuttingPointResult,
    ax=None
):
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))

    time_kin = np.linspace(time.min(), time.max(), len(lb_kinetic))

    ax.plot(time, lb_ratio, 'b-', linewidth=1.5, label='LB Ratio (Sigmóide)')
    ax.plot(time_kin, lb_kinetic, 'r--', linewidth=1.5, label='LB Ratio (Cinético)')

    ax.axvline(result.t_max, color='orange', linestyle='--', label=f't_max = {result.t_max:.1f} min')

    ax.set_xlabel('Tempo (min)', fontsize=12)
    ax.set_ylabel('LB Ratio', fontsize=12)
    ax.set_title('Comparação: Modelo Sigmóide vs Cinético', fontsize=14)
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3)

    return ax


def plot_temperature_comparison(results: List[tuple], ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))

    for time, lb_ratio, scenario, result in results:
        ax.plot(time, lb_ratio, linewidth=1.5, label=f"{scenario.temperature}°C - {scenario.name}")

    ax.set_xlabel('Tempo (min)', fontsize=12)
    ax.set_ylabel('LB Ratio', fontsize=12)
    ax.set_title('Efeito da Temperatura no Perfil LB', fontsize=14)
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(True, alpha=0.3)

    return ax


def plot_protein_comparison(results: List[tuple], ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))

    for time, lb_ratio, scenario, result in results:
        ax.plot(time, lb_ratio, linewidth=1.5, label=f"{scenario.protein_pct}% proteína")

    ax.set_xlabel('Tempo (min)', fontsize=12)
    ax.set_ylabel('LB Ratio', fontsize=12)
    ax.set_title('Efeito da Proteína no Perfil LB', fontsize=14)
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(True, alpha=0.3)

    return ax


def plot_k1_k2_correlation(
    results: List[CuttingPointResult],
    kinetic_models: list,
    ax=None,
    scenario_names: Optional[List[str]] = None
):
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))

    k1_values = [m.k1 for m in kinetic_models]
    k2_values = [m.k2 for m in kinetic_models]

    ax.scatter(k1_values, k2_values, s=100, c='blue', alpha=0.7)

    for i, m in enumerate(kinetic_models):
        name = scenario_names[i] if scenario_names is not None else f'Cenário {i + 1}'
        ax.annotate(f'{name[:15]}...', (m.k1, m.k2), fontsize=8, alpha=0.7)

    ax.set_xlabel('k₁ (Constante de Firmificação) (s⁻¹)', fontsize=12)
    ax.set_ylabel('k₂ (Constante de Agregação) (s⁻¹)', fontsize=12)
    ax.set_title('Correlação k₁ vs k₂', fontsize=14)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)

    return ax


def create_comprehensive_figure(
    time: np.ndarray,
    lb_ratio: np.ndarray,
    result: CuttingPointResult,
    scenario: CoagulationScenario,
    lb_base: Optional[np.ndarray] = None,
    lb_kinetic: Optional[np.ndarray] = None,
    kinetic_model=None
) -> plt.Figure:
    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(3, 2, figure=fig)

    ax1 = fig.add_subplot(gs[0, 0])
    plot_lb_profile_with_cutting_point(time, lb_ratio, result, scenario, lb_base, ax1)

    ax2 = fig.add_subplot(gs[0, 1])
    plot_derivatives(time, lb_ratio, result, ax=ax2)

    ax3 = fig.add_subplot(gs[1, 0])
    if lb_kinetic is not None:
        plot_kinetic_comparison(time, lb_ratio, lb_kinetic, result, ax3)

    ax4 = fig.add_subplot(gs[1, 1])
    d1, d2 = compute_derivatives_numerical(time, lb_ratio)
    ax4.plot(time, d1, 'b-', label='1ª Derivada')
    ax4_twin = ax4.twinx()
    ax4_twin.plot(time, d2, 'r-', label='2ª Derivada')
    ax4.set_title('Derivadas Detalhadas')
    ax4.set_xlabel('Tempo (min)')

    ax5 = fig.add_subplot(gs[2, :])
    ax5.axis('off')
    summary_text = (
        f"=== RESUMO DA ANÁLISE ===\n\n"
        f"Cenário: {scenario.name}\n"
        f"Temperatura: {scenario.temperature}°C\n"
        f"Proteína: {scenario.protein_pct}%\n"
        f"Enzima: {scenario.enzyme_concentration}x\n\n"
        f"Parâmetros Estimados:\n"
        f"  t_max = {result.t_max:.2f} min (ponto de inflexão)\n"
        f"  t_cut = {result.t_cut:.2f} min (tempo de corte, β={result.beta})\n"
        f"  t_2min² = {result.t_2min2:.2f} min (início gelificação)\n"
        f"  Gelação onset = {result.gelation_onset:.2f} min\n\n"
        f"Modelo Cinético:\n"
        f"  k₁ = {kinetic_model.k1:.6f} s⁻¹\n"
        f"  k₂ = {kinetic_model.k2:.4f} s⁻¹\n"
        f"  t₁ = {kinetic_model.t1:.1f} s\n"
        f"  t₂ = {kinetic_model.t2:.1f} s\n"
    )
    ax5.text(0.1, 0.5, summary_text, fontsize=12, family='monospace',
             verticalalignment='center', transform=ax5.transAxes)
    ax5.set_title('Resumo dos Resultados', fontsize=14)

    plt.tight_layout()
    return fig


def compute_derivatives_numerical(time, lb_ratio, smoothing=0.5):
    from scipy.interpolate import UnivariateSpline
    spline = UnivariateSpline(time, lb_ratio, s=smoothing)
    d1 = spline.derivative(1)(time)
    d2 = spline.derivative(2)(time)
    return d1, d2
