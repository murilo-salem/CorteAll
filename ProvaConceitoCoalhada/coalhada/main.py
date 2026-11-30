"""Main orchestration script for milk coagulation proof of concept.
Generates synthetic data, analyzes cutting points, and creates visualizations.
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path

from coalhada.config import parameters
from coalhada.data.synthetic import SyntheticDataGenerator, create_default_scenarios
from coalhada.analysis.cutting_point import CuttingPointAnalyzer, compare_with_kinetic
from coalhada.visualization.plots import (
    plot_lb_profile_with_cutting_point,
    plot_derivatives,
    plot_kinetic_comparison,
    plot_temperature_comparison,
    plot_protein_comparison,
    plot_k1_k2_correlation,
    create_comprehensive_figure,
    compute_derivatives_numerical
)

OUTPUT_DIR = Path("coalhada/output")
OUTPUT_DIR.mkdir(exist_ok=True)


def run_single_scenario_analysis(scenario_data, scenario, output_path=None):
    print(f"\n{'='*60}")
    print(f"Analisando: {scenario.name}")
    print(f"{'='*60}")

    time = scenario_data['time']
    lb_ratio = scenario_data['lb_ratio']
    lb_base = scenario_data['lb_base']
    lb_kinetic = scenario_data.get('lb_kinetic')
    kinetic_model = scenario_data.get('kinetic_model')

    analyzer = CuttingPointAnalyzer(smoothing=0.3)
    result = analyzer.analyze(
        time,
        lb_ratio,
        beta=scenario.beta,
        protein_correction=scenario.protein_pct if scenario.protein_pct > 4 else None,
        gamma=scenario.gamma
    )

    print(f"  t_max (inflexão):     {result.t_max:.2f} min")
    print(f"  t_cut (β={result.beta}):        {result.t_cut:.2f} min")
    print(f"  t_2min² (gelação):    {result.t_2min2:.2f} min" if result.t_2min2 else "  t_2min²: não detectado")
    print(f"  Gelação onset:        {result.gelation_onset:.2f} min" if result.gelation_onset else "  Gelação onset: não detectado")

    if kinetic_model:
        print(f"\n  Modelo Cinético:")
        print(f"    k₁ = {kinetic_model.k1:.6f} s⁻¹")
        print(f"    k₂ = {kinetic_model.k2:.4f} s⁻¹")
        print(f"    t₁ = {kinetic_model.t1:.1f} s")
        print(f"    t₂ = {kinetic_model.t2:.1f} s")

    fig = create_comprehensive_figure(
        time, lb_ratio, result, scenario,
        lb_base=lb_base,
        lb_kinetic=lb_kinetic,
        kinetic_model=kinetic_model
    )

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"\n  Gráfico salvo: {output_path}")

    plt.close(fig)
    return result, kinetic_model


def run_comparison_analysis(all_data, all_scenarios, all_results, all_kinetic_models):
    print("\n" + "="*60)
    print("ANÁLISE COMPARATIVA")
    print("="*60)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    temp_scenarios = [(d['time'], d['lb_ratio'], s, r)
                       for d, s, r in zip(all_data, all_scenarios, all_results)
                       if s.temperature in [25, 30, 35]]
    if len(temp_scenarios) >= 2:
        plot_temperature_comparison(temp_scenarios, axes[0, 0])

    protein_scenarios = [(d['time'], d['lb_ratio'], s, r)
                          for d, s, r in zip(all_data, all_scenarios, all_results)
                          if s.protein_pct in [3.5, 5.0, 6.0]]
    if len(protein_scenarios) >= 2:
        plot_protein_comparison(protein_scenarios, axes[0, 1])

    if len(all_kinetic_models) >= 2:
        plot_k1_k2_correlation(
            all_results,
            all_kinetic_models,
            axes[1, 0],
            scenario_names=[scenario.name for scenario in all_scenarios]
        )

    times = [d['time'] for d in all_data[:3]]
    lb_ratios = [d['lb_ratio'] for d in all_data[:3]]
    for t, lb, s in zip(times, lb_ratios, all_scenarios[:3]):
        axes[1, 1].plot(t, lb, linewidth=1.5, label=s.name)
    axes[1, 1].set_xlabel('Tempo (min)')
    axes[1, 1].set_ylabel('LB Ratio')
    axes[1, 1].set_title('Comparação de Cenários')
    axes[1, 1].legend(loc='upper left', fontsize=8)
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    comparison_path = OUTPUT_DIR / "comparison_analysis.png"
    fig.savefig(comparison_path, dpi=150, bbox_inches='tight')
    print(f"\nGráfico comparativo salvo: {comparison_path}")
    plt.close(fig)


def main():
    np.random.seed(42)

    print("="*60)
    print("PROVA DE CONCEITO: MONITORAMENTO DE COAGULAÇÃO DO LEITE")
    print("Baseado em Payne & Castillo (2007)")
    print("="*60)

    scenarios = create_default_scenarios()
    generator = SyntheticDataGenerator(time_range=(0, 90), num_points=900)

    print(f"\nGerando {len(scenarios)} cenários sintéticos...")
    all_data = generator.generate_dataset(scenarios)

    all_results = []
    all_kinetic_models = []

    print("\n" + "="*60)
    print("ANÁLISE INDIVIDUAL DE CADA CENÁRIO")
    print("="*60)

    for i, (scenario_data, scenario) in enumerate(zip(all_data, scenarios)):
        safe_name = scenario.name.replace(' ', '_').replace('°', 'deg').replace('%', 'pct')
        output_path = OUTPUT_DIR / f"scenario_{i+1}_{safe_name}.png"
        result, kinetic_model = run_single_scenario_analysis(
            scenario_data, scenario, output_path
        )
        all_results.append(result)
        if kinetic_model:
            all_kinetic_models.append(kinetic_model)

    run_comparison_analysis(all_data, scenarios, all_results, all_kinetic_models)

    print("\n" + "="*60)
    print("RESUMO DOS RESULTADOS")
    print("="*60)
    print(f"\n{'Cenário':<40} {'t_max':>10} {'t_cut':>10} {'β':>6}")
    print("-" * 70)
    for s, r in zip(scenarios, all_results):
        print(f"{s.name:<40} {r.t_max:>10.2f} {r.t_cut:>10.2f} {r.beta:>6.2f}")

    print("\n" + "="*60)
    print(f"RESULTADOS SALVOS EM: {OUTPUT_DIR}")
    print("="*60)


if __name__ == "__main__":
    main()
