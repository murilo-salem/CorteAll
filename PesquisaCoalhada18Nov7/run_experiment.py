import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline
from scipy.optimize import curve_fit
from dataclasses import dataclass
import os

OUTPUT_DIR = "coalhada/output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

LB_INCREASE = {"goat": 0.20, "cow_skim": 0.50, "cottage_cheese": 2.60}

TEMPERATURE_KINETICS = {
    20: (0.00237, 0.000263, 1905, 2942, 1.67, 58.6),
    25: (0.00810, 0.000324, 885, 2306, 1.87, 27.6),
    30: (0.0310, 0.000469, 379, 1531, 2.08, 14.4),
    35: (0.100, 0.000888, 166, 857, 2.14, 9.93),
    40: (0.365, 0.00172, 77, 492, 2.13, 6.82),
}

@dataclass
class Scenario:
    name: str
    milk_type: str
    temperature: float
    protein_pct: float
    enzyme_concentration: float
    beta: float

def sigmoid_model(t, L, k, t0, b):
    return L / (1 + np.exp(-k * (t - t0))) + b

def generate_realistic_data(scenario, time_range=(0, 90), num_points=900):
    time = np.linspace(time_range[0], time_range[1], num_points)
    lb_increase = LB_INCREASE.get(scenario.milk_type, 0.5)

    base_tmax = 30.0 * np.exp(-0.07 * (scenario.temperature - 30)) / scenario.enzyme_concentration
    base_tmax = np.clip(base_tmax, 15, 60)

    latent = np.random.uniform(8, 15)
    b0 = 1.0
    L = lb_increase
    k = 0.15 + 0.01 * (40 - scenario.temperature)
    t0 = latent + base_tmax * 0.8

    lb_base = b0 + L / (1 + np.exp(-k * (time - t0)))

    noise = np.random.normal(0, 0.015, len(time))
    lb_ratio = np.clip(lb_base + noise, 0.8, 1.0 + lb_increase * 1.2)

    return time, lb_ratio, lb_base, base_tmax, t0

def find_tmax_gradient(time, lb_ratio):
    d1 = np.gradient(lb_ratio, time)
    idx = np.argmax(d1)
    return time[idx]

def find_tmax_spline(time, lb_ratio, smoothing=None):
    if smoothing is None:
        smoothing = len(time) * 0.1
    spline = UnivariateSpline(time, lb_ratio, s=smoothing)
    d1 = spline.derivative(1)
    d1_vals = d1(time)
    idx = np.argmax(d1_vals)
    return time[idx]

def find_tmax_fit(time, lb_ratio):
    try:
        popt, _ = curve_fit(
            sigmoid_model, time, lb_ratio,
            p0=[lb_ratio.max() - lb_ratio.min(), 0.15, time.mean(), lb_ratio.min()],
            maxfev=5000
        )
        return popt[2]
    except:
        return find_tmax_spline(time, lb_ratio)

def compute_derivatives_gradient(time, lb_ratio):
    d1 = np.gradient(lb_ratio, time)
    d2 = np.gradient(d1, time)
    return d1, d2

def compute_derivatives_spline(time, lb_ratio, smoothing=None):
    if smoothing is None:
        smoothing = len(time) * 0.1
    spline = UnivariateSpline(time, lb_ratio, s=smoothing)
    d1 = spline.derivative(1)(time)
    d2 = spline.derivative(2)(time)
    return d1, d2

def find_t2min2(time, d2):
    sign_changes = np.diff(np.sign(d2))
    crossings = np.where(sign_changes != 0)[0]
    if len(crossings) >= 2:
        return time[crossings[1] + 1]
    return None

def plot_comparison_results(time, lb_ratio, lb_base, t_max_grad, t_max_spline, t_max_fit,
                            t_cut_grad, t_cut_spline, t_cut_fit,
                            t_2min2_grad, t_2min2_spline, t_2min2_fit,
                            d1_grad, d2_grad, d1_spline, d2_spline,
                            scenario, output_path):
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    ax1 = axes[0, 0]
    ax1.plot(time, lb_ratio, 'b-', linewidth=1.5, label='LB Ratio (dados)', alpha=0.7)
    ax1.plot(time, lb_base, 'g--', linewidth=1.5, label='LB base (teorico)')
    ax1.axvline(t_max_grad, color='orange', linestyle='--', linewidth=2, label=f'Grad: {t_max_grad:.1f} min')
    ax1.axvline(t_max_spline, color='red', linestyle='-', linewidth=2, label=f'Spline: {t_max_spline:.1f} min')
    ax1.axvline(t_max_fit, color='green', linestyle=':', linewidth=2, label=f'Fit: {t_max_fit:.1f} min')
    ax1.axvspan(t_cut_spline * 0.92, t_cut_spline * 1.08, alpha=0.15, color='red')
    ax1.set_xlabel('Tempo (min)')
    ax1.set_ylabel('LB Ratio')
    ax1.set_title(f'Perfil LB - {scenario.name}')
    ax1.legend(loc='upper left', fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([0, time.max()])

    ax2 = axes[0, 1]
    ax2.plot(time, d1_grad, 'orange', linewidth=1.5, label='d1 Grad', alpha=0.6)
    ax2.plot(time, d1_spline, 'b-', linewidth=1.5, label='d1 Spline')
    ax2.axvline(t_max_grad, color='orange', linestyle='--', alpha=0.5)
    ax2.axvline(t_max_spline, color='red', linestyle='-', alpha=0.5)
    ax2.set_xlabel('Tempo (min)')
    ax2.set_ylabel('1a Derivada')
    ax2.set_title('1a Derivada: Gradient vs Spline')
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, alpha=0.3)

    ax3 = axes[0, 2]
    ax3.plot(time, d2_grad, 'orange', linewidth=1.5, label='d2 Grad', alpha=0.6)
    ax3.plot(time, d2_spline, 'b-', linewidth=1.5, label='d2 Spline')
    if t_2min2_grad:
        ax3.axvline(t_2min2_grad, color='orange', linestyle='--', label=f'Grad: {t_2min2_grad:.1f}')
    if t_2min2_spline:
        ax3.axvline(t_2min2_spline, color='purple', linestyle=':', label=f'Spline: {t_2min2_spline:.1f}')
    ax3.set_xlabel('Tempo (min)')
    ax3.set_ylabel('2a Derivada')
    ax3.set_title('2a Derivada: Gradient vs Spline')
    ax3.legend(loc='upper right', fontsize=9)
    ax3.grid(True, alpha=0.3)

    ax4 = axes[1, 0]
    k2, k1, t2, t1, rn, b1 = TEMPERATURE_KINETICS.get(scenario.temperature, TEMPERATURE_KINETICS[30])
    agg = 1.0 - np.exp(-k2 * time)
    firm = 1.0 - np.exp(-k1 * time)
    lb_kinetic = 1.0 + (rn - 1.0) * b1 * agg + (rn - 1.0) * (1 - b1) * firm
    ax4.plot(time, lb_ratio, 'b-', linewidth=1.5, label='LB Dados', alpha=0.7)
    ax4.plot(time, lb_kinetic, 'r--', linewidth=1.5, label='LB Cinetico')
    ax4.axvline(t_max_spline, color='green', linestyle='-', linewidth=2, label=f't_max={t_max_spline:.1f}')
    ax4.axvline(t_cut_spline, color='red', linestyle='--', linewidth=2, label=f't_cut={t_cut_spline:.1f}')
    ax4.set_xlabel('Tempo (min)')
    ax4.set_ylabel('LB Ratio')
    ax4.set_title('Sigmoid vs Cinetico (Spline)')
    ax4.legend(loc='upper left', fontsize=9)
    ax4.grid(True, alpha=0.3)

    ax5 = axes[1, 1]
    methods = ['Gradient', 'Spline', 'Fit']
    t_max_vals = [t_max_grad, t_max_spline, t_max_fit]
    colors = ['orange', 'blue', 'green']
    bars = ax5.bar(methods, t_max_vals, color=colors, alpha=0.7)
    ax5.set_ylabel('t_max (min)')
    ax5.set_title(f'Comparacao t_max')
    for bar, val in zip(bars, t_max_vals):
        ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{val:.1f}',
                 ha='center', fontsize=11)
    ax5.set_ylim(0, max(t_max_vals) * 1.3)

    ax6 = axes[1, 2]
    ax6.axis('off')
    diff_grad_spline = abs(t_max_grad - t_max_spline)
    diff_fit_spline = abs(t_max_fit - t_max_spline)
    summary = (
        f"=== COMPARACAO METODOS ===\n\n"
        f"Cenario: {scenario.name}\n"
        f"Temperatura: {scenario.temperature} C\n\n"
        f"t_max por metodo:\n"
        f"  Gradient: {t_max_grad:.2f} min\n"
        f"  Spline:   {t_max_spline:.2f} min\n"
        f"  Fit:      {t_max_fit:.2f} min\n\n"
        f"Diferencas:\n"
        f"  Grad vs Spline: {diff_grad_spline:.2f} min\n"
        f"  Fit vs Spline:  {diff_fit_spline:.2f} min\n\n"
        f"t_cut (beta={scenario.beta}):\n"
        f"  Spline: {t_cut_spline:.2f} min\n\n"
        f"Modelo Cinetico:\n"
        f"  k1={k1:.6f} s^-1\n"
        f"  k2={k2:.4f} s^-1\n"
    )
    ax6.text(0.05, 0.95, summary, fontsize=10, family='monospace',
             verticalalignment='top', transform=ax6.transAxes)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Salvo: {output_path}")

scenarios = [
    Scenario("Leite de Cabra 30C", "goat", 30.0, 3.5, 1.0, 1.5),
    Scenario("Leite de Vaca 35C", "cow_skim", 35.0, 3.2, 1.0, 1.8),
    Scenario("Coalho Cottage 40C", "cottage_cheese", 40.0, 4.0, 0.8, 2.0),
    Scenario("Leite Cabra Alta Proteina", "goat", 35.0, 6.0, 1.0, 1.3),
    Scenario("Leite Vaca Baixa Temp", "cow_skim", 25.0, 3.5, 1.0, 2.2),
]

np.random.seed(42)

print("=" * 70)
print("COMPARACAO: GRADIENT vs SPLINE vs FIT para deteccao de t_max")
print("Baseado em Payne & Castillo (2007)")
print("=" * 70)

results = []

for i, scenario in enumerate(scenarios):
    print(f"\n{'='*70}")
    print(f"Cenario {i+1}: {scenario.name}")
    print(f"{'='*70}")

    time, lb_ratio, lb_base, t_max_actual, t0_actual = generate_realistic_data(scenario)

    t_max_grad = find_tmax_gradient(time, lb_ratio)
    t_max_spline = find_tmax_spline(time, lb_ratio)
    t_max_fit = find_tmax_fit(time, lb_ratio)

    d1_grad, d2_grad = compute_derivatives_gradient(time, lb_ratio)
    d1_spline, d2_spline = compute_derivatives_spline(time, lb_ratio)

    t_2min2_grad = find_t2min2(time, d2_grad)
    t_2min2_spline = find_t2min2(time, d2_spline)
    t_2min2_fit = t_2min2_spline

    t_cut_grad = scenario.beta * t_max_grad
    t_cut_spline = scenario.beta * t_max_spline
    t_cut_fit = scenario.beta * t_max_fit

    diff_gs = abs(t_max_grad - t_max_spline)
    diff_fs = abs(t_max_fit - t_max_spline)
    diff_gf = abs(t_max_grad - t_max_fit)

    print(f"  t_max teorico: ~{t_max_actual:.1f} min (t0={t0_actual:.1f})")
    print(f"  Gradient: t_max={t_max_grad:.2f}, t_cut={t_cut_grad:.2f}")
    print(f"  Spline:   t_max={t_max_spline:.2f}, t_cut={t_cut_spline:.2f}")
    print(f"  Fit:      t_max={t_max_fit:.2f}, t_cut={t_cut_fit:.2f}")
    print(f"  Diferencas: Grad-Spline={diff_gs:.2f}, Fit-Spline={diff_fs:.2f}, Grad-Fit={diff_gf:.2f}")

    safe_name = scenario.name.replace(' ', '_').replace('°', 'deg').replace('%', 'pct')
    output_path = os.path.join(OUTPUT_DIR, f"compare_{i+1}_{safe_name}.png")
    plot_comparison_results(time, lb_ratio, lb_base, t_max_grad, t_max_spline, t_max_fit,
                          t_cut_grad, t_cut_spline, t_cut_fit,
                          t_2min2_grad, t_2min2_spline, t_2min2_fit,
                          d1_grad, d2_grad, d1_spline, d2_spline,
                          scenario, output_path)

    results.append({
        'scenario': scenario.name,
        't_max_actual': t_max_actual,
        't_max_grad': t_max_grad,
        't_max_spline': t_max_spline,
        't_max_fit': t_max_fit,
        't_cut_spline': t_cut_spline,
        'diff_gs': diff_gs,
        'diff_fs': diff_fs,
    })

print("\n" + "=" * 70)
print("RESUMO COMPARATIVO")
print("=" * 70)
print(f"\n{'Cenario':<30} {'Teorico':>10} {'Gradient':>10} {'Spline':>10} {'Fit':>10}")
print("-" * 75)
for r in results:
    print(f"{r['scenario']:<30} {r['t_max_actual']:>10.1f} {r['t_max_grad']:>10.2f} {r['t_max_spline']:>10.2f} {r['t_max_fit']:>10.2f}")

avg_diff_gs = np.mean([r['diff_gs'] for r in results])
avg_diff_fs = np.mean([r['diff_fs'] for r in results])

print(f"\nDiferenca media Grad-Spline: {avg_diff_gs:.2f} min")
print(f"Diferenca media Fit-Spline: {avg_diff_fs:.2f} min")

if avg_diff_gs < 3 and avg_diff_fs < 3:
    print("\n=> SPLINE e FIT sao consistentes entre si e mais estaveis que Gradient")
elif avg_diff_gs > avg_diff_fs:
    print("\n=> FIT e mais confiavel que Spline (menor variacao)")
else:
    print("\n=> SPLINE e mais confiavel (menor diferenca media)")

print("\n" + "=" * 70)
print(f"GRAFICOS SALVOS EM: {OUTPUT_DIR}/compare_*.png")
print("=" * 70)