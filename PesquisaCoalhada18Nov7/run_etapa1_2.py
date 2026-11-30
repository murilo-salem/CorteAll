import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, least_squares
from scipy.interpolate import UnivariateSpline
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

PROTEIN_KINETICS = {
    3: (0.201, 0.000913, 378, 1277, 1.79, 17.3),
    5: (0.073, 0.000706, 630, 1718, 2.04, 25.7),
    7: (0.030, 0.000580, 1040, 1881, 2.11, 27.4),
}

@dataclass
class Scenario:
    name: str
    milk_type: str
    temperature: float
    protein_pct: float
    enzyme_concentration: float
    beta: float
    gamma: float
    t_max_true: float = None

class CalibratedSigmoidModel:
    def __init__(self):
        self.L = None
        self.k = None
        self.t0 = None
        self.b = None
        self.popt = None

    @staticmethod
    def model(t, L, k, t0, b):
        return b + L / (1 + np.exp(-k * (t - t0)))

    def fit(self, time, lb_ratio, p0=None):
        if p0 is None:
            L0 = lb_ratio.max() - lb_ratio.min()
            k0 = 0.15
            t0_estimate = time[np.argmax(np.gradient(lb_ratio, time))]
            b0 = lb_ratio.min()
            p0 = [L0, k0, t0_estimate, b0]

        try:
            self.popt, _ = curve_fit(self.model, time, lb_ratio, p0=p0, maxfev=10000)
            self.L, self.k, self.t0, self.b = self.popt
            return True
        except:
            return False

    def predict(self, time):
        return self.model(time, *self.popt)

    def t_max(self):
        return self.t0

    def derivative(self, t):
        exp_term = np.exp(-self.k * (t - self.t0))
        denom = (1 + exp_term) ** 2
        return self.L * self.k * exp_term / denom

    def second_derivative(self, t):
        exp_term = np.exp(-self.k * (t - self.t0))
        term = exp_term * (1 - exp_term)
        return self.L * (self.k ** 2) * term / ((1 + exp_term) ** 3)

def generate_calibrated_data(scenario, num_points=900):
    time = np.linspace(0, 90, num_points)
    lb_increase = LB_INCREASE.get(scenario.milk_type, 0.5)

    base_tmax = 30.0 * np.exp(-0.07 * (scenario.temperature - 30)) / scenario.enzyme_concentration
    base_tmax = np.clip(base_tmax, 15, 60)

    latent = np.random.uniform(8, 15)
    L_true = lb_increase
    k_true = 0.12 + 0.01 * (40 - scenario.temperature)
    t0_true = latent + base_tmax * 0.9
    b_true = 1.0

    lb_base = b_true + L_true / (1 + np.exp(-k_true * (time - t0_true)))

    noise = np.random.normal(0, 0.01, len(time))
    lb_ratio = np.clip(lb_base + noise, 0.85, 1.0 + lb_increase * 1.1)

    return time, lb_ratio, lb_base, base_tmax, t0_true, k_true

def find_tmax_fit(model):
    return model.t0()

def compute_derivatives_from_model(model, time):
    d1 = model.derivative(time)
    d2 = model.second_derivative(time)
    return d1, d2

def find_t2min2(time, d2):
    sign_changes = np.diff(np.sign(d2))
    crossings = np.where(sign_changes != 0)[0]
    if len(crossings) >= 2:
        return time[crossings[1] + 1]
    return None

def calculate_t_cut(t_max, beta, protein_pct=None, gamma=-0.05, beta0=None):
    if protein_pct is not None and beta0 is not None:
        return beta0 * t_max * (1 + gamma * protein_pct)
    return beta * t_max

def get_kinetic_params(temperature, protein_pct):
    temps = sorted(TEMPERATURE_KINETICS.keys())
    proteins = sorted(PROTEIN_KINETICS.keys())

    t_vals = list(TEMPERATURE_KINETICS.keys())
    p_vals = list(PROTEIN_KINETICS.keys())

    t_idx = 0
    for i, t in enumerate(t_vals):
        if temperature <= t:
            t_idx = i
            break
    t_k = TEMPERATURE_KINETICS[t_vals[t_idx]]

    p_idx = 0
    for i, p in enumerate(p_vals):
        if protein_pct <= p:
            p_idx = i
            break
    p_k = PROTEIN_KINETICS[p_vals[p_idx]]

    return {
        'k2': (t_k[0] + p_k[0]) / 2,
        'k1': (t_k[1] + p_k[1]) / 2,
        't2': (t_k[2] + p_k[2]) / 2,
        't1': (t_k[3] + p_k[3]) / 2,
        'rn': (t_k[4] + p_k[4]) / 2,
        'b1': (t_k[5] + p_k[5]) / 2,
    }

def plot_calibrated_results(time, lb_ratio, lb_base, model, t_max_fit, t_cut_simple,
                            t_cut_corrected, t_2min2, scenario, kinetic_params, output_path):
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    ax1 = axes[0, 0]
    lb_pred = model.predict(time)
    ax1.plot(time, lb_ratio, 'b.', markersize=2, alpha=0.5, label='LB Ratio (dados)')
    ax1.plot(time, lb_pred, 'r-', linewidth=2, label=f'Modelo Ajustado')
    ax1.axvline(t_max_fit, color='green', linestyle='-', linewidth=2, label=f't_max={t_max_fit:.1f} min')
    ax1.axvline(t_cut_simple, color='orange', linestyle='--', linewidth=2, label=f't_cut={t_cut_simple:.1f} min')
    ax1.axvline(t_cut_corrected, color='red', linestyle='-.', linewidth=2, label=f't_cut_corr={t_cut_corrected:.1f} min')
    ax1.set_xlabel('Tempo (min)')
    ax1.set_ylabel('LB Ratio')
    ax1.set_title(f'Perfil LB - {scenario.name}\nParametros Calibrados')
    ax1.legend(loc='upper left', fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2 = axes[0, 1]
    d1, d2 = compute_derivatives_from_model(model, time)
    ax2.plot(time, d1, 'b-', linewidth=1.5, label='1a Derivada')
    ax2_twin = ax2.twinx()
    ax2_twin.plot(time, d2, 'r-', linewidth=1.5, label='2a Derivada')
    ax2.axvline(t_max_fit, color='green', linestyle='-', alpha=0.7)
    if t_2min2:
        ax2.axvline(t_2min2, color='purple', linestyle=':', label=f't_2min2={t_2min2:.1f}')
    ax2.set_xlabel('Tempo (min)')
    ax2.set_ylabel('1a Derivada', color='blue')
    ax2_twin.set_ylabel('2a Derivada', color='red')
    ax2.set_title('Derivadas do Modelo')
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=8)

    ax3 = axes[0, 2]
    k2 = kinetic_params['k2']
    k1 = kinetic_params['k1']
    rn = kinetic_params['rn']
    b1 = kinetic_params['b1']
    agg = 1.0 - np.exp(-k2 * time)
    firm = 1.0 - np.exp(-k1 * time)
    lb_kinetic = 1.0 + (rn - 1.0) * b1 * agg + (rn - 1.0) * (1 - b1) * firm
    ax3.plot(time, lb_ratio, 'b.', markersize=2, alpha=0.3, label='LB Dados')
    ax3.plot(time, lb_pred, 'g-', linewidth=2, label='Modelo Sigmoid')
    ax3.plot(time, lb_kinetic, 'r--', linewidth=2, label='Modelo Cinetico')
    ax3.axvline(t_max_fit, color='green', linestyle='-', linewidth=2)
    ax3.set_xlabel('Tempo (min)')
    ax3.set_ylabel('LB Ratio')
    ax3.set_title('Sigmoid vs Cinetico')
    ax3.legend(loc='upper left', fontsize=9)
    ax3.grid(True, alpha=0.3)

    ax4 = axes[1, 0]
    methods = ['Simples', 'Corrigido']
    t_cuts = [t_cut_simple, t_cut_corrected]
    colors = ['orange', 'red']
    bars = ax4.bar(methods, t_cuts, color=colors, alpha=0.7)
    ax4.set_ylabel('t_cut (min)')
    ax4.set_title(f't_cut: Simples vs Corrigido\nbeta={scenario.beta}, gamma={scenario.gamma}, P={scenario.protein_pct}%')
    for bar, val in zip(bars, t_cuts):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{val:.1f}',
                 ha='center', fontsize=11)
    ax4.set_ylim(0, max(t_cuts) * 1.3)

    ax5 = axes[1, 1]
    x = np.arange(3)
    params = ['L (amplitude)', 'k (steepness)', 't0 (inflexao)']
    values = [model.L, model.k, model.t0]
    ax5.bar(x, values, color=['blue', 'green', 'orange'], alpha=0.7)
    ax5.set_xticks(x)
    ax5.set_xticklabels(params)
    ax5.set_ylabel('Valor')
    ax5.set_title('Parametros Calibrados do Modelo')
    for i, v in enumerate(values):
        ax5.text(i, v + max(values)*0.05, f'{v:.3f}', ha='center', fontsize=10)

    ax6 = axes[1, 2]
    ax6.axis('off')
    t_2min2_str = f"t_2min2 (gelacao): {t_2min2:.2f} min\n\n" if t_2min2 else "t_2min2 (gelacao): nao detectado\n\n"
    summary = (
        f"=== MODELO CALIBRADO ===\n\n"
        f"Cenario: {scenario.name}\n"
        f"Tipo de leite: {scenario.milk_type}\n"
        f"Temperatura: {scenario.temperature} C\n"
        f"Proteina: {scenario.protein_pct}%\n"
        f"Enzima: {scenario.enzyme_concentration}x\n\n"
        f"t_max (inflexao): {t_max_fit:.2f} min\n\n"
        f"t_cut (sem correcao, beta={scenario.beta}):\n"
        f"  = {scenario.beta} * {t_max_fit:.2f} = {t_cut_simple:.2f} min\n\n"
        f"t_cut (com correcao P):\n"
        f"  = beta0 * t_max * (1 + gamma*P)\n"
        f"  = {scenario.beta} * {t_max_fit:.2f} * (1 + {scenario.gamma}*{scenario.protein_pct})\n"
        f"  = {t_cut_corrected:.2f} min\n\n"
        f"{t_2min2_str}"
        f"Modelo Cinetico:\n"
        f"  k1 = {kinetic_params['k1']:.6f} s^-1\n"
        f"  k2 = {kinetic_params['k2']:.4f} s^-1\n"
    )
    ax6.text(0.05, 0.95, summary, fontsize=10, family='monospace',
             verticalalignment='top', transform=ax6.transAxes)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Salvo: {output_path}")

scenarios = [
    Scenario("Leite de Cabra 30C", "goat", 30.0, 3.5, 1.0, 1.5, -0.05),
    Scenario("Leite de Vaca 35C", "cow_skim", 35.0, 3.2, 1.0, 1.8, -0.04),
    Scenario("Coalho Cottage 40C", "cottage_cheese", 40.0, 4.0, 0.8, 2.0, -0.03),
    Scenario("Leite Cabra Alta Proteina", "goat", 35.0, 6.0, 1.0, 1.3, -0.06),
    Scenario("Leite Vaca Baixa Temp", "cow_skim", 25.0, 3.5, 1.0, 2.2, -0.04),
]

np.random.seed(42)

print("=" * 70)
print("ETAPA 1 E 2: Modelo Calibrado + Correcao de Proteina")
print("=" * 70)

results = []

for i, scenario in enumerate(scenarios):
    print(f"\n{'='*70}")
    print(f"Cenario {i+1}: {scenario.name}")
    print(f"{'='*70}")

    time, lb_ratio, lb_base, t_max_true, t0_true, k_true = generate_calibrated_data(scenario)

    model = CalibratedSigmoidModel()
    success = model.fit(time, lb_ratio)

    if not success:
        print("  AVISO: Ajuste falhou, usando t_max teorico")
        t_max_fit = t0_true
    else:
        t_max_fit = model.t0

    d1, d2 = compute_derivatives_from_model(model, time)
    t_2min2 = find_t2min2(time, d2)

    t_cut_simple = calculate_t_cut(t_max_fit, scenario.beta)
    t_cut_corrected = calculate_t_cut(t_max_fit, scenario.beta, scenario.protein_pct, scenario.gamma)

    kinetic_params = get_kinetic_params(scenario.temperature, scenario.protein_pct)

    print(f"  t_max verdadeiro (simulado): {t0_true:.2f} min")
    print(f"  t_max ajustado (modelo):     {t_max_fit:.2f} min")
    print(f"  Erro de ajuste: {abs(t_max_fit - t0_true):.2f} min")
    print(f"  Parametros calibrados: L={model.L:.4f}, k={model.k:.4f}, t0={model.t0:.2f}, b={model.b:.4f}")
    print(f"  t_cut (simples, beta={scenario.beta}): {t_cut_simple:.2f} min")
    print(f"  t_cut (corrigido, P={scenario.protein_pct}%): {t_cut_corrected:.2f} min")
    print(f"  t_2min2 (gelacao): {t_2min2:.2f} min" if t_2min2 else "  t_2min2: nao detectado")
    print(f"  k1={kinetic_params['k1']:.6f} s^-1, k2={kinetic_params['k2']:.4f} s^-1")

    safe_name = scenario.name.replace(' ', '_').replace('°', 'deg').replace('%', 'pct')
    output_path = os.path.join(OUTPUT_DIR, f"calibrated_{i+1}_{safe_name}.png")
    plot_calibrated_results(time, lb_ratio, lb_base, model, t_max_fit, t_cut_simple,
                          t_cut_corrected, t_2min2, scenario, kinetic_params, output_path)

    results.append({
        'scenario': scenario.name,
        'milk_type': scenario.milk_type,
        'temperature': scenario.temperature,
        'protein_pct': scenario.protein_pct,
        't_max_true': t0_true,
        't_max_fit': t_max_fit,
        't_cut_simple': t_cut_simple,
        't_cut_corrected': t_cut_corrected,
        't_2min2': t_2min2,
        'error': abs(t_max_fit - t0_true),
        'L': model.L,
        'k': model.k,
        'k1': kinetic_params['k1'],
        'k2': kinetic_params['k2'],
    })

print("\n" + "=" * 70)
print("RESUMO ETAPA 1 E 2")
print("=" * 70)
print(f"\n{'Cenario':<30} {'t_max_true':>12} {'t_max_fit':>12} {'Erro':>8} {'t_cut_simple':>12} {'t_cut_corr':>12}")
print("-" * 95)
for r in results:
    t2 = f"{r['t_2min2']:.1f}" if r['t_2min2'] else "N/A"
    print(f"{r['scenario']:<30} {r['t_max_true']:>12.2f} {r['t_max_fit']:>12.2f} {r['error']:>8.2f} {r['t_cut_simple']:>12.2f} {r['t_cut_corrected']:>12.2f}")

avg_error = np.mean([r['error'] for r in results])
print(f"\nErro medio de calibracao: {avg_error:.2f} min")

if avg_error < 2:
    print("=> CALIBRACAO BEM SUCEDIDA (erro medio < 2 min)")
elif avg_error < 5:
    print("=> CALIBRACAO ACEITAVEL (erro medio < 5 min)")

print("\n" + "=" * 70)
print(f"GRAFICOS SALVOS EM: {OUTPUT_DIR}/calibrated_*.png")
print("=" * 70)