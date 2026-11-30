import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, least_squares
from scipy.interpolate import UnivariateSpline
from scipy.signal import savgol_filter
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
class ExperimentalData:
    time: np.ndarray
    lb_ratio: np.ndarray
    lb_true: np.ndarray
    scenario_name: str
    milk_type: str
    temperature: float
    protein_pct: float
    enzyme_conc: float
    beta: float
    gamma: float
    t_max_true: float

class CalibratedSigmoidModel:
    def __init__(self):
        self.L = None
        self.k = None
        self.t0 = None
        self.b = None
        self.popt = None
        self.pcov = None

    @staticmethod
    def model(t, L, k, t0, b):
        return b + L / (1 + np.exp(-k * (t - t0)))

    def fit(self, time, lb_ratio, p0=None, noise_scale='auto'):
        if p0 is None:
            L0 = lb_ratio.max() - lb_ratio.min()
            k0 = 0.15
            t0_estimate = time[np.argmax(np.gradient(lb_ratio, time))]
            b0 = lb_ratio.min()
            p0 = [L0, k0, t0_estimate, b0]

        try:
            if noise_scale == 'auto':
                sigma = np.ones(len(lb_ratio))
            else:
                sigma = np.full(len(lb_ratio), noise_scale)

            self.popt, self.pcov = curve_fit(
                self.model, time, lb_ratio, p0=p0, maxfev=20000,
                sigma=sigma, absolute_sigma=True
            )
            self.L, self.k, self.t0, self.b = self.popt
            return True
        except:
            return False

    def predict(self, time):
        return self.model(time, *self.popt)

    def t_max(self):
        return self.t0

    def residuals(self, time, lb_ratio):
        return lb_ratio - self.predict(time)

    def r_squared(self, time, lb_ratio):
        ss_res = np.sum(self.residuals(time, lb_ratio) ** 2)
        ss_tot = np.sum((lb_ratio - np.mean(lb_ratio)) ** 2)
        return 1 - (ss_res / ss_tot)

    def standard_errors(self):
        if self.pcov is None:
            return None
        return np.sqrt(np.diag(self.pcov))

def generate_experimental_data(scenario, num_points=900, noise_level=0.015, outliers=False):
    time = np.linspace(0, 90, num_points)
    lb_increase = LB_INCREASE.get(scenario.milk_type, 0.5)

    base_tmax = 30.0 * np.exp(-0.07 * (scenario.temperature - 30)) / scenario.enzyme_concentration
    base_tmax = np.clip(base_tmax, 15, 60)

    latent = np.random.uniform(8, 15)
    L_true = lb_increase * (1 + np.random.uniform(-0.1, 0.1))
    k_true = 0.12 + 0.01 * (40 - scenario.temperature) + np.random.uniform(-0.02, 0.02)
    t0_true = latent + base_tmax * (0.85 + np.random.uniform(-0.1, 0.1))
    b_true = 1.0 + np.random.uniform(-0.01, 0.01)

    lb_true = b_true + L_true / (1 + np.exp(-k_true * (time - t0_true)))

    noise = np.random.normal(0, noise_level, len(time))

    if outliers:
        outlier_idx = np.random.choice(len(time), size=int(0.02 * num_points), replace=False)
        noise[outlier_idx] = np.random.uniform(-0.1, 0.1, len(outlier_idx))

    lb_ratio = np.clip(lb_true + noise, 0.85, 1.0 + lb_increase * 1.2)

    return ExperimentalData(
        time=time,
        lb_ratio=lb_ratio,
        lb_true=lb_true,
        scenario_name=scenario.name,
        milk_type=scenario.milk_type,
        temperature=scenario.temperature,
        protein_pct=scenario.protein_pct,
        enzyme_conc=scenario.enzyme_concentration,
        beta=scenario.beta,
        gamma=scenario.gamma,
        t_max_true=t0_true
    )

def apply_preprocessing(data, method='savgol'):
    if method == 'savgol':
        lb_smooth = savgol_filter(data.lb_ratio, window_length=15, polyorder=3)
    elif method == 'spline':
        spline = UnivariateSpline(data.time, data.lb_ratio, s=len(data.time) * 0.1)
        lb_smooth = spline(data.time)
    elif method == 'gaussian':
        from scipy.ndimage import gaussian_filter1d
        lb_smooth = gaussian_filter1d(data.lb_ratio, sigma=3)
    else:
        lb_smooth = data.lb_ratio
    return lb_smooth

def fit_model(data, preprocess_method='savgol'):
    lb_smooth = apply_preprocessing(data, preprocess_method)

    model = CalibratedSigmoidModel()
    success = model.fit(data.time, lb_smooth)

    if not success:
        return None, None

    return model, lb_smooth

def find_t2min2(time, lb_ratio, method='spline'):
    lb_smooth = apply_preprocessing(ExperimentalData(
        time=time, lb_ratio=lb_ratio, lb_true=lb_ratio,
        scenario_name='', milk_type='', temperature=30,
        protein_pct=3.5, enzyme_conc=1.0, beta=1.5, gamma=-0.05,
        t_max_true=0
    ), method)

    spline = UnivariateSpline(time, lb_smooth, s=len(time) * 0.05)
    d1 = spline.derivative(1)(time)
    d2 = spline.derivative(2)(time)

    sign_changes = np.diff(np.sign(d2))
    crossings = np.where(sign_changes != 0)[0]
    if len(crossings) >= 2:
        return time[crossings[1] + 1]
    return None

def get_kinetic_params(temperature, protein_pct):
    temps = sorted(TEMPERATURE_KINETICS.keys())
    proteins = sorted(PROTEIN_KINETICS.keys())

    t_idx = 0
    for i, t in enumerate(temps):
        if temperature <= t:
            t_idx = i
            break
    t_k = TEMPERATURE_KINETICS[temps[t_idx]]

    p_idx = 0
    for i, p in enumerate(proteins):
        if protein_pct <= p:
            p_idx = i
            break
    p_k = PROTEIN_KINETICS[proteins[p_idx]]

    return {k: (t_k[i] + p_k[i]) / 2 for i, k in enumerate(['k2', 'k1', 't2', 't1', 'rn', 'b1'])}

def calculate_t_cut(t_max, beta, protein_pct=None, gamma=-0.05, beta0=None):
    if protein_pct is not None and beta0 is not None:
        return beta0 * t_max * (1 + gamma * protein_pct)
    return beta * t_max

def plot_validation_results(exp_data, model, lb_smooth, t_max_fit, t_cut_simple,
                           t_cut_corrected, t_2min2, kinetic_params, output_path):
    fig = plt.figure(figsize=(18, 14))
    gs = fig.add_gridspec(3, 3, figure=fig)

    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(exp_data.time, exp_data.lb_ratio, 'b.', markersize=2, alpha=0.4, label='Dados experimentais (com ruido)')
    ax1.plot(exp_data.time, lb_smooth, 'g-', linewidth=2, label='Dados pré-processados')
    ax1.plot(exp_data.time, model.predict(exp_data.time), 'r-', linewidth=2, label='Modelo ajustado')
    ax1.axvline(t_max_fit, color='green', linestyle='-', linewidth=2, label=f't_max={t_max_fit:.2f} min')
    ax1.axvline(t_cut_simple, color='orange', linestyle='--', linewidth=2, label=f't_cut(beta)={t_cut_simple:.2f} min')
    ax1.axvline(t_cut_corrected, color='red', linestyle='-.', linewidth=2, label=f't_cut(corr)={t_cut_corrected:.2f} min')
    ax1.axvline(exp_data.t_max_true, color='purple', linestyle=':', linewidth=2, label=f't_max(verdadeiro)={exp_data.t_max_true:.2f} min')
    ax1.set_xlabel('Tempo (min)', fontsize=12)
    ax1.set_ylabel('LB Ratio', fontsize=12)
    ax1.set_title(f'Validacao do Modelo - {exp_data.scenario_name}\nR²={model.r_squared(exp_data.time, exp_data.lb_ratio):.4f}', fontsize=14)
    ax1.legend(loc='upper left', fontsize=9)
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(gs[1, 0])
    residuals = model.residuals(exp_data.time, exp_data.lb_ratio)
    ax2.scatter(exp_data.time, residuals, s=5, alpha=0.5, color='blue')
    ax2.axhline(0, color='red', linestyle='--')
    ax2.set_xlabel('Tempo (min)')
    ax2.set_ylabel('Residuos')
    ax2.set_title('Residuos do Ajuste')
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(gs[1, 1])
    ax3.hist(residuals, bins=30, color='blue', alpha=0.7, edgecolor='black')
    ax3.axvline(0, color='red', linestyle='--')
    ax3.set_xlabel('Residuos')
    ax3.set_ylabel('Frequencia')
    ax3.set_title(f'Distribuicao dos Residuos\nMedia={np.mean(residuals):.4f}, DP={np.std(residuals):.4f}')

    ax4 = fig.add_subplot(gs[1, 2])
    x = np.arange(4)
    params = ['L', 'k', 't0', 'b']
    values = [model.L, model.k, model.t0, model.b]
    errors = model.standard_errors()
    ax4.bar(x, values, color=['blue', 'green', 'orange', 'purple'], alpha=0.7)
    if errors is not None:
        ax4.errorbar(x, values, yerr=errors, fmt='none', color='black', capsize=5)
    ax4.set_xticks(x)
    ax4.set_xticklabels(params)
    ax4.set_ylabel('Valor')
    ax4.set_title('Parametros Calibrados')
    for i, v in enumerate(values):
        ax4.text(i, v + max(values)*0.1, f'{v:.3f}', ha='center', fontsize=9)

    ax5 = fig.add_subplot(gs[2, 0])
    k2, k1 = kinetic_params['k2'], kinetic_params['k1']
    time_kin = np.linspace(0, 90, 900)
    agg = 1.0 - np.exp(-k2 * time_kin)
    firm = 1.0 - np.exp(-k1 * time_kin)
    lb_kinetic = 1.0 + (kinetic_params['rn'] - 1.0) * kinetic_params['b1'] * agg + \
                 (kinetic_params['rn'] - 1.0) * (1 - kinetic_params['b1']) * firm
    ax5.plot(exp_data.time, exp_data.lb_ratio, 'b.', markersize=1, alpha=0.3, label='Dados')
    ax5.plot(time_kin, lb_kinetic, 'r-', linewidth=2, label='Modelo Cinetico')
    ax5.axvline(t_max_fit, color='green', linestyle='-', alpha=0.7)
    ax5.set_xlabel('Tempo (min)')
    ax5.set_ylabel('LB Ratio')
    ax5.set_title('Modelo Cinetico')
    ax5.legend(loc='upper left', fontsize=9)

    ax6 = fig.add_subplot(gs[2, 1])
    comparison = ['t_max\nverdadeiro', 't_max\najustado', 't_cut\nsimples', 't_cut\ncorrigido']
    values = [exp_data.t_max_true, t_max_fit, t_cut_simple, t_cut_corrected]
    colors = ['purple', 'green', 'orange', 'red']
    bars = ax6.bar(comparison, values, color=colors, alpha=0.7)
    ax6.set_ylabel('Tempo (min)')
    ax6.set_title('Comparacao de Tempos')
    for bar, val in zip(bars, values):
        ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{val:.1f}',
                 ha='center', fontsize=10)

    ax7 = fig.add_subplot(gs[2, 2])
    ax7.axis('off')
    r2 = model.r_squared(exp_data.time, exp_data.lb_ratio)
    rmse = np.sqrt(np.mean(model.residuals(exp_data.time, exp_data.lb_ratio) ** 2))
    summary = (
        f"=== VALIDACAO EXPERIMENTAL ===\n\n"
        f"Cenario: {exp_data.scenario_name}\n"
        f"Temperatura: {exp_data.temperature} C\n"
        f"Proteina: {exp_data.protein_pct}%\n\n"
        f"Qualidade do ajuste:\n"
        f"  R² = {r2:.4f}\n"
        f"  RMSE = {rmse:.4f}\n"
        f"  Erro t_max = {abs(t_max_fit - exp_data.t_max_true):.2f} min\n\n"
        f"Modelo Cinetico:\n"
        f"  k1 = {kinetic_params['k1']:.6f} s^-1\n"
        f"  k2 = {kinetic_params['k2']:.4f} s^-1\n"
    )
    ax7.text(0.05, 0.95, summary, fontsize=10, family='monospace',
             verticalalignment='top', transform=ax7.transAxes)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Salvo: {output_path}")

@dataclass
class Scenario:
    name: str
    milk_type: str
    temperature: float
    protein_pct: float
    enzyme_concentration: float
    beta: float
    gamma: float

scenarios = [
    Scenario("Leite de Cabra 30C", "goat", 30.0, 3.5, 1.0, 1.5, -0.05),
    Scenario("Leite de Vaca 35C", "cow_skim", 35.0, 3.2, 1.0, 1.8, -0.04),
    Scenario("Coalho Cottage 40C", "cottage_cheese", 40.0, 4.0, 0.8, 2.0, -0.03),
    Scenario("Leite Cabra Alta Proteina", "goat", 35.0, 6.0, 1.0, 1.3, -0.06),
    Scenario("Leite Vaca Baixa Temp", "cow_skim", 25.0, 3.5, 1.0, 2.2, -0.04),
]

np.random.seed(42)

print("=" * 70)
print("ETAPA 3: VALIDACAO COM DADOS EXPERIMENTAIS SINTETICOS")
print("=" * 70)

all_results = []
preprocess_methods = ['savgol', 'spline', 'gaussian']

for i, scenario in enumerate(scenarios):
    print(f"\n{'='*70}")
    print(f"Cenario {i+1}: {scenario.name}")
    print(f"{'='*70}")

    exp_data = generate_experimental_data(
        scenario, num_points=900, noise_level=0.015, outliers=False
    )

    print(f"  Dados gerados: {len(exp_data.time)} pontos")
    print(f"  t_max verdadeiro: {exp_data.t_max_true:.2f} min")

    best_model = None
    best_r2 = -1
    best_smooth = None

    for method in preprocess_methods:
        model, lb_smooth = fit_model(exp_data, preprocess_method=method)
        if model is not None:
            r2 = model.r_squared(exp_data.time, exp_data.lb_ratio)
            print(f"  Metodo {method}: R²={r2:.4f}, t_max={model.t0:.2f}")
            if r2 > best_r2:
                best_r2 = r2
                best_model = model
                best_smooth = lb_smooth

    if best_model is None:
        print("  ERRO: Nenhum ajuste bem sucedido")
        continue

    t_max_fit = best_model.t0
    t_2min2 = find_t2min2(exp_data.time, exp_data.lb_ratio)
    t_cut_simple = calculate_t_cut(t_max_fit, scenario.beta)
    t_cut_corrected = calculate_t_cut(t_max_fit, scenario.beta, scenario.protein_pct, scenario.gamma)

    kinetic_params = get_kinetic_params(scenario.temperature, scenario.protein_pct)

    error_tmax = abs(t_max_fit - exp_data.t_max_true)
    r2 = best_model.r_squared(exp_data.time, exp_data.lb_ratio)
    rmse = np.sqrt(np.mean(best_model.residuals(exp_data.time, exp_data.lb_ratio) ** 2))

    print(f"\n  MELHOR AJUSTE: R²={r2:.4f}")
    print(f"  t_max ajustado: {t_max_fit:.2f} min (erro={error_tmax:.2f} min)")
    print(f"  t_cut simples: {t_cut_simple:.2f} min")
    print(f"  t_cut corrigido: {t_cut_corrected:.2f} min")
    print(f"  RMSE: {rmse:.4f}")

    safe_name = scenario.name.replace(' ', '_').replace('°', 'deg').replace('%', 'pct')
    output_path = os.path.join(OUTPUT_DIR, f"validation_{i+1}_{safe_name}.png")
    plot_validation_results(exp_data, best_model, best_smooth, t_max_fit, t_cut_simple,
                           t_cut_corrected, t_2min2, kinetic_params, output_path)

    all_results.append({
        'scenario': scenario.name,
        'milk_type': scenario.milk_type,
        'temperature': scenario.temperature,
        'protein_pct': scenario.protein_pct,
        't_max_true': exp_data.t_max_true,
        't_max_fit': t_max_fit,
        'error_tmax': error_tmax,
        'r2': r2,
        'rmse': rmse,
        't_cut_simple': t_cut_simple,
        't_cut_corrected': t_cut_corrected,
        't_2min2': t_2min2,
    })

print("\n" + "=" * 70)
print("RESUMO ETAPA 3: VALIDACAO")
print("=" * 70)
print(f"\n{'Cenario':<30} {'t_max_true':>12} {'t_max_fit':>12} {'Erro':>8} {'R²':>8} {'RMSE':>8}")
print("-" * 85)
for r in all_results:
    t2 = f"{r['t_2min2']:.1f}" if r['t_2min2'] else "N/A"
    print(f"{r['scenario']:<30} {r['t_max_true']:>12.2f} {r['t_max_fit']:>12.2f} {r['error_tmax']:>8.2f} {r['r2']:>8.4f} {r['rmse']:>8.4f}")

avg_error = np.mean([r['error_tmax'] for r in all_results])
avg_r2 = np.mean([r['r2'] for r in all_results])
avg_rmse = np.mean([r['rmse'] for r in all_results])

print(f"\nMEDIAS: Erro={avg_error:.2f} min, R²={avg_r2:.4f}, RMSE={avg_rmse:.4f}")

if avg_error < 1.0 and avg_r2 > 0.99:
    print("\n=> VALIDACAO BEM SUCEDIDA")
    print("   O modelo calibrado representa bem os dados experimentais")
elif avg_error < 3.0 and avg_r2 > 0.95:
    print("\n=> VALIDACAO ACEITAVEL")
else:
    print("\n=> VALIDACAO COM LIMITACOES - revisar modelo")

print("\n" + "=" * 70)
print(f"GRAFICOS SALVOS EM: {OUTPUT_DIR}/validation_*.png")
print("=" * 70)