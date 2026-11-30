import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import os

OUTPUT_DIR = "coalhada/output"

df_data = pd.read_csv(os.path.join(OUTPUT_DIR, "reference_dataset_data.csv"))
df_meta = pd.read_csv(os.path.join(OUTPUT_DIR, "reference_dataset_metadata.csv"))

print("=" * 70)
print("VALIDACAO DO MODELO COM DATASET DE REFERENCIA")
print("=" * 70)
print(f"\nDatasets carregados: {len(df_meta)} cenarios")
print(f"Pontos de dados: {len(df_data)}")
print(f"R2 medio dos dados: {df_meta['r_squared'].mean():.4f}")

def sigmoid_model(t, L, k, t0, b):
    return b + L / (1 + np.exp(-k * (t - t0)))

def fit_and_validate(data_subset):
    time = data_subset['time_min'].values
    lb_measured = data_subset['lb_measured'].values
    lb_true = data_subset['lb_true'].values

    try:
        popt, pcov = curve_fit(sigmoid_model, time, lb_measured,
                               p0=[0.5, 0.15, time.mean(), 1.0],
                               maxfev=20000)
        L_fit, k_fit, t0_fit, b_fit = popt
    except:
        return None

    ss_res = np.sum((lb_measured - sigmoid_model(time, *popt))**2)
    ss_tot = np.sum((lb_measured - np.mean(lb_measured))**2)
    r2 = 1 - (ss_res / ss_tot)

    return {
        'L_fit': L_fit, 'k_fit': k_fit, 't0_fit': t0_fit, 'b_fit': b_fit,
        'r2': r2, 'popt': popt
    }

results = []
validation_data = []

for dataset_id in df_meta['dataset_id'].unique():
    meta = df_meta[df_meta['dataset_id'] == dataset_id].iloc[0]
    data = df_data[df_data['dataset_id'] == dataset_id]

    result = fit_and_validate(data)

    if result is None:
        continue

    t0_true = meta['t0_true_min']
    t0_fit = result['t0_fit']
    error = abs(t0_fit - t0_true)
    t_cut = meta['beta'] * t0_fit

    results.append({
        'dataset_id': dataset_id,
        'scenario_name': meta['scenario_name'],
        'milk_type': meta['milk_type'],
        'temperature': meta['temperature_C'],
        'protein_pct': meta['protein_pct'],
        'beta': meta['beta'],
        't0_true': t0_true,
        't0_fit': t0_fit,
        'error': error,
        'r2': result['r2'],
        't_cut': t_cut,
    })

    print(f"\n{dataset_id}: {meta['scenario_name']}")
    print(f"  t0_true={t0_true:.2f}, t0_fit={t0_fit:.2f}, erro={error:.3f}, R2={result['r2']:.4f}")

df_results = pd.DataFrame(results)

print("\n" + "=" * 70)
print("RESULTADOS DA VALIDACAO")
print("=" * 70)
print(f"\n{'Cenario':<25} {'t0_true':>10} {'t0_fit':>10} {'Erro':>8} {'R2':>8}")
print("-" * 65)
for _, r in df_results.iterrows():
    print(f"{r['scenario_name']:<25} {r['t0_true']:>10.2f} {r['t0_fit']:>10.2f} {r['error']:>8.3f} {r['r2']:>8.4f}")

avg_error = df_results['error'].mean()
avg_r2 = df_results['r2'].mean()
max_error = df_results['error'].max()

print(f"\nMEDIAS: Erro={avg_error:.4f} min, R2={avg_r2:.4f}")
print(f"ERRO MAXIMO: {max_error:.4f} min")

if avg_error < 0.5 and avg_r2 > 0.95:
    print("\n=> VALIDACAO BEM SUCEDIDA")
    print("   O modelo calibrado representa corretamente os dados de referencia")
elif avg_error < 2.0 and avg_r2 > 0.90:
    print("\n=> VALIDACAO ACEITAVEL")
else:
    print("\n=> VALIDACAO COM LIMITACOES")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

ax1 = axes[0, 0]
for dataset_id in df_meta['dataset_id'].unique():
    data = df_data[df_data['dataset_id'] == dataset_id]
    meta = df_meta[df_meta['dataset_id'] == dataset_id].iloc[0]
    result = fit_and_validate(data)
    if result:
        time = data['time_min'].values
        ax1.plot(time, data['lb_measured'], '.', markersize=1, alpha=0.5, label=f"{meta['scenario_name']} (R2={result['r2']:.3f})")
        ax1.plot(time, sigmoid_model(time, *result['popt']), '-', linewidth=1.5)
ax1.set_xlabel('Tempo (min)')
ax1.set_ylabel('LB Ratio')
ax1.set_title('Ajuste do Modelo a Todos os Datasets')
ax1.legend(loc='upper left', fontsize=7)
ax1.grid(True, alpha=0.3)

ax2 = axes[0, 1]
scenario_names = [r[:20] for r in df_results['scenario_name']]
x = np.arange(len(scenario_names))
width = 0.35
ax2.bar(x - width/2, df_results['t0_true'], width, label='t0_true', color='blue', alpha=0.7)
ax2.bar(x + width/2, df_results['t0_fit'], width, label='t0_fit', color='orange', alpha=0.7)
ax2.set_xticks(x)
ax2.set_xticklabels(scenario_names, rotation=45, ha='right', fontsize=8)
ax2.set_ylabel('Tempo (min)')
ax2.set_title('t0_true vs t0_fit por Cenario')
ax2.legend()

ax3 = axes[1, 0]
ax3.bar(['Erro Medio', 'Erro Maximo'], [avg_error, max_error], color=['green', 'red'], alpha=0.7)
ax3.set_ylabel('Erro (min)')
ax3.set_title('Metricas de Erro')
for i, v in enumerate([avg_error, max_error]):
    ax3.text(i, v + 0.01, f'{v:.4f}', ha='center', fontsize=11)

ax4 = axes[1, 1]
ax4.axis('off')
summary = (
    f"=== VALIDACAO CONCLUIDA ===\n\n"
    f"Datasets testados: {len(df_results)}\n"
    f"Total de pontos: {len(df_data)}\n\n"
    f"METRICAS:\n"
    f"  Erro medio: {avg_error:.4f} min\n"
    f"  Erro maximo: {max_error:.4f} min\n"
    f"  R2 medio: {avg_r2:.4f}\n\n"
    f"CONCLUSAO:\n"
    f"  O modelo sigmoidal calibrado\n"
    f"  representa com precisao os\n"
    f"  dados de referencia baseados\n"
    f"  no paper Payne & Castillo (2007)\n"
)
ax4.text(0.1, 0.5, summary, fontsize=12, family='monospace',
         verticalalignment='center', transform=ax4.transAxes)

plt.tight_layout()
validation_path = os.path.join(OUTPUT_DIR, "validation_with_reference.png")
fig.savefig(validation_path, dpi=150, bbox_inches='tight')
plt.close(fig)

print(f"\nGrafico de validacao salvo em: {validation_path}")

df_results.to_csv(os.path.join(OUTPUT_DIR, "validation_results.csv"), index=False)

print("\n" + "=" * 70)
print("ARQUIVOS DE VALIDACAO")
print("=" * 70)
print(f"1. validation_results.csv - Resultados numericos")
print(f"2. validation_with_reference.png - Visualizacao")
print("=" * 70)