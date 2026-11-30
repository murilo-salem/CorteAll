import numpy as np
import pandas as pd
import os
from scipy.optimize import curve_fit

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

class ReferenceDatasetGenerator:
    def __init__(self, seed=42):
        np.random.seed(seed)

    @staticmethod
    def sigmoid_model(t, L, k, t0, b):
        return b + L / (1 + np.exp(-k * (t - t0)))

    def generate_reference_data(self, milk_type, temperature, protein_pct,
                                enzyme_conc=1.0, beta=1.5, noise_level=0.01,
                                num_points=900, time_range=(0, 90)):
        time = np.linspace(time_range[0], time_range[1], num_points)
        lb_increase = LB_INCREASE.get(milk_type, 0.5)

        base_tmax = 30.0 * np.exp(-0.07 * (temperature - 30)) / enzyme_conc
        base_tmax = np.clip(base_tmax, 15, 60)

        latent = np.random.uniform(10, 20)
        L_true = lb_increase
        k_true = 0.12 + 0.01 * (40 - temperature)
        t0_true = latent + base_tmax * 0.9
        b_true = 1.0

        lb_true = b_true + L_true / (1 + np.exp(-k_true * (time - t0_true)))

        noise = np.random.normal(0, noise_level, len(time))
        lb_measured = np.clip(lb_true + noise, 0.85, 1.0 + lb_increase * 1.2)

        try:
            popt, _ = curve_fit(
                self.sigmoid_model, time, lb_measured,
                p0=[L_true, k_true, t0_true, b_true],
                maxfev=20000
            )
            L_fit, k_fit, t0_fit, b_fit = popt
        except:
            L_fit, k_fit, t0_fit, b_fit = L_true, k_true, t0_true, b_true

        k2, k1, t2, t1, rn, b1 = self._get_kinetic_params(temperature, protein_pct)

        t_cut = beta * t0_fit
        t_cut_corrected = beta * t0_fit * (1 - 0.05 * protein_pct)

        return {
            'time': time,
            'lb_true': lb_true,
            'lb_measured': lb_measured,
            'milk_type': milk_type,
            'temperature': temperature,
            'protein_pct': protein_pct,
            'enzyme_conc': enzyme_conc,
            'beta': beta,
            'latent': latent,
            'L_true': L_true,
            'k_true': k_true,
            't0_true': t0_true,
            'b_true': b_true,
            'L_fit': L_fit,
            'k_fit': k_fit,
            't0_fit': t0_fit,
            'b_fit': b_fit,
            't_cut': t_cut,
            't_cut_corrected': t_cut_corrected,
            'k1': k1,
            'k2': k2,
            't1': t1,
            't2': t2,
            'rn': rn,
            'b1_param': b1,
        }

    def _get_kinetic_params(self, temperature, protein_pct):
        temps = sorted(TEMPERATURE_KINETICS.keys())
        proteins = sorted(PROTEIN_KINETICS.keys())

        t_idx = min(max(0, len(temps) - 1 - sum(temperature > t for t in temps)), len(temps) - 1)
        p_idx = min(max(0, len(proteins) - 1 - sum(protein_pct > p for p in proteins)), len(proteins) - 1)

        t_k = TEMPERATURE_KINETICS[temps[t_idx]]
        p_k = PROTEIN_KINETICS[proteins[p_idx]]

        return tuple((t_k[i] + p_k[i]) / 2 for i in range(6))

def create_reference_csv(output_path):
    generator = ReferenceDatasetGenerator(seed=42)

    scenarios = [
        {'milk_type': 'goat', 'temperature': 30, 'protein_pct': 3.5, 'enzyme_conc': 1.0, 'beta': 1.5},
        {'milk_type': 'goat', 'temperature': 35, 'protein_pct': 6.0, 'enzyme_conc': 1.0, 'beta': 1.3},
        {'milk_type': 'cow_skim', 'temperature': 30, 'protein_pct': 3.2, 'enzyme_conc': 1.0, 'beta': 1.7},
        {'milk_type': 'cow_skim', 'temperature': 35, 'protein_pct': 3.2, 'enzyme_conc': 1.0, 'beta': 1.8},
        {'milk_type': 'cow_skim', 'temperature': 25, 'protein_pct': 3.5, 'enzyme_conc': 1.0, 'beta': 2.2},
        {'milk_type': 'cottage_cheese', 'temperature': 40, 'protein_pct': 4.0, 'enzyme_conc': 0.8, 'beta': 2.0},
        {'milk_type': 'cottage_cheese', 'temperature': 35, 'protein_pct': 4.5, 'enzyme_conc': 0.9, 'beta': 1.9},
        {'milk_type': 'goat', 'temperature': 25, 'protein_pct': 4.0, 'enzyme_conc': 1.0, 'beta': 1.6},
    ]

    all_data = []
    metadata = []

    for i, scenario in enumerate(scenarios):
        print(f"Gerando dataset {i+1}/{len(scenarios)}: {scenario['milk_type']} @ {scenario['temperature']}C")

        data = generator.generate_reference_data(**scenario, noise_level=0.01)

        milk_type = scenario['milk_type']
        temp = scenario['temperature']
        scenario_name = f"{milk_type}_{temp}C_P{int(scenario['protein_pct']*10)}"

        for j in range(len(data['time'])):
            all_data.append({
                'dataset_id': i + 1,
                'scenario_name': scenario_name,
                'time_min': data['time'][j],
                'lb_true': data['lb_true'][j],
                'lb_measured': data['lb_measured'][j],
            })

        metadata.append({
            'dataset_id': i + 1,
            'scenario_name': scenario_name,
            'milk_type': milk_type,
            'temperature_C': temp,
            'protein_pct': scenario['protein_pct'],
            'enzyme_conc': scenario['enzyme_conc'],
            'beta': scenario['beta'],
            'latent_period_min': data['latent'],
            'L_true': data['L_true'],
            'k_true': data['k_true'],
            't0_true_min': data['t0_true'],
            'b_true': data['b_true'],
            'L_fit': data['L_fit'],
            'k_fit': data['k_fit'],
            't0_fit_min': data['t0_fit'],
            'b_fit': data['b_fit'],
            't_cut_min': data['t_cut'],
            't_cut_corrected_min': data['t_cut_corrected'],
            'k1_s_1': data['k1'],
            'k2_s_1': data['k2'],
            't1_s': data['t1'],
            't2_s': data['t2'],
            'rn': data['rn'],
            'b1_param': data['b1_param'],
            'error_t0_min': abs(data['t0_fit'] - data['t0_true']),
            'r_squared': 1 - np.sum((data['lb_measured'] - generator.sigmoid_model(data['time'], data['L_fit'], data['k_fit'], data['t0_fit'], data['b_fit']))**2) / np.sum((data['lb_measured'] - np.mean(data['lb_measured']))**2),
        })

    df_data = pd.DataFrame(all_data)
    df_metadata = pd.DataFrame(metadata)

    df_data.to_csv(output_path.replace('.csv', '_data.csv'), index=False)
    df_metadata.to_csv(output_path.replace('.csv', '_metadata.csv'), index=False)

    print(f"\nDataset gerado com sucesso!")
    print(f"  - Dados: {output_path.replace('.csv', '_data.csv')}")
    print(f"  - Metadados: {output_path.replace('.csv', '_metadata.csv')}")
    print(f"  - Total de pontos: {len(df_data)}")
    print(f"  - Cenarios: {len(df_metadata)}")

    return df_data, df_metadata

def create_summary_report(df_metadata, output_path):
    with open(output_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("REFERENCIA DATASET - MONITORAMENTO DE COAGULACAO DO LEITE\n")
        f.write("Baseado em Payne & Castillo (2007)\n")
        f.write("=" * 80 + "\n\n")

        f.write("RESUMO DOS DATASETS\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'ID':>3} {'Cenario':<25} {'Tipo':<12} {'Temp':>5} {'Proteina':>8} {'beta':>6} {'t0_true':>10} {'t0_fit':>10} {'Erro':>8} {'R2':>8}\n")
        f.write("-" * 80 + "\n")

        for _, row in df_metadata.iterrows():
            f.write(f"{row['dataset_id']:>3} {row['scenario_name']:<25} {row['milk_type']:<12} {row['temperature_C']:>5} {row['protein_pct']:>8.1f} {row['beta']:>6.2f} {row['t0_true_min']:>10.2f} {row['t0_fit_min']:>10.2f} {row['error_t0_min']:>8.3f} {row['r_squared']:>8.4f}\n")

        f.write("-" * 80 + "\n")

        f.write("\nPARAMETROS CINETICOS\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'ID':>3} {'Cenario':<25} {'k1 (s-1)':>12} {'k2 (s-1)':>12} {'t1 (s)':>10} {'t2 (s)':>10}\n")
        f.write("-" * 80 + "\n")

        for _, row in df_metadata.iterrows():
            f.write(f"{row['dataset_id']:>3} {row['scenario_name']:<25} {row['k1_s_1']:>12.6f} {row['k2_s_1']:>12.4f} {row['t1_s']:>10.1f} {row['t2_s']:>10.1f}\n")

        f.write("-" * 80 + "\n")

        avg_error = df_metadata['error_t0_min'].mean()
        avg_r2 = df_metadata['r_squared'].mean()

        f.write(f"\nMEDIAS GERAIS:\n")
        f.write(f"  Erro medio t0: {avg_error:.4f} min\n")
        f.write(f"  R2 medio: {avg_r2:.4f}\n")

        f.write("\n" + "=" * 80 + "\n")
        f.write("FIM DO RELATORIO\n")
        f.write("=" * 80 + "\n")

    print(f"Relatorio salvo em: {output_path}")

if __name__ == "__main__":
    output_csv = os.path.join(OUTPUT_DIR, "reference_dataset.csv")
    output_report = os.path.join(OUTPUT_DIR, "reference_dataset_report.txt")

    df_data, df_metadata = create_reference_csv(output_csv)
    create_summary_report(df_metadata, output_report)

    print("\n" + "=" * 70)
    print("ARQUIVOS GERADOS")
    print("=" * 70)
    print(f"1. reference_dataset_data.csv - Dados experimentais (time, lb_true, lb_measured)")
    print(f"2. reference_dataset_metadata.csv - Metadados dos cenarios")
    print(f"3. reference_dataset_report.txt - Relatorio resumido")
    print(f"\nLocal: {OUTPUT_DIR}")
    print("=" * 70)