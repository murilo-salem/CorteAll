"""Literary-based parameters for milk coagulation LB sensor simulation.
Based on Payne & Castillo (2007) and related dairy science literature.
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple

@dataclass
class KineticParameters:
    k2: float
    k1: float
    t2: float
    t1: float
    rn: float
    b1: float

class MilkType:
    GOAT = "goat"
    COW_SKIM = "cow_skim"
    COTTAGE_CHEESE = "cottage_cheese"

LB_INCREASE = {
    MilkType.GOAT: 0.20,
    MilkType.COW_SKIM: 0.50,
    MilkType.COTTAGE_CHEESE: 2.60,
}

TEMPERATURE_KINETICS = {
    20: KineticParameters(k2=0.00237, k1=0.000263, t2=1905, t1=2942, rn=1.67, b1=58.6),
    25: KineticParameters(k2=0.00810, k1=0.000324, t2=885, t1=2306, rn=1.87, b1=27.6),
    30: KineticParameters(k2=0.0310, k1=0.000469, t2=379, t1=1531, rn=2.08, b1=14.4),
    35: KineticParameters(k2=0.100, k1=0.000888, t2=166, t1=857, rn=2.14, b1=9.93),
    40: KineticParameters(k2=0.365, k1=0.00172, t2=77, t1=492, rn=2.13, b1=6.82),
}

PROTEIN_KINETICS = {
    3: KineticParameters(k2=0.201, k1=0.000913, t2=378, t1=1277, rn=1.79, b1=17.3),
    5: KineticParameters(k2=0.073, k1=0.000706, t2=630, t1=1718, rn=2.04, b1=25.7),
    7: KineticParameters(k2=0.030, k1=0.000580, t2=1040, t1=1881, rn=2.11, b1=27.4),
}

BETA_RANGE = (1.15, 2.4)

GAMMA_CORRECTION = -0.05

LATENT_PERIOD_RANGE = (10, 25)

T_MAX_RANGE = (15, 60)

SIGNAL_NOISE_STD = 0.02

def get_kinetics_for_conditions(temperature: float, protein_pct: float) -> KineticParameters:
    temps = sorted(TEMPERATURE_KINETICS.keys())
    proteins = sorted(PROTEIN_KINETICS.keys())

    temp_k = TEMPERATURE_KINETICS[temps[0]]
    for t in temps:
        if temperature <= t:
            temp_k = TEMPERATURE_KINETICS[t]
            break

    prot_k = PROTEIN_KINETICS[proteins[0]]
    for p in proteins:
        if protein_pct <= p:
            prot_k = PROTEIN_KINETICS[p]
            break

    avg_k = KineticParameters(
        k2=(temp_k.k2 + prot_k.k2) / 2,
        k1=(temp_k.k1 + prot_k.k1) / 2,
        t2=(temp_k.t2 + prot_k.t2) / 2,
        t1=(temp_k.t1 + prot_k.t1) / 2,
        rn=(temp_k.rn + prot_k.rn) / 2,
        b1=(temp_k.b1 + prot_k.b1) / 2,
    )
    return avg_k

def estimate_t_max(temperature: float, enzyme_concentration: float = 1.0) -> float:
    base_tmax = 30.0
    temp_factor = np.exp(-0.07 * (temperature - 30))
    enzyme_factor = 1.0 / enzyme_concentration
    return base_tmax * temp_factor * enzyme_factor