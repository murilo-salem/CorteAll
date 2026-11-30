"""Synthetic data generator for milk coagulation LB profiles.
Based on literary parameters from Payne & Castillo (2007).
"""

import numpy as np
from typing import Tuple, List
from dataclasses import dataclass
import pandas as pd

from coalhada.models.sigmoid import SigmoidModel
from coalhada.models.kinetic import KineticModel, create_kinetic_model_from_parameters
from coalhada.config.parameters import (
    LB_INCREASE,
    MilkType,
    estimate_t_max,
    SIGNAL_NOISE_STD,
    LATENT_PERIOD_RANGE
)


@dataclass
class CoagulationScenario:
    name: str
    milk_type: str
    temperature: float
    protein_pct: float
    enzyme_concentration: float
    beta: float
    gamma: float


class SyntheticDataGenerator:
    def __init__(
        self,
        time_range: Tuple[float, float] = (0, 90),
        num_points: int = 900,
        noise_std: float = SIGNAL_NOISE_STD
    ):
        self.time_range = time_range
        self.num_points = num_points
        self.noise_std = noise_std

    def generate(
        self,
        scenario: CoagulationScenario,
        include_kinetics: bool = False
    ) -> dict:
        time = np.linspace(self.time_range[0], self.time_range[1], self.num_points)

        lb_increase = LB_INCREASE.get(scenario.milk_type, 0.5)
        t_max = estimate_t_max(scenario.temperature, scenario.enzyme_concentration)

        latent = np.random.uniform(*LATENT_PERIOD_RANGE)
        sigmoid = SigmoidModel.from_tmax(t_max, lb_increase, latent_period=latent)
        lb_base = sigmoid(time)

        noise = np.random.normal(0, self.noise_std, len(time))
        lb_ratio = lb_base + noise
        lb_ratio = np.clip(lb_ratio, 0.5, 3.0)

        result = {
            'time': time,
            'lb_ratio': lb_ratio,
            'lb_base': lb_base,
            't_max': t_max,
            'latent_period': latent,
            'scenario': scenario
        }

        if include_kinetics:
            kinetic_model = create_kinetic_model_from_parameters(
                scenario.temperature,
                scenario.protein_pct
            )
            lb_kinetic = kinetic_model.predict(time, rn=1 + lb_increase, b1=0.5)
            result['lb_kinetic'] = lb_kinetic
            result['kinetic_model'] = kinetic_model

        return result

    def generate_dataset(
        self,
        scenarios: List[CoagulationScenario]
    ) -> List[dict]:
        return [self.generate(s, include_kinetics=True) for s in scenarios]


def create_default_scenarios() -> List[CoagulationScenario]:
    return [
        CoagulationScenario(
            name="Leite de Cabra 30°C",
            milk_type=MilkType.GOAT,
            temperature=30.0,
            protein_pct=3.5,
            enzyme_concentration=1.0,
            beta=1.5,
            gamma=-0.05
        ),
        CoagulationScenario(
            name="Leite de Vaca Desnatado 35°C",
            milk_type=MilkType.COW_SKIM,
            temperature=35.0,
            protein_pct=3.2,
            enzyme_concentration=1.0,
            beta=1.8,
            gamma=-0.04
        ),
        CoagulationScenario(
            name="Coalho (Queijo Cottage) 40°C",
            milk_type=MilkType.COTTAGE_CHEESE,
            temperature=40.0,
            protein_pct=4.0,
            enzyme_concentration=0.8,
            beta=2.0,
            gamma=-0.03
        ),
        CoagulationScenario(
            name="Leite de Cabra 35°C Alta Proteína",
            milk_type=MilkType.GOAT,
            temperature=35.0,
            protein_pct=6.0,
            enzyme_concentration=1.0,
            beta=1.3,
            gamma=-0.06
        ),
        CoagulationScenario(
            name="Leite de Vaca 25°C Baixa Temperatura",
            milk_type=MilkType.COW_SKIM,
            temperature=25.0,
            protein_pct=3.5,
            enzyme_concentration=1.0,
            beta=2.2,
            gamma=-0.04
        ),
    ]


def scenarios_to_dataframe(scenarios: List[CoagulationScenario]) -> pd.DataFrame:
    data = []
    for s in scenarios:
        data.append({
            'name': s.name,
            'milk_type': s.milk_type,
            'temperature': s.temperature,
            'protein_pct': s.protein_pct,
            'enzyme_concentration': s.enzyme_concentration,
            'beta': s.beta,
            'gamma': s.gamma
        })
    return pd.DataFrame(data)