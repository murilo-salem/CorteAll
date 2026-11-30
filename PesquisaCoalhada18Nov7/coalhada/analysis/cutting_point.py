"""Cutting point analysis for milk coagulation.
Estimates optimal cutting time based on LB ratio profile.
Based on Payne & Castillo (2007) equations.
"""

import numpy as np
from scipy.interpolate import UnivariateSpline
from dataclasses import dataclass
from typing import Optional, Tuple

from coalhada.models.derivatives import DerivativeAnalyzer, compute_derivatives_numerical
from coalhada.models.sigmoid import find_tmax, find_t2min2 as find_t2min2_sigmoid


@dataclass
class CuttingPointResult:
    t_max: float
    t_cut: float
    t_2min2: Optional[float]
    gelation_onset: Optional[float]
    beta: float
    lb_at_cut: float
    cutting_window: Tuple[float, float]


class CuttingPointAnalyzer:
    def __init__(self, smoothing: float = 0.5):
        self.smoothing = smoothing
        self.t_max: Optional[float] = None
        self.t_cut: Optional[float] = None
        self.t_2min2: Optional[float] = None
        self.gelation_onset: Optional[float] = None
        self.beta: float = 1.5
        self.derivative_analyzer: Optional[DerivativeAnalyzer] = None

    def analyze(
        self,
        time: np.ndarray,
        lb_ratio: np.ndarray,
        beta: float = 1.5,
        protein_correction: Optional[float] = None,
        gamma: float = -0.05
    ) -> CuttingPointResult:
        self.beta = beta
        self.t_max = find_tmax(time, lb_ratio, self.smoothing)

        self.derivative_analyzer = DerivativeAnalyzer(smoothing=self.smoothing)
        self.derivative_analyzer.fit(time, lb_ratio)

        self.t_2min2 = self.derivative_analyzer.find_t2min2()
        self.gelation_onset = self.derivative_analyzer.find_gelation_onset()

        if protein_correction is not None:
            t_cut = beta * self.t_max * (1 + gamma * protein_correction)
        else:
            t_cut = beta * self.t_max

        self.t_cut = t_cut

        lb_at_cut = np.interp(t_cut, time, lb_ratio)

        cutting_window = (
            t_cut * 0.9,
            t_cut * 1.1
        )

        return CuttingPointResult(
            t_max=self.t_max,
            t_cut=t_cut,
            t_2min2=self.t_2min2,
            gelation_onset=self.gelation_onset,
            beta=beta,
            lb_at_cut=lb_at_cut,
            cutting_window=cutting_window
        )

    def get_derivatives(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.derivative_analyzer is None:
            raise ValueError("Must call analyze() first")
        return (
            self.derivative_analyzer.first_derivative(),
            self.derivative_analyzer.second_derivative()
        )


def analyze_multiple_scenarios(
    scenarios_data: list,
    betas: Optional[dict] = None
) -> list:
    if betas is None:
        betas = {}

    results = []
    for data in scenarios_data:
        scenario = data['scenario']
        beta = betas.get(scenario.name, scenario.beta)
        analyzer = CuttingPointAnalyzer()
        result = analyzer.analyze(
            data['time'],
            data['lb_ratio'],
            beta=beta,
            protein_correction=scenario.protein_pct if scenario.protein_pct > 4 else None,
            gamma=scenario.gamma
        )
        result.scenario_name = scenario.name
        results.append(result)

    return results


def compare_with_kinetic(
    time: np.ndarray,
    lb_ratio: np.ndarray,
    kinetic_lb: np.ndarray,
    beta: float = 1.5
) -> dict:
    analyzer_sig = CuttingPointAnalyzer()
    result_sig = analyzer_sig.analyze(time, lb_ratio, beta=beta)

    time_kinetic = np.linspace(time.min(), time.max(), len(kinetic_lb))
    analyzer_kin = CuttingPointAnalyzer()
    result_kin = analyzer_kin.analyze(time_kinetic, kinetic_lb, beta=beta)

    return {
        'sigmoid_t_max': result_sig.t_max,
        'sigmoid_t_cut': result_sig.t_cut,
        'kinetic_t_max': result_kin.t_max,
        'kinetic_t_cut': result_kin.t_cut,
        'difference_t_max': abs(result_sig.t_max - result_kin.t_max),
        'difference_t_cut': abs(result_sig.t_cut - result_kin.t_cut)
    }