"""Kinetic model for milk coagulation combining aggregation and curd firming reactions.
Based on Castillo et al. (2003) - second-order for aggregation, first-order for firming.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional
from scipy.optimize import curve_fit


@dataclass
class KineticModelResult:
    k2: float
    k1: float
    t2: float
    t1: float
    rn: float
    b1: float
    lb_predicted: np.ndarray
    residuals: np.ndarray
    sse: float


class KineticModel:
    def __init__(self, k2: float = 0.03, k1: float = 0.0005):
        self.k2 = k2
        self.k1 = k1
        self.t2 = 1.0 / k2 if k2 > 0 else float('inf')
        self.t1 = 1.0 / k1 if k1 > 0 else float('inf')

    @staticmethod
    def aggregation_term(t: np.ndarray, k2: float, t2: float) -> np.ndarray:
        return 1.0 - np.exp(-k2 * t)

    @staticmethod
    def firming_term(t: np.ndarray, k1: float, t1: float) -> np.ndarray:
        return 1.0 - np.exp(-k1 * t)

    def predict(
        self,
        time: np.ndarray,
        rn: float = 2.0,
        b1: float = 0.5
    ) -> np.ndarray:
        agg = self.aggregation_term(time, self.k2, self.t2)
        firm = self.firming_term(time, self.k1, self.t1)
        lb_ratio = 1.0 + (rn - 1.0) * b1 * agg + (rn - 1.0) * (1 - b1) * firm
        return lb_ratio

    def fit(
        self,
        time: np.ndarray,
        lb_ratio: np.ndarray,
        initial_guess: Optional[dict] = None
    ) -> KineticModelResult:
        if initial_guess is None:
            initial_guess = {'k2': 0.03, 'k1': 0.0005, 'rn': 2.0, 'b1': 0.5}

        def model_func(t, k2, k1, rn, b1):
            agg = 1.0 - np.exp(-k2 * t)
            firm = 1.0 - np.exp(-k1 * t)
            return 1.0 + (rn - 1.0) * b1 * agg + (rn - 1.0) * (1 - b1) * firm

        try:
            popt, _ = curve_fit(
                model_func,
                time,
                lb_ratio,
                p0=[initial_guess['k2'], initial_guess['k1'], initial_guess['rn'], initial_guess['b1']],
                maxfev=5000
            )
            k2_fit, k1_fit, rn_fit, b1_fit = popt
            self.k2 = k2_fit
            self.k1 = k1_fit
            self.t2 = 1.0 / k2_fit
            self.t1 = 1.0 / k1_fit
        except:
            k2_fit, k1_fit, rn_fit, b1_fit = initial_guess['k2'], initial_guess['k1'], initial_guess['rn'], initial_guess['b1']

        lb_predicted = model_func(time, k2_fit, k1_fit, rn_fit, b1_fit)
        residuals = lb_ratio - lb_predicted
        sse = np.sum(residuals ** 2)

        return KineticModelResult(
            k2=k2_fit,
            k1=k1_fit,
            t2=1.0 / k2_fit if k2_fit > 0 else float('inf'),
            t1=1.0 / k1_fit if k1_fit > 0 else float('inf'),
            rn=rn_fit,
            b1=b1_fit,
            lb_predicted=lb_predicted,
            residuals=residuals,
            sse=sse
        )


def create_kinetic_model_from_parameters(
    temperature: float,
    protein_pct: float
) -> KineticModel:
    from coalhada.config.parameters import get_kinetics_for_conditions
    k = get_kinetics_for_conditions(temperature, protein_pct)
    model = KineticModel(k2=k.k2, k1=k.k1)
    model.t2 = k.t2
    model.t1 = k.t1
    return model