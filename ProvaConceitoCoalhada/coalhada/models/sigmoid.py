"""Sigmoid model for Light Backscatter ratio profile.
Based on Payne & Castillo (2007) - equations for LB ratio during milk coagulation.
"""

import numpy as np
from scipy.interpolate import UnivariateSpline
from typing import Optional, Tuple


class SigmoidModel:
    def __init__(
        self,
        lb_min: float = 1.0,
        lb_max: float = 1.5,
        t_mid: float = 30.0,
        steepness: float = 0.15,
        latent_period: float = 15.0
    ):
        self.lb_min = lb_min
        self.lb_max = lb_max
        self.t_mid = t_mid
        self.steepness = steepness
        self.latent_period = latent_period

    def __call__(self, t: np.ndarray) -> np.ndarray:
        t_adj = np.maximum(t - self.latent_period, 0)
        return self.lb_min + (self.lb_max - self.lb_min) / (1 + np.exp(-self.steepness * (t_adj - self.t_mid)))

    def derivative(self, t: np.ndarray) -> np.ndarray:
        t_adj = np.maximum(t - self.latent_period, 0)
        exp_term = np.exp(-self.steepness * (t_adj - self.t_mid))
        denom = (1 + exp_term) ** 2
        num = (self.lb_max - self.lb_min) * self.steepness * exp_term
        return np.where(t > self.latent_period, num / denom, 0)

    def second_derivative(self, t: np.ndarray) -> np.ndarray:
        t_adj = np.maximum(t - self.latent_period, 0)
        exp_term = np.exp(-self.steepness * (t_adj - self.t_mid))
        term1 = self.steepness * exp_term * (1 - exp_term)
        term2 = (1 + exp_term) ** 3
        base = (self.lb_max - self.lb_min) * (self.steepness ** 2)
        return np.where(t > self.latent_period, base * term1 / term2, 0)

    @classmethod
    def from_tmax(cls, t_max: float, lb_increase: float, latent_period: float = 15.0) -> 'SigmoidModel':
        lb_min = 1.0
        lb_max = lb_min * (1 + lb_increase)
        steepness = 0.12 + 0.003 * (50 - t_max)
        t_mid = t_max - 5
        return cls(lb_min=lb_min, lb_max=lb_max, t_mid=t_mid, steepness=steepness, latent_period=latent_period)


def find_tmax(time: np.ndarray, lb_ratio: np.ndarray, smoothing: float = 0.5) -> float:
    spline = UnivariateSpline(time, lb_ratio, s=smoothing)
    lb_smooth = spline(time)
    d1 = spline.derivative(1)(time)
    idx_max = np.argmax(d1)
    return time[idx_max]


def find_t2min2(time: np.ndarray, lb_ratio: np.ndarray, smoothing: float = 0.5) -> Optional[float]:
    spline = UnivariateSpline(time, lb_ratio, s=smoothing)
    d1 = spline.derivative(1)(time)
    d2 = spline.derivative(2)(time)
    d2_smooth = UnivariateSpline(time, d2, s=smoothing)(time)
    minima_mask = d2_smooth[:-1] < 0
    maxima_mask = d2_smooth[:-1] > 0
    crossing_points = np.where(minima_mask[:-1] & maxima_mask[1:])[0] + 1
    if len(crossing_points) >= 2:
        return time[crossing_points[1]]
    return None