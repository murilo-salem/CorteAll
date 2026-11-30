"""Derivative analysis for LB ratio profile.
Calculates first and second derivatives to find t_max, t_2min2, and gelation onset.
"""

import numpy as np
from scipy.interpolate import UnivariateSpline, splrep, splev
from typing import Tuple, Optional


class DerivativeAnalyzer:
    def __init__(self, smoothing: float = 0.5):
        self.smoothing = smoothing
        self.spline: Optional[UnivariateSpline] = None
        self.time: Optional[np.ndarray] = None

    def fit(self, time: np.ndarray, lb_ratio: np.ndarray) -> 'DerivativeAnalyzer':
        self.time = time
        self.spline = UnivariateSpline(time, lb_ratio, s=self.smoothing)
        return self

    def first_derivative(self, time: Optional[np.ndarray] = None) -> np.ndarray:
        if self.spline is None:
            raise ValueError("Must call fit() first")
        t = time if time is not None else self.time
        return self.spline.derivative(1)(t)

    def second_derivative(self, time: Optional[np.ndarray] = None) -> np.ndarray:
        if self.spline is None:
            raise ValueError("Must call fit() first")
        t = time if time is not None else self.time
        return self.spline.derivative(2)(t)

    def find_tmax(self) -> float:
        d1 = self.first_derivative()
        idx = np.argmax(d1)
        return self.time[idx]

    def find_t2min2(self) -> Optional[float]:
        d2 = self.second_derivative()
        d2_smooth = UnivariateSpline(self.time, d2, s=self.smoothing)(self.time)
        sign_changes = np.diff(np.sign(d2_smooth))
        zero_crossings = np.where(sign_changes != 0)[0]
        if len(zero_crossings) >= 2:
            return self.time[zero_crossings[1] + 1]
        return None

    def find_gelation_onset(self, threshold: float = 0.025) -> Optional[float]:
        d1 = self.first_derivative()
        d1_norm = d1 / np.max(np.abs(d1))
        above_threshold = np.where(d1_norm > threshold)[0]
        if len(above_threshold) > 0:
            return self.time[above_threshold[0]]
        return None


def compute_derivatives_numerical(
    time: np.ndarray,
    lb_ratio: np.ndarray,
    smoothing: float = 0.5
) -> Tuple[np.ndarray, np.ndarray]:
    spline = UnivariateSpline(time, lb_ratio, s=smoothing)
    d1 = spline.derivative(1)(time)
    d2 = spline.derivative(2)(time)
    return d1, d2


def find_inflexion_point(time: np.ndarray, lb_ratio: np.ndarray, smoothing: float = 0.5) -> float:
    d1, d2 = compute_derivatives_numerical(time, lb_ratio, smoothing)
    sign_changes = np.diff(np.sign(d2_interp))
    crossings = np.where(sign_changes != 0)[0]
    if len(crossings) > 0:
        return time[crossings[0]]
    idx_max_d1 = np.argmax(d1)
    return time[idx_max_d1]