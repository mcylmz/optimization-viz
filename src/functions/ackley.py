"""Ackley function — nearly flat outer region with a deep central hole."""

from typing import Tuple

import numpy as np

from .base import BenchmarkFunction


class Ackley(BenchmarkFunction):
    """Ackley function with parameters a=20, b=0.2, c=2*pi.

    f(x,y) = -a*exp(-b*sqrt(0.5*(x^2+y^2))) - exp(0.5*(cos(cx)+cos(cy))) + a + e
    Global minimum: f(0, 0) = 0.
    """

    def __init__(self, a: float = 20.0, b: float = 0.2, c: float = 2 * np.pi):
        self.a = a
        self.b = b
        self.c = c

    @property
    def name(self) -> str:
        return "Ackley"

    @property
    def bounds(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        return ((-5.0, 5.0), (-5.0, 5.0))

    @property
    def global_minimum(self) -> Tuple[np.ndarray, float]:
        return np.array([0.0, 0.0]), 0.0

    def evaluate(self, x: np.ndarray) -> float:
        sum_sq = x[0] ** 2 + x[1] ** 2
        sum_cos = np.cos(self.c * x[0]) + np.cos(self.c * x[1])
        term1 = -self.a * np.exp(-self.b * np.sqrt(0.5 * sum_sq))
        term2 = -np.exp(0.5 * sum_cos)
        return term1 + term2 + self.a + np.e

    def gradient(self, x: np.ndarray) -> np.ndarray:
        sum_sq = x[0] ** 2 + x[1] ** 2
        sqrt_half_sq = np.sqrt(0.5 * sum_sq)

        # Avoid division by zero at the origin
        if sqrt_half_sq < 1e-12:
            d_term1 = np.zeros(2)
        else:
            exp1 = np.exp(-self.b * sqrt_half_sq)
            d_term1 = -self.a * exp1 * (-self.b) * (0.5 / sqrt_half_sq) * x
        # d/dx_i of -exp(0.5*(cos(c*x0)+cos(c*x1)))
        sum_cos = np.cos(self.c * x[0]) + np.cos(self.c * x[1])
        exp2 = np.exp(0.5 * sum_cos)
        d_cos = np.array([
            -self.c * np.sin(self.c * x[0]),
            -self.c * np.sin(self.c * x[1]),
        ])
        d_term2 = -exp2 * 0.5 * d_cos

        return d_term1 + d_term2
