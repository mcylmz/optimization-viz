"""Rosenbrock function — a classic narrow-valley optimization benchmark."""

from typing import Tuple

import numpy as np

from .base import BenchmarkFunction


class Rosenbrock(BenchmarkFunction):
    """Rosenbrock's banana function: f(x,y) = (a - x)^2 + b*(y - x^2)^2.

    Default parameters: a=1, b=100.
    Global minimum: f(1, 1) = 0.
    """

    def __init__(self, a: float = 1.0, b: float = 100.0):
        self.a = a
        self.b = b

    @property
    def name(self) -> str:
        return "Rosenbrock"

    @property
    def bounds(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        return ((-2.0, 2.0), (-1.0, 3.0))

    @property
    def global_minimum(self) -> Tuple[np.ndarray, float]:
        return np.array([self.a, self.a**2]), 0.0

    def evaluate(self, x: np.ndarray) -> float:
        return (self.a - x[0]) ** 2 + self.b * (x[1] - x[0] ** 2) ** 2

    def gradient(self, x: np.ndarray) -> np.ndarray:
        dx = -2 * (self.a - x[0]) + self.b * 2 * (x[1] - x[0] ** 2) * (-2 * x[0])
        dy = self.b * 2 * (x[1] - x[0] ** 2)
        return np.array([dx, dy])
