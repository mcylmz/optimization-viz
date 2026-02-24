"""Rastrigin function — highly multimodal with many local minima."""

from typing import Tuple

import numpy as np

from .base import BenchmarkFunction


class Rastrigin(BenchmarkFunction):
    """Rastrigin function: f(x) = An + sum(x_i^2 - A*cos(2*pi*x_i)).

    For 2D: f(x,y) = 20 + x^2 - 10*cos(2*pi*x) + y^2 - 10*cos(2*pi*y).
    Global minimum: f(0, 0) = 0.
    """

    def __init__(self, A: float = 10.0):
        self.A = A

    @property
    def name(self) -> str:
        return "Rastrigin"

    @property
    def bounds(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        return ((-5.12, 5.12), (-5.12, 5.12))

    @property
    def global_minimum(self) -> Tuple[np.ndarray, float]:
        return np.array([0.0, 0.0]), 0.0

    def evaluate(self, x: np.ndarray) -> float:
        n = len(x)
        return self.A * n + np.sum(x**2 - self.A * np.cos(2 * np.pi * x))

    def gradient(self, x: np.ndarray) -> np.ndarray:
        return 2 * x + self.A * 2 * np.pi * np.sin(2 * np.pi * x)
