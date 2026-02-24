"""Himmelblau's function — four identical local (and global) minima."""

from typing import Tuple

import numpy as np

from .base import BenchmarkFunction


class Himmelblau(BenchmarkFunction):
    """Himmelblau's function: f(x,y) = (x^2 + y - 11)^2 + (x + y^2 - 7)^2.

    Has four global minima, all with f = 0:
        (3.0, 2.0), (-2.8051, 3.1313), (-3.7793, -3.2832), (3.5844, -1.8481)
    """

    @property
    def name(self) -> str:
        return "Himmelblau"

    @property
    def bounds(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        return ((-5.0, 5.0), (-5.0, 5.0))

    @property
    def global_minimum(self) -> Tuple[np.ndarray, float]:
        return np.array([3.0, 2.0]), 0.0

    def evaluate(self, x: np.ndarray) -> float:
        return (x[0] ** 2 + x[1] - 11) ** 2 + (x[0] + x[1] ** 2 - 7) ** 2

    def gradient(self, x: np.ndarray) -> np.ndarray:
        dx = 4 * x[0] * (x[0] ** 2 + x[1] - 11) + 2 * (x[0] + x[1] ** 2 - 7)
        dy = 2 * (x[0] ** 2 + x[1] - 11) + 4 * x[1] * (x[0] + x[1] ** 2 - 7)
        return np.array([dx, dy])
