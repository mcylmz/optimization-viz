"""Abstract base class for 2D benchmark functions."""

from abc import ABC, abstractmethod
from typing import Tuple

import numpy as np


class BenchmarkFunction(ABC):
    """Base class for 2D optimization benchmark functions.

    Every benchmark function operates on 2D input (x, y) and provides
    an analytical gradient, known bounds, and a known global minimum.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name of the function."""

    @property
    @abstractmethod
    def bounds(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Search space bounds as ((x_min, x_max), (y_min, y_max))."""

    @property
    @abstractmethod
    def global_minimum(self) -> Tuple[np.ndarray, float]:
        """Known global minimum as (position, value).

        For functions with multiple global minima, return one representative.
        """

    @abstractmethod
    def evaluate(self, x: np.ndarray) -> float:
        """Evaluate the function at point x = [x0, x1].

        Args:
            x: 1D array of shape (2,).

        Returns:
            Scalar function value.
        """

    @abstractmethod
    def gradient(self, x: np.ndarray) -> np.ndarray:
        """Compute the analytical gradient at point x = [x0, x1].

        Args:
            x: 1D array of shape (2,).

        Returns:
            1D array of shape (2,) containing partial derivatives.
        """

    def evaluate_grid(self, nx: int = 200, ny: int = 200) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate the function on a meshgrid over the bounds.

        Args:
            nx: Number of grid points along x.
            ny: Number of grid points along y.

        Returns:
            (X, Y, Z) meshgrid arrays for contour/surface plotting.
        """
        (x_min, x_max), (y_min, y_max) = self.bounds
        x = np.linspace(x_min, x_max, nx)
        y = np.linspace(y_min, y_max, ny)
        X, Y = np.meshgrid(x, y)
        Z = np.zeros_like(X)
        for i in range(nx):
            for j in range(ny):
                Z[j, i] = self.evaluate(np.array([X[j, i], Y[j, i]]))
        return X, Y, Z

    def __repr__(self) -> str:
        pos, val = self.global_minimum
        return f"{self.name}(bounds={self.bounds}, min={val:.4f} at {pos})"
