"""Abstract base class for optimization algorithms."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Generator, List, Tuple

import numpy as np

from src.functions.base import BenchmarkFunction


@dataclass
class StepResult:
    """Result of a single optimization step."""

    iteration: int
    position: np.ndarray
    value: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class OptimizationResult:
    """Complete result of an optimization run."""

    trajectory: List[StepResult] = field(default_factory=list)

    @property
    def positions(self) -> np.ndarray:
        """All positions as (N, 2) array."""
        return np.array([s.position for s in self.trajectory])

    @property
    def values(self) -> np.ndarray:
        """All function values as (N,) array."""
        return np.array([s.value for s in self.trajectory])

    @property
    def best_step(self) -> StepResult:
        """Step with the lowest function value."""
        return min(self.trajectory, key=lambda s: s.value)


class Optimizer(ABC):
    """Base class for all optimization algorithms.

    Subclasses implement ``step()`` as a generator that yields
    ``StepResult`` at each iteration.  The ``run()`` method drives
    the generator and collects results.
    """

    def __init__(self, func: BenchmarkFunction, x0: np.ndarray, max_iter: int = 200):
        self.func = func
        self.x0 = np.array(x0, dtype=float)
        self.max_iter = max_iter

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name of the algorithm."""

    @abstractmethod
    def step(self) -> Generator[StepResult, None, None]:
        """Yield one ``StepResult`` per iteration."""

    def run(self) -> OptimizationResult:
        """Execute the full optimization and return the collected result."""
        result = OptimizationResult()
        for step_result in self.step():
            result.trajectory.append(step_result)
        return result
