"""Simulated Annealing optimizer."""

from typing import Generator

import numpy as np

from src.functions.base import BenchmarkFunction

from .base import Optimizer, StepResult


class SimulatedAnnealing(Optimizer):
    """Simulated Annealing with exponential cooling schedule.

    At each step a random neighbour is proposed.  If it improves the
    objective it is always accepted; otherwise it is accepted with
    probability exp(-delta / T), where T decays exponentially.
    """

    def __init__(
        self,
        func: BenchmarkFunction,
        x0: np.ndarray,
        temp: float = 10.0,
        cooling_rate: float = 0.95,
        step_size: float = 0.5,
        max_iter: int = 200,
        seed: int | None = None,
    ):
        super().__init__(func, x0, max_iter)
        self.temp = temp
        self.cooling_rate = cooling_rate
        self.step_size = step_size
        self.rng = np.random.default_rng(seed)

    @property
    def name(self) -> str:
        return "Simulated Annealing"

    def step(self) -> Generator[StepResult, None, None]:
        x = self.x0.copy()
        val = self.func.evaluate(x)
        best_x = x.copy()
        best_val = val
        T = self.temp

        for i in range(self.max_iter):
            yield StepResult(
                iteration=i,
                position=x.copy(),
                value=val,
                metadata={
                    "temperature": T,
                    "best_value": best_val,
                },
            )

            # Propose a neighbour
            candidate = x + self.rng.normal(0, self.step_size, size=x.shape)

            # Clip to bounds
            (x_min, x_max), (y_min, y_max) = self.func.bounds
            candidate[0] = np.clip(candidate[0], x_min, x_max)
            candidate[1] = np.clip(candidate[1], y_min, y_max)

            candidate_val = self.func.evaluate(candidate)
            delta = candidate_val - val

            # Accept or reject
            if delta < 0 or self.rng.random() < np.exp(-delta / max(T, 1e-12)):
                x = candidate
                val = candidate_val
                if val < best_val:
                    best_val = val
                    best_x = x.copy()

            T *= self.cooling_rate
