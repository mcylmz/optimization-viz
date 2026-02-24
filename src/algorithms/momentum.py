"""Gradient descent with momentum."""

from typing import Generator

import numpy as np

from src.functions.base import BenchmarkFunction

from .base import Optimizer, StepResult


class MomentumGD(Optimizer):
    """Gradient descent with classical momentum.

    v_{t+1} = mu * v_t - lr * grad(f(x_t))
    x_{t+1} = x_t + v_{t+1}
    """

    def __init__(
        self,
        func: BenchmarkFunction,
        x0: np.ndarray,
        lr: float = 0.01,
        momentum: float = 0.9,
        max_iter: int = 200,
    ):
        super().__init__(func, x0, max_iter)
        self.lr = lr
        self.momentum = momentum

    @property
    def name(self) -> str:
        return f"Momentum (lr={self.lr}, mu={self.momentum})"

    def step(self) -> Generator[StepResult, None, None]:
        x = self.x0.copy()
        v = np.zeros_like(x)
        for i in range(self.max_iter):
            val = self.func.evaluate(x)
            grad = self.func.gradient(x)
            yield StepResult(
                iteration=i,
                position=x.copy(),
                value=val,
                metadata={
                    "gradient_norm": float(np.linalg.norm(grad)),
                    "velocity_norm": float(np.linalg.norm(v)),
                },
            )
            v = self.momentum * v - self.lr * grad
            x = x + v
