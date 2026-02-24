"""Vanilla gradient descent optimizer."""

from typing import Generator

import numpy as np

from src.functions.base import BenchmarkFunction

from .base import Optimizer, StepResult


class GradientDescent(Optimizer):
    """Standard gradient descent with a fixed learning rate.

    x_{t+1} = x_t - lr * grad(f(x_t))
    """

    def __init__(
        self,
        func: BenchmarkFunction,
        x0: np.ndarray,
        lr: float = 0.01,
        max_iter: int = 200,
    ):
        super().__init__(func, x0, max_iter)
        self.lr = lr

    @property
    def name(self) -> str:
        return f"GD (lr={self.lr})"

    def step(self) -> Generator[StepResult, None, None]:
        x = self.x0.copy()
        for i in range(self.max_iter):
            val = self.func.evaluate(x)
            grad = self.func.gradient(x)
            yield StepResult(
                iteration=i,
                position=x.copy(),
                value=val,
                metadata={"gradient_norm": float(np.linalg.norm(grad))},
            )
            x = x - self.lr * grad
