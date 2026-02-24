"""Adam optimizer."""

from typing import Generator

import numpy as np

from src.functions.base import BenchmarkFunction

from .base import Optimizer, StepResult


class Adam(Optimizer):
    """Adam (Adaptive Moment Estimation) optimizer.

    Maintains exponential moving averages of the gradient (m) and
    squared gradient (v), with bias correction.
    """

    def __init__(
        self,
        func: BenchmarkFunction,
        x0: np.ndarray,
        lr: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        max_iter: int = 200,
    ):
        super().__init__(func, x0, max_iter)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps

    @property
    def name(self) -> str:
        return f"Adam (lr={self.lr})"

    def step(self) -> Generator[StepResult, None, None]:
        x = self.x0.copy()
        m = np.zeros_like(x)
        v = np.zeros_like(x)

        for i in range(self.max_iter):
            val = self.func.evaluate(x)
            grad = self.func.gradient(x)

            yield StepResult(
                iteration=i,
                position=x.copy(),
                value=val,
                metadata={"gradient_norm": float(np.linalg.norm(grad))},
            )

            m = self.beta1 * m + (1 - self.beta1) * grad
            v = self.beta2 * v + (1 - self.beta2) * grad**2

            m_hat = m / (1 - self.beta1 ** (i + 1))
            v_hat = v / (1 - self.beta2 ** (i + 1))

            x = x - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
