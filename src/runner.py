"""Runner: orchestrates algorithm + function + visualizer."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Type

import numpy as np

from src.algorithms.base import Optimizer, OptimizationResult
from src.functions.base import BenchmarkFunction
from src.visualizer.combined_view import CombinedView
from src.visualizer.contour_animator import ContourAnimator
from src.visualizer.convergence_plot import ConvergencePlot
from src.visualizer.surface_animator import SurfaceAnimator


class Runner:
    """High-level API for running optimizers and producing visualizations.

    Usage::

        runner = Runner(func=Rosenbrock(), x0=[-1.5, 1.5])
        runner.add("GD", GradientDescent, lr=0.001)
        runner.add("Adam", Adam, lr=0.05)
        runner.run()
        runner.animate_contour(save_path="contour.gif")
        runner.animate_surface(save_path="surface.gif")
        runner.plot_convergence(save_path="convergence.png")
        runner.animate_combined(save_path="combined.gif")
    """

    def __init__(self, func: BenchmarkFunction, x0: Sequence[float], max_iter: int = 200):
        self.func = func
        self.x0 = np.array(x0, dtype=float)
        self.max_iter = max_iter

        self._optimizer_configs: list[tuple[str, Type[Optimizer], dict]] = []
        self._results: dict[str, OptimizationResult] = {}

    def add(self, name: str | None, optimizer_cls: Type[Optimizer], **kwargs) -> "Runner":
        """Register an optimizer to run.

        Args:
            name: Display name (if None, uses the optimizer's default name).
            optimizer_cls: The optimizer class.
            **kwargs: Extra keyword arguments forwarded to the constructor
                      (e.g. lr, momentum, temp, ...).

        Returns:
            self (for chaining).
        """
        self._optimizer_configs.append((name, optimizer_cls, kwargs))
        return self

    def run(self) -> dict[str, OptimizationResult]:
        """Execute all registered optimizers and collect results."""
        self._results.clear()
        for name, cls, kwargs in self._optimizer_configs:
            opt = cls(func=self.func, x0=self.x0, max_iter=self.max_iter, **kwargs)
            display_name = name if name else opt.name
            result = opt.run()
            self._results[display_name] = result
            best = result.best_step
            print(
                f"  {display_name:25s}  "
                f"best={best.value:12.6f}  "
                f"at ({best.position[0]:+.4f}, {best.position[1]:+.4f})  "
                f"iter={best.iteration}"
            )
        return self._results

    @property
    def results(self) -> dict[str, OptimizationResult]:
        return self._results

    # ------------------------------------------------------------------ #
    # Visualization shortcuts
    # ------------------------------------------------------------------ #

    def animate_contour(self, save_path: str | Path | None = None, **kwargs):
        """Create a 2D contour animation."""
        viz = ContourAnimator(self.func, self._results, **kwargs)
        return viz.animate(save_path=save_path)

    def plot_contour(self, save_path: str | Path | None = None, **kwargs):
        """Create a static 2D contour plot."""
        viz = ContourAnimator(self.func, self._results, **kwargs)
        return viz.plot_static(save_path=save_path)

    def animate_surface(self, save_path: str | Path | None = None, **kwargs):
        """Create a 3D surface animation."""
        viz = SurfaceAnimator(self.func, self._results, **kwargs)
        return viz.animate(save_path=save_path)

    def plot_surface(self, save_path: str | Path | None = None, **kwargs):
        """Create a static 3D surface plot."""
        viz = SurfaceAnimator(self.func, self._results, **kwargs)
        return viz.plot_static(save_path=save_path)

    def plot_convergence(self, save_path: str | Path | None = None, **kwargs):
        """Create a static convergence plot."""
        viz = ConvergencePlot(self.func, self._results, **kwargs)
        return viz.plot_static(save_path=save_path)

    def animate_convergence(self, save_path: str | Path | None = None, **kwargs):
        """Create an animated convergence plot."""
        viz = ConvergencePlot(self.func, self._results, **kwargs)
        return viz.animate(save_path=save_path)

    def animate_combined(self, save_path: str | Path | None = None, **kwargs):
        """Create the 3-panel combined animation."""
        viz = CombinedView(self.func, self._results, **kwargs)
        return viz.animate(save_path=save_path)

    def plot_combined(self, save_path: str | Path | None = None, **kwargs):
        """Create a static 3-panel combined view."""
        viz = CombinedView(self.func, self._results, **kwargs)
        return viz.plot_static(save_path=save_path)
