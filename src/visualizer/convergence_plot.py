"""Convergence plot: function value vs iteration."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

from src.algorithms.base import OptimizationResult
from src.functions.base import BenchmarkFunction

_COLORS = ["#e63946", "#457b9d", "#2a9d8f", "#e9c46a", "#f4a261", "#264653"]


class ConvergencePlot:
    """Line chart of function value (log scale) vs iteration."""

    def __init__(
        self,
        func: BenchmarkFunction,
        results: dict[str, OptimizationResult],
        *,
        figsize: tuple[float, float] = (8, 5),
        colors: Sequence[str] | None = None,
        interval: int = 80,
        log_scale: bool = True,
    ):
        self.func = func
        self.results = results
        self.figsize = figsize
        self.colors = list(colors) if colors else _COLORS
        self.interval = interval
        self.log_scale = log_scale

        self._max_frames = max(len(r.trajectory) for r in results.values())

    def plot_static(self, save_path: str | Path | None = None, dpi: int = 150):
        """Draw the full convergence curves as a static plot."""
        fig, ax = plt.subplots(figsize=self.figsize)

        for idx, (alg_name, res) in enumerate(self.results.items()):
            c = self.colors[idx % len(self.colors)]
            vals = res.values
            ax.plot(range(len(vals)), vals, "-", color=c, linewidth=1.5,
                    label=alg_name, alpha=0.9)

        # Global minimum reference line
        _, gmin_val = self.func.global_minimum
        ax.axhline(gmin_val, color="gold", linestyle="--", linewidth=1,
                    label=f"Global min = {gmin_val:.4f}", zorder=1)

        ax.set_xlabel("Iteration")
        ax.set_ylabel("f(x, y)")
        if self.log_scale:
            ax.set_yscale("log")
            ax.set_ylabel("f(x, y)  [log scale]")
        ax.set_title(f"{self.func.name} — Convergence")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        if save_path:
            fig.savefig(str(save_path), dpi=dpi, bbox_inches="tight")
            print(f"Saved convergence plot to {save_path}")

        return fig, ax

    def animate(self, save_path: str | Path | None = None, dpi: int = 100):
        """Create an animated convergence chart."""
        fig, ax = plt.subplots(figsize=self.figsize)

        _, gmin_val = self.func.global_minimum
        ax.axhline(gmin_val, color="gold", linestyle="--", linewidth=1,
                    label=f"Global min = {gmin_val:.4f}", zorder=1)

        ax.set_xlabel("Iteration")
        if self.log_scale:
            ax.set_yscale("log")
            ax.set_ylabel("f(x, y)  [log scale]")
        else:
            ax.set_ylabel("f(x, y)")
        ax.set_title(f"{self.func.name} — Convergence")

        # Compute axis limits from all data
        all_vals = np.concatenate([r.values for r in self.results.values()])
        positive_vals = all_vals[all_vals > 0]
        if self.log_scale and len(positive_vals) > 0:
            y_min = max(positive_vals.min() * 0.5, 1e-12)
            y_max = positive_vals.max() * 2
        else:
            y_min = all_vals.min() - 0.1 * abs(all_vals.min())
            y_max = all_vals.max() * 1.1
        ax.set_xlim(0, self._max_frames)
        ax.set_ylim(y_min, y_max)
        ax.grid(True, alpha=0.3)

        lines = {}
        for idx, (alg_name, res) in enumerate(self.results.items()):
            c = self.colors[idx % len(self.colors)]
            lines[alg_name] = ax.plot(
                [], [], "-", color=c, linewidth=1.5,
                label=alg_name, alpha=0.9,
            )[0]

        ax.legend(fontsize=8)

        def _update(frame: int):
            for alg_name, res in self.results.items():
                idx = min(frame + 1, len(res.trajectory))
                vals = res.values[:idx]
                lines[alg_name].set_data(range(len(vals)), vals)
            return list(lines.values())

        anim = FuncAnimation(
            fig, _update, frames=self._max_frames,
            interval=self.interval, blit=True,
        )

        if save_path:
            save_path = Path(save_path)
            if save_path.suffix == ".gif":
                anim.save(str(save_path), writer="pillow", dpi=dpi)
            else:
                anim.save(str(save_path), writer="ffmpeg", dpi=dpi)
            print(f"Saved convergence animation to {save_path}")

        return anim
