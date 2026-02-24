"""2D contour map animation of optimization trajectories."""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

from src.algorithms.base import OptimizationResult
from src.functions.base import BenchmarkFunction

# Default colour cycle for multiple algorithms
_COLORS = ["#e63946", "#457b9d", "#2a9d8f", "#e9c46a", "#f4a261", "#264653"]


class ContourAnimator:
    """Animate optimizer trajectories on a 2D filled-contour map."""

    def __init__(
        self,
        func: BenchmarkFunction,
        results: dict[str, OptimizationResult],
        *,
        levels: int = 40,
        figsize: tuple[float, float] = (8, 6),
        colors: Sequence[str] | None = None,
        interval: int = 80,
        trail_every: int = 1,
    ):
        self.func = func
        self.results = results
        self.levels = levels
        self.figsize = figsize
        self.colors = list(colors) if colors else _COLORS
        self.interval = interval
        self.trail_every = trail_every

        self._max_frames = max(len(r.trajectory) for r in results.values())

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _setup_figure(self):
        fig, ax = plt.subplots(figsize=self.figsize)

        X, Y, Z = self.func.evaluate_grid()
        Z_plot = np.log1p(Z)
        ax.contourf(X, Y, Z_plot, levels=self.levels, cmap="viridis", alpha=0.85)
        ax.contour(X, Y, Z_plot, levels=self.levels, colors="k", linewidths=0.3, alpha=0.4)

        # Global minimum marker
        gmin_pos, _ = self.func.global_minimum
        ax.plot(*gmin_pos, marker="*", color="gold", markersize=14, zorder=10,
                markeredgecolor="k", markeredgewidth=0.5, label="Global min")

        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(f"{self.func.name} — Optimization Paths")

        # Prepare per-algorithm artists
        lines = {}
        dots = {}
        starts = {}
        for idx, (alg_name, res) in enumerate(self.results.items()):
            c = self.colors[idx % len(self.colors)]
            pos0 = res.trajectory[0].position
            starts[alg_name] = ax.plot(
                pos0[0], pos0[1], "o", color="limegreen", markersize=7,
                zorder=8, markeredgecolor="k", markeredgewidth=0.5,
            )[0]
            lines[alg_name] = ax.plot([], [], "-", color=c, linewidth=1.5,
                                       alpha=0.8, label=alg_name, zorder=6)[0]
            dots[alg_name] = ax.plot([], [], "o", color=c, markersize=5,
                                      zorder=9, markeredgecolor="k", markeredgewidth=0.3)[0]

        ax.legend(loc="upper right", fontsize=8)
        info_text = ax.text(
            0.02, 0.02, "", transform=ax.transAxes,
            fontsize=8, verticalalignment="bottom",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7),
        )

        return fig, ax, lines, dots, info_text

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def animate(self, save_path: str | Path | None = None, dpi: int = 100):
        """Create and optionally save the animation.

        Returns the ``FuncAnimation`` object so callers can display it
        in a Jupyter notebook or call ``plt.show()``.
        """
        fig, ax, lines, dots, info_text = self._setup_figure()

        def _update(frame: int):
            artists = []
            info_parts: list[str] = [f"iter {frame}"]
            for alg_name, res in self.results.items():
                traj = res.trajectory
                idx = min(frame, len(traj) - 1)
                positions = res.positions[: idx + 1]
                lines[alg_name].set_data(positions[::self.trail_every, 0],
                                          positions[::self.trail_every, 1])
                dots[alg_name].set_data([positions[idx, 0]], [positions[idx, 1]])
                info_parts.append(f"{alg_name}: {traj[idx].value:.4f}")
                artists.extend([lines[alg_name], dots[alg_name]])
            info_text.set_text("\n".join(info_parts))
            artists.append(info_text)
            return artists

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
            print(f"Saved contour animation to {save_path}")

        return anim

    def plot_static(self, save_path: str | Path | None = None, dpi: int = 150):
        """Plot the full trajectories as a static image (no animation)."""
        fig, ax = plt.subplots(figsize=self.figsize)

        X, Y, Z = self.func.evaluate_grid()
        Z_plot = np.log1p(Z)
        ax.contourf(X, Y, Z_plot, levels=self.levels, cmap="viridis", alpha=0.85)
        ax.contour(X, Y, Z_plot, levels=self.levels, colors="k", linewidths=0.3, alpha=0.4)

        gmin_pos, _ = self.func.global_minimum
        ax.plot(*gmin_pos, marker="*", color="gold", markersize=14, zorder=10,
                markeredgecolor="k", markeredgewidth=0.5, label="Global min")

        for idx, (alg_name, res) in enumerate(self.results.items()):
            c = self.colors[idx % len(self.colors)]
            positions = res.positions
            ax.plot(positions[:, 0], positions[:, 1], "-", color=c,
                    linewidth=1.5, alpha=0.8, label=alg_name, zorder=6)
            ax.plot(positions[0, 0], positions[0, 1], "o", color="limegreen",
                    markersize=7, zorder=8, markeredgecolor="k", markeredgewidth=0.5)
            ax.plot(positions[-1, 0], positions[-1, 1], "s", color=c,
                    markersize=7, zorder=8, markeredgecolor="k", markeredgewidth=0.5)

        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(f"{self.func.name} — Optimization Paths")
        ax.legend(loc="upper right", fontsize=8)

        if save_path:
            fig.savefig(str(save_path), dpi=dpi, bbox_inches="tight")
            print(f"Saved contour plot to {save_path}")

        return fig, ax
