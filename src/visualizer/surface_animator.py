"""3D surface plot animation of optimization trajectories."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

from src.algorithms.base import OptimizationResult
from src.functions.base import BenchmarkFunction

_COLORS = ["#e63946", "#457b9d", "#2a9d8f", "#e9c46a", "#f4a261", "#264653"]


class SurfaceAnimator:
    """Animate optimizer trajectories on a 3D surface plot."""

    def __init__(
        self,
        func: BenchmarkFunction,
        results: dict[str, OptimizationResult],
        *,
        grid_n: int = 100,
        figsize: tuple[float, float] = (9, 7),
        colors: Sequence[str] | None = None,
        interval: int = 80,
        rotate: bool = True,
        elev: float = 35.0,
        azim_start: float = -60.0,
        azim_speed: float = 0.5,
        surface_alpha: float = 0.6,
    ):
        self.func = func
        self.results = results
        self.grid_n = grid_n
        self.figsize = figsize
        self.colors = list(colors) if colors else _COLORS
        self.interval = interval
        self.rotate = rotate
        self.elev = elev
        self.azim_start = azim_start
        self.azim_speed = azim_speed
        self.surface_alpha = surface_alpha

        self._max_frames = max(len(r.trajectory) for r in results.values())

    def _build_surface_data(self):
        X, Y, Z = self.func.evaluate_grid(nx=self.grid_n, ny=self.grid_n)
        return X, Y, Z

    def animate(self, save_path: str | Path | None = None, dpi: int = 100):
        """Create and optionally save the 3D animation."""
        X, Y, Z = self._build_surface_data()
        Z_plot = np.log1p(Z)

        fig = plt.figure(figsize=self.figsize)
        ax = fig.add_subplot(111, projection="3d")

        ax.plot_surface(
            X, Y, Z_plot,
            cmap="viridis", alpha=self.surface_alpha,
            edgecolor="none", rstride=2, cstride=2,
        )
        ax.view_init(elev=self.elev, azim=self.azim_start)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("log(1 + f)")
        ax.set_title(f"{self.func.name} — 3D Surface")

        # Global minimum
        gmin_pos, gmin_val = self.func.global_minimum
        ax.scatter(
            *gmin_pos, np.log1p(gmin_val),
            marker="*", color="gold", s=150, zorder=10,
            edgecolors="k", linewidths=0.5, label="Global min",
        )

        # Per-algorithm line + dot artists
        trail_lines = {}
        head_dots = {}
        for idx, (alg_name, res) in enumerate(self.results.items()):
            c = self.colors[idx % len(self.colors)]
            trail_lines[alg_name] = ax.plot(
                [], [], [], "-", color=c, linewidth=2, alpha=0.9,
                label=alg_name, zorder=7,
            )[0]
            head_dots[alg_name] = ax.plot(
                [], [], [], "o", color=c, markersize=5,
                zorder=9, markeredgecolor="k", markeredgewidth=0.3,
            )[0]

        ax.legend(loc="upper left", fontsize=7)

        def _update(frame: int):
            if self.rotate:
                ax.view_init(elev=self.elev,
                             azim=self.azim_start + frame * self.azim_speed)
            for alg_name, res in self.results.items():
                traj = res.trajectory
                idx = min(frame, len(traj) - 1)
                positions = res.positions[: idx + 1]
                vals = np.log1p(res.values[: idx + 1])
                trail_lines[alg_name].set_data_3d(
                    positions[:, 0], positions[:, 1], vals,
                )
                head_dots[alg_name].set_data_3d(
                    [positions[idx, 0]], [positions[idx, 1]], [vals[idx]],
                )
            return list(trail_lines.values()) + list(head_dots.values())

        anim = FuncAnimation(
            fig, _update, frames=self._max_frames,
            interval=self.interval, blit=False,
        )

        if save_path:
            save_path = Path(save_path)
            if save_path.suffix == ".gif":
                anim.save(str(save_path), writer="pillow", dpi=dpi)
            else:
                anim.save(str(save_path), writer="ffmpeg", dpi=dpi)
            print(f"Saved 3D surface animation to {save_path}")

        return anim

    def plot_static(self, save_path: str | Path | None = None, dpi: int = 150):
        """Render the full trajectories on a static 3D surface."""
        X, Y, Z = self._build_surface_data()
        Z_plot = np.log1p(Z)

        fig = plt.figure(figsize=self.figsize)
        ax = fig.add_subplot(111, projection="3d")
        ax.plot_surface(
            X, Y, Z_plot, cmap="viridis", alpha=self.surface_alpha,
            edgecolor="none", rstride=2, cstride=2,
        )
        ax.view_init(elev=self.elev, azim=self.azim_start)

        gmin_pos, gmin_val = self.func.global_minimum
        ax.scatter(
            *gmin_pos, np.log1p(gmin_val),
            marker="*", color="gold", s=150, zorder=10,
            edgecolors="k", linewidths=0.5, label="Global min",
        )

        for idx, (alg_name, res) in enumerate(self.results.items()):
            c = self.colors[idx % len(self.colors)]
            positions = res.positions
            vals = np.log1p(res.values)
            ax.plot(
                positions[:, 0], positions[:, 1], vals,
                "-", color=c, linewidth=2, alpha=0.9, label=alg_name, zorder=7,
            )
            ax.scatter(
                positions[0, 0], positions[0, 1], vals[0],
                marker="o", color="limegreen", s=50, zorder=8,
                edgecolors="k", linewidths=0.5,
            )

        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("log(1 + f)")
        ax.set_title(f"{self.func.name} — 3D Surface")
        ax.legend(loc="upper left", fontsize=7)

        if save_path:
            fig.savefig(str(save_path), dpi=dpi, bbox_inches="tight")
            print(f"Saved 3D surface plot to {save_path}")

        return fig, ax
