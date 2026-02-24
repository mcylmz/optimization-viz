"""Combined view: 2D contour + 3D surface + convergence in one figure."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.gridspec import GridSpec

from src.algorithms.base import OptimizationResult
from src.functions.base import BenchmarkFunction

_COLORS = ["#e63946", "#457b9d", "#2a9d8f", "#e9c46a", "#f4a261", "#264653"]


class CombinedView:
    """Side-by-side [2D contour | 3D surface | convergence] animation.

    All three panels animate in sync at the same iteration.
    """

    def __init__(
        self,
        func: BenchmarkFunction,
        results: dict[str, OptimizationResult],
        *,
        figsize: tuple[float, float] = (20, 6),
        colors: Sequence[str] | None = None,
        interval: int = 80,
        levels: int = 40,
        grid_n: int = 100,
        surface_alpha: float = 0.6,
        rotate: bool = True,
        elev: float = 35.0,
        azim_start: float = -60.0,
        azim_speed: float = 0.5,
        log_scale: bool = True,
    ):
        self.func = func
        self.results = results
        self.figsize = figsize
        self.colors = list(colors) if colors else _COLORS
        self.interval = interval
        self.levels = levels
        self.grid_n = grid_n
        self.surface_alpha = surface_alpha
        self.rotate = rotate
        self.elev = elev
        self.azim_start = azim_start
        self.azim_speed = azim_speed
        self.log_scale = log_scale

        self._max_frames = max(len(r.trajectory) for r in results.values())

    def animate(self, save_path: str | Path | None = None, dpi: int = 100):
        """Create the synchronized 3-panel animation."""
        X, Y, Z = self.func.evaluate_grid(nx=self.grid_n, ny=self.grid_n)
        Z_log = np.log1p(Z)
        gmin_pos, gmin_val = self.func.global_minimum

        fig = plt.figure(figsize=self.figsize)
        gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 1])
        fig.suptitle(f"{self.func.name} — Combined View", fontsize=14, fontweight="bold")

        # ---- Panel 1: 2D contour ----
        ax_contour = fig.add_subplot(gs[0, 0])
        ax_contour.contourf(X, Y, Z_log, levels=self.levels, cmap="viridis", alpha=0.85)
        ax_contour.contour(X, Y, Z_log, levels=self.levels, colors="k",
                           linewidths=0.3, alpha=0.4)
        ax_contour.plot(*gmin_pos, marker="*", color="gold", markersize=12,
                        zorder=10, markeredgecolor="k", markeredgewidth=0.5)
        ax_contour.set_xlabel("x")
        ax_contour.set_ylabel("y")
        ax_contour.set_title("2D Contour")

        # ---- Panel 2: 3D surface ----
        ax_surface = fig.add_subplot(gs[0, 1], projection="3d")
        ax_surface.plot_surface(
            X, Y, Z_log, cmap="viridis", alpha=self.surface_alpha,
            edgecolor="none", rstride=2, cstride=2,
        )
        ax_surface.scatter(
            *gmin_pos, np.log1p(gmin_val),
            marker="*", color="gold", s=120, zorder=10,
            edgecolors="k", linewidths=0.5,
        )
        ax_surface.view_init(elev=self.elev, azim=self.azim_start)
        ax_surface.set_xlabel("x")
        ax_surface.set_ylabel("y")
        ax_surface.set_zlabel("log(1+f)")
        ax_surface.set_title("3D Surface")

        # ---- Panel 3: convergence ----
        ax_conv = fig.add_subplot(gs[0, 2])
        ax_conv.axhline(gmin_val, color="gold", linestyle="--", linewidth=1, zorder=1)
        ax_conv.set_xlabel("Iteration")
        if self.log_scale:
            ax_conv.set_yscale("log")
            ax_conv.set_ylabel("f(x,y) [log]")
        else:
            ax_conv.set_ylabel("f(x,y)")
        ax_conv.set_title("Convergence")
        ax_conv.grid(True, alpha=0.3)

        # Axis limits for convergence
        all_vals = np.concatenate([r.values for r in self.results.values()])
        positive_vals = all_vals[all_vals > 0]
        if self.log_scale and len(positive_vals) > 0:
            ax_conv.set_ylim(max(positive_vals.min() * 0.5, 1e-12),
                             positive_vals.max() * 2)
        ax_conv.set_xlim(0, self._max_frames)

        # ---- Per-algorithm artists ----
        contour_lines = {}
        contour_dots = {}
        surface_lines = {}
        surface_dots = {}
        conv_lines = {}

        for idx, (alg_name, res) in enumerate(self.results.items()):
            c = self.colors[idx % len(self.colors)]

            # Contour artists
            pos0 = res.trajectory[0].position
            ax_contour.plot(pos0[0], pos0[1], "o", color="limegreen", markersize=6,
                            zorder=8, markeredgecolor="k", markeredgewidth=0.5)
            contour_lines[alg_name] = ax_contour.plot(
                [], [], "-", color=c, linewidth=1.5, alpha=0.8, label=alg_name, zorder=6,
            )[0]
            contour_dots[alg_name] = ax_contour.plot(
                [], [], "o", color=c, markersize=4, zorder=9,
                markeredgecolor="k", markeredgewidth=0.3,
            )[0]

            # Surface artists
            surface_lines[alg_name] = ax_surface.plot(
                [], [], [], "-", color=c, linewidth=2, alpha=0.9, label=alg_name, zorder=7,
            )[0]
            surface_dots[alg_name] = ax_surface.plot(
                [], [], [], "o", color=c, markersize=4, zorder=9,
                markeredgecolor="k", markeredgewidth=0.3,
            )[0]

            # Convergence artists
            conv_lines[alg_name] = ax_conv.plot(
                [], [], "-", color=c, linewidth=1.5, alpha=0.9, label=alg_name,
            )[0]

        ax_contour.legend(fontsize=7, loc="upper right")
        ax_conv.legend(fontsize=7)

        info_text = ax_contour.text(
            0.02, 0.02, "", transform=ax_contour.transAxes,
            fontsize=7, verticalalignment="bottom",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7),
        )

        fig.tight_layout(rect=[0, 0, 1, 0.95])

        def _update(frame: int):
            if self.rotate:
                ax_surface.view_init(
                    elev=self.elev,
                    azim=self.azim_start + frame * self.azim_speed,
                )

            info_parts = [f"iter {frame}"]
            for alg_name, res in self.results.items():
                traj = res.trajectory
                idx = min(frame, len(traj) - 1)
                positions = res.positions[: idx + 1]
                vals = res.values[: idx + 1]
                vals_log = np.log1p(vals)

                # Contour
                contour_lines[alg_name].set_data(positions[:, 0], positions[:, 1])
                contour_dots[alg_name].set_data(
                    [positions[idx, 0]], [positions[idx, 1]],
                )

                # Surface
                surface_lines[alg_name].set_data_3d(
                    positions[:, 0], positions[:, 1], vals_log,
                )
                surface_dots[alg_name].set_data_3d(
                    [positions[idx, 0]], [positions[idx, 1]], [vals_log[idx]],
                )

                # Convergence
                conv_lines[alg_name].set_data(range(len(vals)), vals)

                info_parts.append(f"{alg_name}: {traj[idx].value:.4f}")

            info_text.set_text("\n".join(info_parts))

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
            print(f"Saved combined animation to {save_path}")

        return anim

    def plot_static(self, save_path: str | Path | None = None, dpi: int = 150):
        """Render a static version of the 3-panel layout."""
        X, Y, Z = self.func.evaluate_grid(nx=self.grid_n, ny=self.grid_n)
        Z_log = np.log1p(Z)
        gmin_pos, gmin_val = self.func.global_minimum

        fig = plt.figure(figsize=self.figsize)
        gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 1])
        fig.suptitle(f"{self.func.name} — Combined View", fontsize=14, fontweight="bold")

        # Panel 1: contour
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.contourf(X, Y, Z_log, levels=self.levels, cmap="viridis", alpha=0.85)
        ax1.contour(X, Y, Z_log, levels=self.levels, colors="k", linewidths=0.3, alpha=0.4)
        ax1.plot(*gmin_pos, marker="*", color="gold", markersize=12,
                 zorder=10, markeredgecolor="k", markeredgewidth=0.5)

        # Panel 2: surface
        ax2 = fig.add_subplot(gs[0, 1], projection="3d")
        ax2.plot_surface(X, Y, Z_log, cmap="viridis", alpha=self.surface_alpha,
                         edgecolor="none", rstride=2, cstride=2)
        ax2.scatter(*gmin_pos, np.log1p(gmin_val), marker="*", color="gold",
                    s=120, zorder=10, edgecolors="k", linewidths=0.5)
        ax2.view_init(elev=self.elev, azim=self.azim_start)

        # Panel 3: convergence
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.axhline(gmin_val, color="gold", linestyle="--", linewidth=1, zorder=1)
        if self.log_scale:
            ax3.set_yscale("log")
        ax3.grid(True, alpha=0.3)

        for idx, (alg_name, res) in enumerate(self.results.items()):
            c = self.colors[idx % len(self.colors)]
            positions = res.positions
            vals = res.values
            vals_log = np.log1p(vals)

            ax1.plot(positions[:, 0], positions[:, 1], "-", color=c, linewidth=1.5,
                     alpha=0.8, label=alg_name, zorder=6)
            ax1.plot(positions[0, 0], positions[0, 1], "o", color="limegreen",
                     markersize=6, zorder=8, markeredgecolor="k", markeredgewidth=0.5)

            ax2.plot(positions[:, 0], positions[:, 1], vals_log, "-", color=c,
                     linewidth=2, alpha=0.9, label=alg_name, zorder=7)

            ax3.plot(range(len(vals)), vals, "-", color=c, linewidth=1.5,
                     alpha=0.9, label=alg_name)

        ax1.set_xlabel("x"); ax1.set_ylabel("y"); ax1.set_title("2D Contour")
        ax1.legend(fontsize=7, loc="upper right")
        ax2.set_xlabel("x"); ax2.set_ylabel("y"); ax2.set_zlabel("log(1+f)")
        ax2.set_title("3D Surface")
        ax3.set_xlabel("Iteration"); ax3.set_ylabel("f(x,y)"); ax3.set_title("Convergence")
        ax3.legend(fontsize=7)

        fig.tight_layout(rect=[0, 0, 1, 0.95])

        if save_path:
            fig.savefig(str(save_path), dpi=dpi, bbox_inches="tight")
            print(f"Saved combined plot to {save_path}")

        return fig
