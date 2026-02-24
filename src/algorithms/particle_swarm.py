"""Particle Swarm Optimization (PSO)."""

from typing import Generator

import numpy as np

from src.functions.base import BenchmarkFunction

from .base import Optimizer, StepResult


class ParticleSwarm(Optimizer):
    """Particle Swarm Optimization.

    A swarm of particles explores the search space.  Each particle
    tracks its personal best and is attracted toward the global best
    found by the swarm.

    The ``step()`` generator yields the **global best** particle's
    state at each iteration.  Full swarm positions are available in
    the metadata for advanced visualizations.
    """

    def __init__(
        self,
        func: BenchmarkFunction,
        x0: np.ndarray,
        n_particles: int = 20,
        w: float = 0.7,
        c1: float = 1.5,
        c2: float = 1.5,
        max_iter: int = 200,
        seed: int | None = None,
    ):
        super().__init__(func, x0, max_iter)
        self.n_particles = n_particles
        self.w = w    # inertia weight
        self.c1 = c1  # cognitive coefficient
        self.c2 = c2  # social coefficient
        self.rng = np.random.default_rng(seed)

    @property
    def name(self) -> str:
        return "PSO"

    def step(self) -> Generator[StepResult, None, None]:
        (x_min, x_max), (y_min, y_max) = self.func.bounds
        low = np.array([x_min, y_min])
        high = np.array([x_max, y_max])

        # Initialise swarm: first particle at x0, rest random
        positions = self.rng.uniform(low, high, size=(self.n_particles, 2))
        positions[0] = self.x0.copy()
        velocities = self.rng.uniform(-1, 1, size=(self.n_particles, 2))

        # Personal bests
        p_best_pos = positions.copy()
        p_best_val = np.array([self.func.evaluate(p) for p in positions])

        # Global best
        g_best_idx = int(np.argmin(p_best_val))
        g_best_pos = p_best_pos[g_best_idx].copy()
        g_best_val = p_best_val[g_best_idx]

        for i in range(self.max_iter):
            yield StepResult(
                iteration=i,
                position=g_best_pos.copy(),
                value=float(g_best_val),
                metadata={
                    "swarm_positions": positions.copy(),
                    "swarm_best_idx": g_best_idx,
                },
            )

            r1 = self.rng.random(size=(self.n_particles, 2))
            r2 = self.rng.random(size=(self.n_particles, 2))

            velocities = (
                self.w * velocities
                + self.c1 * r1 * (p_best_pos - positions)
                + self.c2 * r2 * (g_best_pos - positions)
            )
            positions = positions + velocities

            # Clip to bounds
            positions[:, 0] = np.clip(positions[:, 0], x_min, x_max)
            positions[:, 1] = np.clip(positions[:, 1], y_min, y_max)

            # Evaluate and update bests
            for j in range(self.n_particles):
                val = self.func.evaluate(positions[j])
                if val < p_best_val[j]:
                    p_best_val[j] = val
                    p_best_pos[j] = positions[j].copy()
                    if val < g_best_val:
                        g_best_val = val
                        g_best_pos = positions[j].copy()
                        g_best_idx = j
