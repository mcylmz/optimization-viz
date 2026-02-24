"""Tests for optimization algorithms."""

import numpy as np
import pytest

from src.algorithms import Adam, GradientDescent, MomentumGD, ParticleSwarm, SimulatedAnnealing
from src.algorithms.base import Optimizer, OptimizationResult, StepResult
from src.functions import Himmelblau, Rosenbrock


@pytest.fixture
def rosenbrock():
    return Rosenbrock()


@pytest.fixture
def himmelblau():
    return Himmelblau()


@pytest.fixture
def x0():
    return np.array([-1.0, 1.0])


class TestStepResult:
    def test_fields(self):
        sr = StepResult(iteration=0, position=np.array([1.0, 2.0]), value=3.0)
        assert sr.iteration == 0
        assert sr.value == 3.0
        assert sr.metadata == {}


class TestOptimizationResult:
    def test_positions_and_values(self):
        steps = [
            StepResult(0, np.array([1.0, 2.0]), 10.0),
            StepResult(1, np.array([0.5, 1.0]), 5.0),
            StepResult(2, np.array([0.1, 0.1]), 1.0),
        ]
        result = OptimizationResult(trajectory=steps)
        assert result.positions.shape == (3, 2)
        assert result.values.shape == (3,)
        assert result.best_step.value == 1.0


class TestGradientDescent:
    def test_yields_correct_count(self, rosenbrock, x0):
        opt = GradientDescent(rosenbrock, x0, lr=0.001, max_iter=50)
        result = opt.run()
        assert len(result.trajectory) == 50

    def test_decreasing_values(self, rosenbrock, x0):
        opt = GradientDescent(rosenbrock, x0, lr=0.001, max_iter=100)
        result = opt.run()
        vals = result.values
        # Values should generally decrease (allow some noise in first steps)
        assert vals[-1] < vals[0]

    def test_name(self, rosenbrock, x0):
        opt = GradientDescent(rosenbrock, x0, lr=0.01)
        assert "GD" in opt.name


class TestMomentumGD:
    def test_yields_correct_count(self, rosenbrock, x0):
        opt = MomentumGD(rosenbrock, x0, lr=0.001, momentum=0.9, max_iter=50)
        result = opt.run()
        assert len(result.trajectory) == 50

    def test_converges_faster_than_gd(self, rosenbrock, x0):
        gd = GradientDescent(rosenbrock, x0, lr=0.001, max_iter=200)
        mom = MomentumGD(rosenbrock, x0, lr=0.001, momentum=0.9, max_iter=200)
        gd_result = gd.run()
        mom_result = mom.run()
        # Momentum should reach a lower value
        assert mom_result.best_step.value <= gd_result.best_step.value


class TestAdam:
    def test_yields_correct_count(self, rosenbrock, x0):
        opt = Adam(rosenbrock, x0, lr=0.05, max_iter=50)
        result = opt.run()
        assert len(result.trajectory) == 50

    def test_converges_near_minimum(self, rosenbrock):
        x0 = np.array([-0.5, 0.5])
        opt = Adam(rosenbrock, x0, lr=0.01, max_iter=500)
        result = opt.run()
        assert result.best_step.value < 1.0


class TestSimulatedAnnealing:
    def test_yields_correct_count(self, rosenbrock, x0):
        opt = SimulatedAnnealing(rosenbrock, x0, max_iter=50, seed=42)
        result = opt.run()
        assert len(result.trajectory) == 50

    def test_temperature_decreases(self, rosenbrock, x0):
        opt = SimulatedAnnealing(rosenbrock, x0, temp=10.0, cooling_rate=0.9,
                                  max_iter=20, seed=42)
        result = opt.run()
        temps = [s.metadata["temperature"] for s in result.trajectory]
        assert temps[-1] < temps[0]

    def test_respects_bounds(self, rosenbrock, x0):
        opt = SimulatedAnnealing(rosenbrock, x0, step_size=5.0, max_iter=100, seed=42)
        result = opt.run()
        (x_lo, x_hi), (y_lo, y_hi) = rosenbrock.bounds
        for step in result.trajectory:
            assert x_lo <= step.position[0] <= x_hi
            assert y_lo <= step.position[1] <= y_hi


class TestParticleSwarm:
    def test_yields_correct_count(self, rosenbrock, x0):
        opt = ParticleSwarm(rosenbrock, x0, n_particles=10, max_iter=50, seed=42)
        result = opt.run()
        assert len(result.trajectory) == 50

    def test_has_swarm_metadata(self, rosenbrock, x0):
        opt = ParticleSwarm(rosenbrock, x0, n_particles=10, max_iter=5, seed=42)
        result = opt.run()
        assert "swarm_positions" in result.trajectory[0].metadata
        assert result.trajectory[0].metadata["swarm_positions"].shape == (10, 2)

    def test_improves_over_iterations(self, rosenbrock, x0):
        opt = ParticleSwarm(rosenbrock, x0, n_particles=20, max_iter=100, seed=42)
        result = opt.run()
        assert result.values[-1] <= result.values[0]


class TestAllAlgorithmsOnHimmelblau:
    """Integration test: every algorithm should get close to a Himmelblau minimum."""

    @pytest.mark.parametrize("cls,kwargs", [
        (GradientDescent, {"lr": 0.01}),
        (MomentumGD, {"lr": 0.01, "momentum": 0.9}),
        (Adam, {"lr": 0.1}),
        (SimulatedAnnealing, {"temp": 10.0, "cooling_rate": 0.97, "seed": 42}),
        (ParticleSwarm, {"n_particles": 30, "seed": 42}),
    ])
    def test_finds_near_minimum(self, himmelblau, cls, kwargs):
        x0 = np.array([0.0, 0.0])
        opt = cls(himmelblau, x0, max_iter=500, **kwargs)
        result = opt.run()
        # Should get reasonably close (within 1.0) to one of the global minima
        assert result.best_step.value < 1.0
