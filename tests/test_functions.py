"""Tests for benchmark functions."""

import numpy as np
import pytest

from src.functions import Ackley, Himmelblau, Rastrigin, Rosenbrock
from src.functions.base import BenchmarkFunction

ALL_FUNCTIONS = [Rosenbrock(), Rastrigin(), Himmelblau(), Ackley()]


@pytest.mark.parametrize("func", ALL_FUNCTIONS, ids=lambda f: f.name)
class TestBenchmarkFunctionInterface:
    """Verify that every function satisfies the base-class contract."""

    def test_has_name(self, func: BenchmarkFunction):
        assert isinstance(func.name, str) and len(func.name) > 0

    def test_has_bounds(self, func: BenchmarkFunction):
        bounds = func.bounds
        assert len(bounds) == 2
        for lo, hi in bounds:
            assert lo < hi

    def test_global_minimum_value(self, func: BenchmarkFunction):
        pos, val = func.global_minimum
        actual = func.evaluate(pos)
        assert actual == pytest.approx(val, abs=1e-6)

    def test_evaluate_returns_scalar(self, func: BenchmarkFunction):
        x = np.array([0.0, 0.0])
        result = func.evaluate(x)
        assert np.isscalar(result) or (isinstance(result, np.ndarray) and result.ndim == 0)

    def test_gradient_shape(self, func: BenchmarkFunction):
        x = np.array([0.5, -0.5])
        grad = func.gradient(x)
        assert grad.shape == (2,)

    def test_gradient_numerical(self, func: BenchmarkFunction):
        """Check analytical gradient vs finite-difference approximation."""
        rng = np.random.default_rng(42)
        (x_lo, x_hi), (y_lo, y_hi) = func.bounds
        x = rng.uniform([x_lo, y_lo], [x_hi, y_hi])

        analytical = func.gradient(x)
        eps = 1e-5
        numerical = np.zeros(2)
        for i in range(2):
            x_plus = x.copy()
            x_minus = x.copy()
            x_plus[i] += eps
            x_minus[i] -= eps
            numerical[i] = (func.evaluate(x_plus) - func.evaluate(x_minus)) / (2 * eps)

        np.testing.assert_allclose(analytical, numerical, rtol=1e-3, atol=1e-5)

    def test_evaluate_grid(self, func: BenchmarkFunction):
        X, Y, Z = func.evaluate_grid(nx=10, ny=10)
        assert X.shape == (10, 10)
        assert Y.shape == (10, 10)
        assert Z.shape == (10, 10)
        assert np.all(np.isfinite(Z))


class TestRosenbrockSpecific:
    def test_default_params(self):
        f = Rosenbrock()
        assert f.a == 1.0
        assert f.b == 100.0

    def test_known_value(self):
        f = Rosenbrock()
        assert f.evaluate(np.array([0.0, 0.0])) == pytest.approx(1.0)


class TestRastriginSpecific:
    def test_origin_is_minimum(self):
        f = Rastrigin()
        assert f.evaluate(np.array([0.0, 0.0])) == pytest.approx(0.0)


class TestHimmelblauSpecific:
    def test_all_four_minima(self):
        f = Himmelblau()
        minima = [
            np.array([3.0, 2.0]),
            np.array([-2.805118, 3.131312]),
            np.array([-3.779310, -3.283186]),
            np.array([3.584428, -1.848126]),
        ]
        for m in minima:
            assert f.evaluate(m) == pytest.approx(0.0, abs=1e-3)


class TestAckleySpecific:
    def test_origin_is_minimum(self):
        f = Ackley()
        assert f.evaluate(np.array([0.0, 0.0])) == pytest.approx(0.0, abs=1e-10)
