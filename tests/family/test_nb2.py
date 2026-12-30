"""NB2 weights and likelihood at the limits of floating-point precision."""

import math

import numpy as np
import pytest

from numpy.testing import assert_allclose

import jax
import jax.numpy as jnp

from glmax import NegativeBinomial
from glmax.family import _nb2


@pytest.mark.parametrize(("dtype", "eta"), [(jnp.float32, 50.0), (jnp.float64, 360.0)])
def test_nb2_log_weight_avoids_overflow(dtype, eta):
    family = NegativeBinomial()
    predictors = jnp.array([0.0, eta], dtype=dtype)
    alpha = dtype(0.1)
    _, _, weight = jax.jit(family.calc_weight)(predictors, aux=alpha)
    assert weight.dtype == dtype
    assert_allclose(weight, [1 / 1.1, 10.0], rtol=1e-6)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_nb2_poisson_limit_and_derivatives(dtype):
    family = NegativeBinomial()
    y = jnp.array([0, 1, 1, 10], dtype=dtype)
    eta = jnp.full_like(y, jnp.log(dtype(3)))

    def objective(alpha):
        return family.negloglikelihood(y, eta, aux=alpha).sum()

    def evaluate(alpha):
        return objective(alpha), jax.grad(objective)(alpha), jax.grad(jax.grad(objective))(alpha)

    values = jax.jit(jax.vmap(evaluate))(jnp.array([0, 1e-12, 1e-9], dtype=dtype))
    # First terms of the NLL at alpha=0 for these counts and a common mean of 3.
    poisson = 12 - 12 * math.log(3) + math.lgamma(11)
    for actual, expected in zip(values, (poisson, -27.0, 249.0), strict=True):
        assert_allclose(actual, expected, rtol=2e-6)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_nb2_contributions_match_integer_count_reference(dtype):
    # The log-Gamma ratio reduces to a finite sum for integer counts.
    y = np.array([0, 1, 2, 10, 100])
    mu = np.array([0.5, 0.25, 1.0, 4, 80])
    alphas = np.array([1e-9, 1e-5, 0.001, 0.01, 0.12499, 0.125, 0.12501, 0.8])
    expected = []
    for a in alphas:
        ratio = np.array([np.log1p(a * np.arange(k)).sum() for k in y])
        factorial = np.array([math.lgamma(k + 1) for k in y])
        expected.append(factorial - ratio - y * np.log(mu) + (y + 1 / a) * np.log1p(a * mu))

    def contributions(alpha):
        return NegativeBinomial().negloglikelihood(jnp.asarray(y), jnp.log(jnp.asarray(mu, dtype=dtype)), aux=alpha)

    actual = jax.jit(jax.vmap(contributions))(jnp.asarray(alphas, dtype=dtype))
    assert_allclose(actual, expected, rtol=5e-5 if dtype == jnp.float32 else 1e-11)


def test_nb2_poisson_limit_at_overflowing_log_mean():
    y = jnp.array([0.0, 1.0])
    eta = jnp.full_like(y, 800.0)
    nll = NegativeBinomial().negloglikelihood(y, eta, aux=0.0)
    _, _, weight = NegativeBinomial().calc_weight(eta, aux=0.0)
    assert jnp.all(jnp.isposinf(nll))
    assert jnp.all(jnp.isposinf(weight))


def test_nb2_zero_count_at_zero_mean():
    family = NegativeBinomial()
    y = jnp.zeros(1)
    assert_allclose(family.negloglikelihood(y, jnp.array([-jnp.inf]), aux=0.5), 0.0, atol=1e-14)


def test_nb2_log_weight_jvp_matches_variance_formula():
    family = NegativeBinomial()
    eta = jnp.array([-2.0, 0.0, 3.0])
    a = jnp.array(0.2)
    tangents = (jnp.ones_like(eta), jnp.array(-0.1))

    def weight(eta, alpha):
        return family.calc_weight(eta, disp=7.0, aux=alpha)[2]

    def reference(eta, alpha):
        mu = jnp.exp(eta)
        return mu**2 / (mu + alpha * mu**2)

    actual = jax.jvp(weight, (eta, a), tangents)
    expected = jax.jvp(reference, (eta, a), tangents)
    assert_allclose(actual, expected, rtol=1e-12)


@pytest.mark.parametrize(("eta", "alpha"), [(50.0, 0.0), (50.0, 0.1), (100.0, 0.1), (-50.0, 0.1)])
def test_nb2_extreme_log_weight_derivatives(eta, alpha):
    def weight(t):
        return NegativeBinomial().calc_weight(t, aux=jnp.float32(alpha))[2]

    t = jnp.float32(eta)
    derivative = math.exp(eta) / (1 + alpha * math.exp(eta)) ** 2
    _, tangent = jax.jvp(weight, (t,), (jnp.ones_like(t),))
    assert_allclose(tangent, derivative, rtol=1e-5, atol=1e-37)
    assert_allclose(jax.grad(weight)(t), derivative, rtol=1e-5, atol=1e-37)


@pytest.mark.parametrize(("dtype", "eta"), [(jnp.float32, 88.0), (jnp.float64, 709.0)])
def test_nb2_poisson_weight_preserves_finite_mean(dtype, eta):
    mu, _, weight = NegativeBinomial().calc_weight(jnp.array([eta], dtype=dtype), aux=dtype(0))
    assert jnp.all(jnp.isfinite(mu))
    assert_allclose(weight, mu)


@pytest.mark.parametrize("alpha", [0.0, 1e-8, 0.1, 1.0])
def test_nb2_large_count_float32_matches_double_precision(alpha):
    def nll(dtype):
        y = jnp.full(3, 1e8, dtype=dtype)
        eta = jnp.log(y) + jnp.array([0.0, -1.0, 2.0], dtype=dtype)
        return NegativeBinomial().negloglikelihood(y, eta, aux=dtype(alpha))

    assert_allclose(nll(jnp.float32), nll(jnp.float64), atol=2e-4, rtol=5e-6)


def test_nb2_small_mean_residual_derivative_at_positive_count():
    def residual(eta):
        return NegativeBinomial()._working_residual_and_weight(jnp.float32(10), eta, 1.0, jnp.float32(0.1))[0]

    # The gradient fits in float32, even though 10 / mu**2 overflows.
    assert_allclose(jax.grad(residual)(jnp.float32(-43.5)), -10 * math.exp(43.5), rtol=1e-6)


@pytest.mark.parametrize("alpha", [1e-9, 0.3, 3.0])
def test_nb2_dispersion_step_matches_log_coordinate_geometry(alpha):
    family = NegativeBinomial()
    y = jnp.array([0.0, 1.5, 10.0, 100.0])
    mu = jnp.array([0.1, 1.0, 10.0, 100.0])
    eta = jnp.log(mu)
    X = jnp.ones((y.size, 1))
    step = 0.1
    score, hess = family.log_alpha_score_and_hessian(X, y, eta, jnp.log(alpha))
    z = alpha * mu / (1 + alpha * mu)
    c = jnp.sum(z**3) / jnp.sum(z**2)
    curvature = hess - (1 - c) * score
    curvature = jnp.where(curvature > 0, curvature, 0.5 * jnp.sum(z**2))
    expected = alpha * (1 + jnp.expm1(-step * c * score / curvature) / c)
    _, actual = family.update_nuisance(X, y, eta, 1.0, step, aux=alpha)
    assert_allclose(actual, jnp.clip(expected, 1e-9, 1e9), rtol=1e-10)


def test_nb2_dispersion_can_leave_poisson_boundary_in_one_step():
    family = NegativeBinomial()
    y = jnp.array([0.0, 1.0, 1.0, 10.0])
    eta = jnp.full_like(y, jnp.log(3.0))
    _, alpha = family.update_nuisance(jnp.ones((4, 1)), y, eta, 1.0, 1.0, aux=1e-9)
    # At zero the NLL derivatives are -27 and 249. The connection
    # contributes 3 * (-27), and the retraction has a finite limit.
    expected = math.expm1(3 * 27 / (249 - 3 * 27)) / 3
    assert_allclose(alpha, expected, rtol=1e-7)


@pytest.mark.parametrize("use_x64", [True, False])
def test_nb2_backtracking_is_bounded_and_nonincreasing(use_x64):
    with jax.enable_x64(use_x64):
        family = NegativeBinomial()
        y = jnp.array([0.0, 0.5, 2.25, 100.0])
        eta = jnp.array([-20.0, -2.0, 2.0, 20.0])
        X = jnp.ones((4, 1))

        def update(alpha):
            _, new = family.update_nuisance(X, y, eta, 1.0, 1.0, aux=alpha)
            before = family.negloglikelihood(y, eta, aux=alpha).sum()
            after = family.negloglikelihood(y, eta, aux=new).sum()
            return new, before, after

        alphas = jnp.array([1e-9, 1e-4, 0.2, 10.0, 1e9])
        new, before, after = jax.jit(jax.vmap(update))(alphas)
        assert jnp.all((new >= 1e-9) & (new <= 1e9))
        assert jnp.all(after <= before * (1 + 16 * jnp.finfo(before.dtype).eps))


def test_nb2_metric_fallback_and_zero_step_derivatives():
    # With mu=2 and alpha=0.5, both q values are 1 and the metric is 1.
    log_mu = jnp.log(jnp.full(2, 2.0))
    direction, connection = _nb2.riemannian_direction(log_mu, 0.5, 2.0, -3.0)
    assert_allclose(direction, -2.0)
    assert_allclose(connection, 1.0)
    empty = _nb2.riemannian_direction(jnp.full(2, -jnp.inf), 0.5, 2.0, -3.0)
    assert_allclose(empty, (0.0, 0.0))

    def candidate(change):
        return _nb2.retract(jnp.array(0.5), change, connection)

    assert_allclose(jax.grad(candidate)(0.0), 1.0)
    assert_allclose(jax.grad(jax.grad(candidate))(0.0), connection)
