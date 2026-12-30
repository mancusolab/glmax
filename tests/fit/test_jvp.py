# pattern: Imperative Shell

import pytest

import jax
import jax.numpy as jnp

import glmax

from glmax.family import Binomial, Gamma, Gaussian, Poisson


def test_fit_jvp_gaussian_beta_tangent_matches_analytical():
    # For Gaussian/identity, beta = (X^T X)^{-1} X^T y,
    # so dbeta/dy in direction dy = (X^T X)^{-1} X^T dy.
    family = Gaussian()
    X = jnp.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
    y = jnp.array([1.0, 2.0, 3.0, 4.0])
    dy = jnp.array([1.0, 0.0, 0.0, 0.0])
    dX = jnp.zeros_like(X)

    _, dbeta = jax.jvp(
        lambda X_, y_: glmax.fit(family, X_, y_).params.beta,
        (X, y),
        (dX, dy),
    )

    expected = jnp.linalg.solve(X.T @ X, X.T @ dy)
    assert jnp.allclose(dbeta, expected, atol=1e-4)


def test_fit_jvp_gaussian_beta_tangent_matches_finite_difference():
    family = Gaussian()
    X = jnp.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
    y = jnp.array([1.1, 1.9, 3.1, 4.0])
    dy = jnp.array([0.1, -0.1, 0.0, 0.05])
    dX = jnp.zeros_like(X)

    _, dbeta_jvp = jax.jvp(
        lambda X_, y_: glmax.fit(family, X_, y_).params.beta,
        (X, y),
        (dX, dy),
    )

    eps = 1e-4
    beta_p = glmax.fit(family, X, y + eps * dy).params.beta
    beta_m = glmax.fit(family, X, y - eps * dy).params.beta
    dbeta_fd = (beta_p - beta_m) / (2 * eps)

    assert jnp.allclose(dbeta_jvp, dbeta_fd, atol=1e-3)


@pytest.mark.parametrize(
    ("family", "X", "y"),
    [
        (
            Gaussian(),
            jnp.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0]]),
            jnp.array([0.1, 1.0, 2.1, 2.9, 4.2]),
        ),
        (
            Gamma(),
            jnp.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0], [1.0, 5.0]]),
            jnp.array([0.8, 1.1, 1.7, 2.2, 2.9]),
        ),
        (
            Poisson(),
            jnp.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0]]),
            jnp.array([0.0, 1.0, 1.0, 2.0, 3.0]),
        ),
        (
            Binomial(),
            jnp.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0]]),
            jnp.array([0.0, 0.0, 1.0, 1.0, 1.0]),
        ),
    ],
)
def test_fit_jvp_returns_finite_tangents(family, X, y):
    dy = jnp.ones_like(y) * 0.01
    dX = jnp.zeros_like(X)

    fitted, tangent = jax.jvp(
        lambda X_, y_: glmax.fit(family, X_, y_),
        (X, y),
        (dX, dy),
    )

    assert jnp.all(jnp.isfinite(tangent.result.params.beta))
    assert jnp.all(jnp.isfinite(tangent.result.eta))
    assert jnp.all(jnp.isfinite(tangent.result.mu))
    assert jnp.all(jnp.isfinite(tangent.result.objective))


def test_fit_grad_sum_beta_wrt_y_is_finite():
    # jax.grad requires a scalar output; use sum(beta) as the scalar.
    family = Gaussian()
    X = jnp.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
    y = jnp.array([1.0, 2.0, 3.0, 4.0])

    grad_fn = jax.grad(lambda y_: jnp.sum(glmax.fit(family, X, y_).params.beta))
    g = grad_fn(y)

    assert g.shape == y.shape
    assert jnp.all(jnp.isfinite(g))


def test_fit_grad_gaussian_matches_analytical():
    # grad of sum(beta) w.r.t. y is row-sum of (X^T X)^{-1} X^T.
    family = Gaussian()
    X = jnp.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
    y = jnp.array([1.0, 2.0, 3.0, 4.0])

    g = jax.grad(lambda y_: jnp.sum(glmax.fit(family, X, y_).params.beta))(y)

    # grad of sum(beta) = ones @ (X^T X)^{-1} X^T
    expected = jnp.ones(2) @ jnp.linalg.solve(X.T @ X, X.T)
    assert jnp.allclose(g, expected, atol=1e-4)


@pytest.mark.parametrize("fitter", [glmax.IRLSFitter(), glmax.NewtonFitter()])
@pytest.mark.parametrize("counts", [[0.0, 1.0, 1.0, 10.0], [0.0, 0.0, 1.0, 10.0]])
def test_negative_binomial_alpha_sensitivity_at_optimum(fitter, counts):
    X = jnp.ones((4, 1))
    y = jnp.array(counts)

    def alpha(counts):
        return glmax.fit(glmax.NegativeBinomial(), X, counts, fitter=fitter).params.aux

    # Use the continuous extension of the likelihood for the last count.
    h = 1e-3
    expected = (alpha(y.at[-1].add(h)) - alpha(y.at[-1].add(-h))) / (2 * h)
    assert jnp.allclose(jax.grad(alpha)(y)[-1], expected, rtol=1e-3)


def test_nb2_intercept_sensitivity_includes_zero_counts():
    y = jnp.array([0.0, 1.0, 1.0, 10.0])
    X = jnp.ones((y.size, 1))

    def intercept(counts):
        return glmax.fit(glmax.NegativeBinomial(), X, counts).beta[0]

    # The intercept is log(mean(y)), including at a zero individual count.
    assert jnp.allclose(jax.grad(intercept)(y), 1 / y.sum())


def test_nb2_small_mean_residual_gradient():
    with jax.enable_x64(False):
        X = jnp.ones((2, 1))
        offset = jnp.array([-50.0, 0.0])
        # Start at the Poisson solution with a strictly positive NLL
        # derivative in alpha, so the small mean stays at the boundary fit.
        counts = jnp.array([1.0, 2.0])
        init = glmax.Params(jnp.log(counts.sum())[None], jnp.array(1.0), jnp.array(1e-9))

        def residual(y):
            fitted = glmax.fit(glmax.NegativeBinomial(), X, y, offset=offset, init=init)
            return fitted.score_residual[0]

        # In the Poisson limit the first mean is sum(y) / (1 + exp(50)).
        expected = (1 + jnp.exp(50.0)) * jnp.array([2.0, -1.0]) / 9
        assert jnp.allclose(jax.grad(residual)(counts), expected, rtol=1e-5)


def test_nb2_weight_sensitivity_includes_fitted_alpha():
    X = jnp.ones((4, 1))
    y = jnp.array([0.0, 1.0, 1.0, 10.0])

    def weight(counts):
        return glmax.fit(glmax.NegativeBinomial(), X, counts).glm_wt[0]

    # A larger outlier raises both the mean and alpha. Here the weight falls.
    h = 1e-3
    expected = (weight(y.at[-1].add(h)) - weight(y.at[-1].add(-h))) / (2 * h)
    assert jnp.allclose(jax.grad(weight)(y)[-1], expected, rtol=1e-3)


def test_nb2_alpha_sensitivity_at_active_lower_bound():
    X = jnp.ones((4, 1))

    def alpha(counts):
        return glmax.fit(glmax.NegativeBinomial(), X, counts).params.aux

    value, gradient = jax.value_and_grad(alpha)(jnp.array([1.0, 2.0, 2.0, 3.0]))
    assert value == 1e-9
    assert jnp.array_equal(gradient, jnp.zeros(4))
