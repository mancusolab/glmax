# pattern: Functional Core

"""NB2 likelihood and Riemannian overdispersion updates.

The centering, series expansions, and variance geometry follow jaxqtl.
"""

import math

import jax
import jax.numpy as jnp

from jax import Array
from jax.scipy.special import gammaln


ALPHA_MIN = 1e-9
ALPHA_MAX = 1e9
_LOG_SQRT_2PI = math.log(2 * math.pi) / 2


def _stirling_error(inverse: Array) -> Array:
    """Remainder in log Gamma(x) after Stirling's leading terms, given 1/x."""
    # For x >= 8 the first omitted term is below 2e-14. Evaluating in
    # reciprocal space keeps the Poisson limit (1/x = 0) differentiable.
    large = inverse <= 1 / 8
    z = jnp.where(large, inverse, 0.0)
    series = -691 / 360360
    for c in (1 / 1188, -1 / 1680, 1 / 1260, -1 / 360, 1 / 12):
        series = c + z**2 * series

    x = 1 / jnp.where(large, 1.0, inverse)
    direct = gammaln(x) - (x - 0.5) * jnp.log(x) + x - _LOG_SQRT_2PI
    return jnp.where(large, z * series, direct)


def _log1p_ratio(x: Array) -> Array:
    """Compute log1p(x) / x with finite first and second derivatives at zero."""
    small = jnp.abs(x) <= 1 / 16
    z = jnp.where(small, x, 0.0)
    value = 1 / 15
    for k in range(13, -1, -1):
        value = (-1) ** k / (k + 1) + z * value
    return jnp.where(small, value, jnp.log1p(x) / jnp.where(small, 1.0, x))


def _mean_terms(y: Array, log_mu: Array, alpha: Array) -> tuple[Array, Array]:
    """Return log((1+alpha*mu)/mu) and log1p(alpha*mu)/alpha."""
    log_alpha = jnp.log(jnp.where(alpha > 0, alpha, 1.0))
    log_x = log_alpha + log_mu
    small = (alpha == 0) | (log_x <= 0)

    # Mask before exponentiation to keep large log means safe under AD.
    mu = jnp.exp(jnp.where(small, log_mu, 0.0))
    x = jnp.where(small & jnp.isfinite(mu), mu, 0.0) * alpha
    # Only mask 0 * log(0). At finite log means, zero counts still
    # contribute to derivatives of the fitted parameters with respect to y.
    log_term = jnp.where((y == 0) & jnp.isneginf(log_mu), 0.0, log_mu)
    z = jnp.where(small, 0.0, log_x)
    coefficient = jnp.where(small, jnp.log1p(x) - log_term, log_alpha + jax.nn.softplus(-z))
    penalty = jnp.where(small, mu * _log1p_ratio(x), jax.nn.softplus(z) / jnp.where(small, 1.0, alpha))
    return coefficient, penalty


def _large_count_terms(y: Array, log_mu: Array, alpha: Array, coefficient: Array, penalty: Array) -> Array:
    """Evaluate the saturated likelihood plus half the deviance for y >= 8."""
    log_y = jnp.log(y)
    saturated = _LOG_SQRT_2PI + 0.5 * log_y + _stirling_error(1 / y)
    h = alpha * y
    t = log_mu - log_y

    # Work with differences before multiplying by y. When alpha*y is large,
    # cancel the common log(alpha) analytically in the log odds.
    a = jnp.where(h >= 1, alpha, 1.0)
    log_odds = jax.nn.softplus(-jnp.log(a) - log_mu) - jnp.log1p(1 / (a * y))
    ratio = jnp.where(h >= 1, log_odds, coefficient + log_y - jnp.log1p(h))
    distant = y * ratio + penalty - y * _log1p_ratio(h)

    # Near the mean, form both log ratios from the same small displacement.
    near = jnp.abs(t) <= 0.5
    delta = jnp.where(near, t, 0.0)
    change = y * jnp.expm1(delta) / (1 + h)
    local = y * jnp.log1p(jnp.expm1(-delta) / (1 + h)) + change * _log1p_ratio(alpha * change)
    return saturated + jnp.where(near, local, distant)


def negloglikelihood(y: Array, log_mu: Array, alpha: Array) -> Array:
    """Return NB2 negative log probabilities with no reduction over samples."""
    y = jnp.asarray(y, dtype=jnp.result_type(log_mu, alpha, 1.0))
    alpha = jnp.asarray(alpha, dtype=y.dtype)
    h = alpha * y
    # Center the gamma ratio at r = 1/alpha before evaluating. Only the
    # Stirling errors at r and r+y remain after collecting the mean terms.
    correction = _stirling_error(alpha) - _stirling_error(alpha / (1 + h))
    normalization = 0.5 * jnp.log1p(h) + correction
    coefficient, penalty = _mean_terms(y, log_mu, alpha)
    count = gammaln(y + 1) + y * (1 - jnp.log1p(h) - _log1p_ratio(h))
    ordinary = count + y * coefficient + penalty
    centered = _large_count_terms(jnp.where(y >= 8, y, 8.0), log_mu, alpha, coefficient, penalty)
    nll = normalization + jnp.where(y >= 8, centered, ordinary)
    return jnp.where((alpha < 0) | (y < 0), jnp.inf, nll)


def _exprel(x: Array) -> Array:
    """Evaluate expm1(x) / x with differentiable limits at zero."""
    small = jnp.abs(x) < 1e-3
    z = jnp.where(small, x, 0.0)
    series = 1 + z * (1 / 2 + z * (1 / 6 + z * (1 / 24 + z / 120)))
    return jnp.where(small, series, jnp.expm1(x) / jnp.where(small, 1.0, x))


def riemannian_direction(log_mu: Array, alpha: Array, score: Array, hessian: Array) -> tuple[Array, Array]:
    """Return the NB2 variance-manifold direction and connection magnitude in alpha coordinates."""
    # q is d log Var(Y) / d alpha at fixed mean. In alpha coordinates the
    # metric is sum(q**2)/2 and the connection is -sum(q**3)/sum(q**2).
    # This avoids subtracting the log-alpha score from its Hessian near zero.
    q = jax.nn.sigmoid(jnp.log(alpha) + log_mu) / alpha
    squared = q**2
    total = jnp.sum(squared)
    valid = (total > 0) & jnp.isfinite(total) & jnp.isfinite(score)
    connection = jnp.sum(squared * q) / jnp.where(valid, total, 1.0)
    curvature = hessian + connection * score
    # Fall back to the natural gradient if Newton would not descend.
    curvature = jnp.where(jnp.isfinite(curvature) & (curvature > 0), curvature, 0.5 * total)
    direction = -jnp.where(valid, score, 0.0) / jnp.where(valid, curvature, 1.0)
    return direction, jnp.where(valid, connection, 0.0)


def retract(alpha: Array, change: Array, connection: Array) -> Array:
    """Map an alpha tangent step back to the bounded dispersion interval."""
    # Since connection <= 1/alpha, any larger exponent already exceeds
    # the upper bound. Cap before expm1 to keep rejected trials finite.
    exponent = jnp.minimum(connection * change, math.log(ALPHA_MAX / ALPHA_MIN))
    return jnp.clip(alpha + change * _exprel(exponent), ALPHA_MIN, ALPHA_MAX)
