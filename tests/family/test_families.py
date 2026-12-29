# pattern: Functional Core
"""Consolidated exponential family tests.

Groups:
- ExponentialFamily interface (bounds, calc_weight/working_weights signature, sample)
- Gaussian numerics (variance sentinel, dispersion, saturated design)
- Dispersion/auxiliary split semantics
- NegativeBinomial numerics (stability, large eta overflow, gradient)
- Transform safety (JIT/VMAP/AD for all families)
- Sampling (shapes, types, finiteness)
- Canonical dispersion values
- Gamma numerics (bounds, link, variance, dispersion, fit)
"""

import pytest
import scipy.stats

import jax
import jax.numpy as jnp
import jax.random as jr

from jax.scipy.special import xlogy

import glmax

from glmax.family import Binomial, Gamma, Gaussian, InverseGaussian, NegativeBinomial, Poisson


_ALL_FAMILIES = [Gaussian, Poisson, Binomial, NegativeBinomial]
_ALL_FAMILIES_INCLUDING_GAMMA = [*_ALL_FAMILIES, Gamma, InverseGaussian]
_SPLIT_FAMILY_CASES = [
    (Gaussian, 0.5, 0.2),
    (Poisson, 7.0, 0.2),
    (Binomial, 7.0, 0.2),
    (NegativeBinomial, 1.0, 0.5),
]
_KEY = jax.random.PRNGKey(0)


# ---------------------------------------------------------------------------
# ExponentialFamily interface: bounds
# ---------------------------------------------------------------------------


class TestBounds:
    @pytest.mark.parametrize("FamilyCls", _ALL_FAMILIES_INCLUDING_GAMMA)
    def test_bounds_is_two_tuple(self, FamilyCls):
        f = FamilyCls()
        assert len(f._bounds) == 2, f"{FamilyCls.__name__}._bounds must be a two-tuple"

    @pytest.mark.parametrize("FamilyCls", _ALL_FAMILIES_INCLUDING_GAMMA)
    def test_bounds_lower_less_than_upper(self, FamilyCls):
        f = FamilyCls()
        lo, hi = f._bounds
        assert lo < hi, f"{FamilyCls.__name__}._bounds lower must be < upper"


# ---------------------------------------------------------------------------
# ExponentialFamily interface: calc_weight / working_weights signature
# ---------------------------------------------------------------------------


class TestCalcWeight:
    @pytest.mark.parametrize(
        "family",
        [
            pytest.param(cls(link(-2.0) if link is glmax.PowerLink else link()), id=f"{cls.__name__}-{link.__name__}")
            for cls in _ALL_FAMILIES_INCLUDING_GAMMA
            for link in cls._links
        ]
        + [pytest.param(Binomial(n_trials=5), id="GroupedBinomial-LogitLink")],
    )
    def test_working_weights_match_nll_gradient(self, family):
        is_binomial = isinstance(family, Binomial)
        link_input = jnp.array([0.3, 0.55, 0.8]) if is_binomial else jnp.array([0.5, 2.0, 3.0])
        y = jnp.array([1.0, 0.0, 1.0]) if is_binomial else jnp.array([1.0, 2.0, 4.0])
        eta = family.glink(link_input)
        disp = 0.4 if isinstance(family, (Gaussian, Gamma, InverseGaussian)) else 1.0
        aux = 0.5 if isinstance(family, NegativeBinomial) else None
        mu, deriv, weight = family.calc_weight(eta, disp, aux)
        gradient = jax.grad(lambda e: family.negloglikelihood(y, e, disp, aux).sum())(eta)
        assert jnp.allclose(gradient, weight * deriv * (mu - y), rtol=1e-10, atol=1e-12)

    def test_gaussian_calc_weight_two_args_returns_three_tuple(self):
        f = Gaussian()
        eta = jnp.zeros(5)
        result = f.calc_weight(eta, 1.0)
        assert len(result) == 3

    def test_gaussian_calc_weight_shapes(self):
        f = Gaussian()
        eta = jnp.zeros(5)
        mu, deriv, weight = f.calc_weight(eta, 1.0)
        assert mu.shape == (5,)
        assert deriv.shape == (5,)
        assert weight.shape == (5,)

    @pytest.mark.parametrize(("FamilyCls", "disp", "aux"), _SPLIT_FAMILY_CASES)
    def test_all_families_calc_weight_split_disp_aux(self, FamilyCls, disp, aux):
        f = FamilyCls()
        eta = jnp.zeros(5)
        mu, deriv, weight = f.calc_weight(eta, disp=disp, aux=aux)
        assert mu.shape == (5,)
        assert deriv.shape == (5,)
        assert weight.shape == (5,)

    def test_calc_weight_four_args_raises_type_error(self):
        f = Gaussian()
        X = jnp.zeros((5, 3))
        y = jnp.zeros(5)
        eta = jnp.zeros(5)
        with pytest.raises(TypeError):
            f.calc_weight(X, y, eta, 1.0)

    @pytest.mark.parametrize(("FamilyCls", "disp", "aux"), _SPLIT_FAMILY_CASES)
    def test_all_families_negloglikelihood_split_disp_aux_signature(self, FamilyCls, disp, aux):
        """negloglikelihood(y, eta, disp, aux) accepted by all families."""
        f = FamilyCls()
        y = jnp.array([1.0, 0.0, 1.0])
        eta = jnp.array([0.5, -0.5, 0.5])
        nll = f.negloglikelihood(y, eta, disp=disp, aux=aux)
        assert nll.shape == y.shape
        assert jnp.all(jnp.isfinite(nll))


# ---------------------------------------------------------------------------
# ExponentialFamily interface: cdf / deviance_contribs
# ---------------------------------------------------------------------------


class TestCdf:
    def test_gaussian_cdf_matches_scipy(self):
        f = Gaussian()
        y = jnp.array([0.0, 1.0, 2.0, -1.0])
        mu = jnp.array([0.5, 1.5, 1.0, 0.0])
        disp = 2.0
        result = f.cdf(y, mu, disp)
        expected = scipy.stats.norm.cdf(y, loc=mu, scale=jnp.sqrt(disp))
        assert jnp.allclose(result, expected, atol=1e-10)

    def test_poisson_cdf_matches_scipy(self):
        f = Poisson()
        y = jnp.array([0.0, 1.0, 3.0, 5.0])
        mu = jnp.array([1.0, 2.0, 2.5, 4.0])
        result = f.cdf(y, mu)
        expected = scipy.stats.poisson.cdf(y, mu=mu)
        assert jnp.allclose(result, expected, atol=1e-10)

    def test_binomial_cdf_matches_scipy_n1(self):
        f = Binomial()
        y = jnp.array([0.0, 1.0, 0.0, 1.0])
        mu = jnp.array([0.3, 0.7, 0.8, 0.2])
        result = f.cdf(y, mu)
        expected = scipy.stats.binom.cdf(y, 1, mu)
        assert jnp.allclose(result, expected, atol=1e-10)

    def test_binomial_cdf_matches_scipy_n_trials(self):
        f = Binomial(n_trials=10)
        y = jnp.array([2.0, 5.0, 8.0, 10.0])
        prob = jnp.array([0.3, 0.5, 0.7, 0.9])
        mu = f.n_trials * prob
        result = f.cdf(y, mu)
        expected = scipy.stats.binom.cdf(y, 10, prob)
        assert jnp.allclose(result, expected, atol=1e-6)

    def test_gamma_cdf_matches_scipy(self):
        f = Gamma()
        y = jnp.array([1.0, 2.0, 3.0, 0.5])
        mu = jnp.array([2.0, 2.0, 2.0, 1.0])
        disp = 0.5
        result = f.cdf(y, mu, disp)
        expected = scipy.stats.gamma.cdf(y, a=1.0 / disp, scale=mu * disp)
        assert jnp.allclose(result, expected, atol=1e-8)

    def test_nb_cdf_matches_scipy(self):
        f = NegativeBinomial()
        y = jnp.array([0.0, 2.0, 5.0, 10.0])
        mu = jnp.array([2.0, 3.0, 4.0, 8.0])
        alpha = 0.5
        r = 1.0 / alpha
        result = f.cdf(y, mu, aux=alpha)
        expected = scipy.stats.nbinom.cdf(y, n=r, p=r / (r + mu))
        assert jnp.allclose(result, expected, atol=1e-7)

    @pytest.mark.parametrize("FamilyCls", [Gaussian, Poisson, Binomial, NegativeBinomial, Gamma, InverseGaussian])
    def test_cdf_shape_n(self, FamilyCls):
        n = 8
        f = FamilyCls()
        y = jnp.ones(n) * 1.0
        mu = jnp.ones(n) * 1.0
        kwargs = {"aux": 0.5} if FamilyCls is NegativeBinomial else {}
        if FamilyCls is Gamma:
            kwargs = {"disp": 1.0}
        if FamilyCls is InverseGaussian:
            kwargs = {"disp": 1.0}
        result = f.cdf(y, mu, **kwargs)
        assert result.shape == (n,)


class TestDevianceContribs:
    def test_gaussian_deviance_contribs_matches_formula(self):
        f = Gaussian()
        y = jnp.array([1.0, 2.0, 3.0])
        mu = jnp.array([1.5, 1.8, 2.5])
        result = f.deviance_contribs(y, mu)
        expected = (y - mu) ** 2
        assert jnp.allclose(result, expected, atol=1e-12)

    def test_gaussian_deviance_sum_equals_rss(self):
        y = jnp.array([1.2, 0.8, 2.1, 1.5, 0.9])
        mu = jnp.array([1.0, 1.0, 2.0, 1.5, 1.0])
        f = Gaussian()
        rss = jnp.sum((y - mu) ** 2)
        assert jnp.allclose(jnp.sum(f.deviance_contribs(y, mu)), rss, atol=1e-10)

    def test_poisson_deviance_zero_y_is_finite(self):
        f = Poisson()
        y = jnp.array([0.0, 1.0, 2.0])
        mu = jnp.array([0.5, 1.0, 1.5])
        result = f.deviance_contribs(y, mu)
        assert jnp.all(jnp.isfinite(result))
        assert jnp.allclose(result[0], 1.0, atol=1e-10)

    def test_poisson_deviance_contribs_formula(self):
        y = jnp.array([0.0, 1.0, 3.0, 5.0, 2.0])
        mu = jnp.array([0.5, 1.5, 2.0, 4.5, 2.5])
        f = Poisson()
        result = f.deviance_contribs(y, mu)
        log_term = jnp.where(y > 0, y * jnp.log(y / mu), 0.0)
        expected = 2.0 * (log_term - (y - mu))
        assert jnp.allclose(result, expected, atol=1e-10)

    def test_poisson_deviance_contribs_extreme_inputs_remain_finite(self):
        f = Poisson()
        y = jnp.array([1e200], dtype=jnp.float64)
        mu = jnp.array([1e-200], dtype=jnp.float64)
        result = f.deviance_contribs(y, mu)
        mu_ = jnp.clip(mu, *f._bounds)
        expected = 2.0 * (xlogy(y, y) - xlogy(y, mu_) - (y - mu_))
        assert jnp.all(jnp.isfinite(result))
        assert jnp.allclose(result, expected, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("FamilyCls", [Gaussian, Poisson, Binomial, NegativeBinomial, Gamma, InverseGaussian])
    def test_deviance_contribs_shape_n(self, FamilyCls):
        n = 8
        f = FamilyCls()
        y = jnp.ones(n) * 1.0
        mu = jnp.ones(n) * 1.0
        kwargs = {"aux": 0.5} if FamilyCls is NegativeBinomial else {}
        if FamilyCls is Gamma:
            kwargs = {"disp": 1.0}
        if FamilyCls is InverseGaussian:
            kwargs = {"disp": 1.0}
        result = f.deviance_contribs(y, mu, **kwargs)
        assert result.shape == (n,)

    @pytest.mark.parametrize("FamilyCls", [Gaussian, Poisson])
    def test_deviance_contribs_nonnegative_gaussian_poisson(self, FamilyCls):
        f = FamilyCls()
        y = jnp.array([1.0, 2.0, 0.5])
        mu = jnp.array([1.0, 2.0, 0.5])
        result = f.deviance_contribs(y, mu)
        assert jnp.all(result >= 0)
        assert jnp.allclose(result, 0.0, atol=1e-10)

    def test_binomial_deviance_contribs_extreme_inputs_remain_finite(self):
        f = Binomial()
        y = jnp.array([1.0], dtype=jnp.float64)
        mu = jnp.array([1e-320], dtype=jnp.float64)
        result = f.deviance_contribs(y, mu)
        mu_ = jnp.clip(mu, *f._bounds)
        n = f.n_trials
        compl = n - y
        expected = 2.0 * (xlogy(y, y) + xlogy(compl, compl) - n * jnp.log(n) - xlogy(y, mu_) - xlogy(compl, 1.0 - mu_))
        assert jnp.all(jnp.isfinite(result))
        assert jnp.allclose(result, expected, rtol=1e-12, atol=1e-12)

    def test_nb_deviance_zero_y_finite(self):
        f = NegativeBinomial()
        y = jnp.array([0.0, 1.0, 3.0])
        mu = jnp.array([0.5, 1.5, 2.5])
        result = f.deviance_contribs(y, mu, aux=0.5)
        assert jnp.all(jnp.isfinite(result))

    def test_nb_deviance_contribs_extreme_inputs_remain_finite(self):
        f = NegativeBinomial()
        y = jnp.array([1e50], dtype=jnp.float64)
        mu = jnp.array([1e-50], dtype=jnp.float64)
        alpha = 0.5
        result = f.deviance_contribs(y, mu, aux=alpha)
        assert jnp.all(jnp.isfinite(result))
        assert jnp.all(result > 0)

    def test_nb_deviance_is_twice_log_likelihood_ratio(self):
        f = NegativeBinomial()
        y = jnp.array([0.0, 2.0, 4.0, 8.0])
        mu = jnp.array([0.5, 3.0, 6.0, 4.0])
        r = 2.0
        saturated = scipy.stats.nbinom.logpmf(y, r, r / (r + y))
        fitted = scipy.stats.nbinom.logpmf(y, r, r / (r + mu))
        assert jnp.allclose(f.deviance_contribs(y, mu, aux=1 / r), 2 * (saturated - fitted), atol=1e-12)

    @pytest.mark.parametrize("FamilyCls", [Binomial, Gamma])
    def test_deviance_contribs_nonnegative_binomial_gamma(self, FamilyCls):
        f = FamilyCls()
        if isinstance(f, Gamma):
            y = jnp.array([1.0, 2.0, 3.0])
            mu = jnp.array([1.0, 2.0, 3.0])
        else:
            y = jnp.array([0.0, 1.0])
            mu = jnp.array([0.5, 0.5])
        result = f.deviance_contribs(y, mu)
        assert jnp.all(result >= 0)


# ---------------------------------------------------------------------------
# Gaussian numerics: variance sentinel, dispersion, saturated design
# ---------------------------------------------------------------------------


class TestGaussianVarianceSentinel:
    def test_variance_zero_disp_returns_ones(self):
        """Gaussian.variance(mu, 0.0) must fall back to 1.0 (sentinel path)."""
        g = Gaussian()
        mu = jnp.zeros(3)
        v = g.variance(mu, 0.0)
        assert jnp.allclose(v, jnp.ones(3)), f"disp=0.0 sentinel expected 1.0, got {v}"

    def test_variance_small_positive_disp_does_not_trigger_fallback(self):
        """Gaussian.variance(mu, 1e-15) must return 1e-15 * ones_like(mu), not 1.0."""
        g = Gaussian()
        mu = jnp.ones(4)
        disp = 1e-15
        v = g.variance(mu, disp)
        assert jnp.allclose(v, disp * jnp.ones(4)), f"disp=1e-15 expected {disp}, got {v}"

    def test_variance_negative_disp_returns_ones(self):
        """Gaussian.variance(mu, -1.0) treats negative as sentinel, returns 1.0."""
        g = Gaussian()
        mu = jnp.ones(3)
        v = g.variance(mu, -1.0)
        assert jnp.allclose(v, jnp.ones(3)), f"disp=-1.0 expected sentinel 1.0, got {v}"


class TestGaussianDispersion:
    def test_variance_includes_disp(self):
        """Gaussian.variance(mu, disp) must return disp * ones_like(mu)."""
        g = Gaussian()
        mu = jnp.ones(5)
        v = g.variance(mu, 2.0)
        assert jnp.allclose(v, 2.0 * jnp.ones(5)), f"variance expected 2.0*ones, got {v}"

    def test_variance_default_disp_is_one(self):
        """Gaussian.variance(mu) defaults to disp=1.0 → ones_like(mu)."""
        g = Gaussian()
        mu = jnp.ones(4)
        v = g.variance(mu)
        assert jnp.allclose(v, jnp.ones(4)), f"variance default (disp=1) expected ones, got {v}"

    def test_update_nuisance_rss_over_df(self):
        """update_nuisance(X, y, eta) must return (RSS / (n - p), None)."""
        g = Gaussian()
        n, p = 10, 2
        X = jnp.ones((n, p))
        y = jnp.full(n, 3.0)
        eta = jnp.full(n, 2.0)  # mu = 2.0 via identity link, residual = 1.0 each
        new_disp, new_aux = g.update_nuisance(X, y, eta, disp=1.0)
        expected = jnp.sum((y - 2.0) ** 2) / (n - p)  # 10 / 8 = 1.25
        assert jnp.allclose(new_disp, expected), f"update_nuisance expected {expected}, got {new_disp}"
        assert new_aux is None

    def test_update_nuisance_is_finite(self):
        """update_nuisance disp must be a finite scalar."""
        g = Gaussian()
        X = jnp.ones((10, 2))
        y = jnp.ones(10) * 2.0
        eta = jnp.ones(10) * 2.0
        new_disp, _ = g.update_nuisance(X, y, eta, disp=1.0)
        assert jnp.isfinite(new_disp), "update_nuisance disp must be finite"

    def test_update_nuisance_zero_residual(self):
        """When mu == y exactly, update_nuisance returns (0, None)."""
        g = Gaussian()
        X = jnp.ones((6, 2))
        y = jnp.ones(6)
        eta = jnp.ones(6)  # identity link: mu = eta = 1.0 = y
        new_disp, new_aux = g.update_nuisance(X, y, eta, disp=1.0)
        assert jnp.allclose(new_disp, 0.0), f"Expected 0 residual dispersion, got {new_disp}"
        assert new_aux is None


class TestGaussianSaturatedDesign:
    """update_nuisance must return finite, non-negative disp even when n == p
    (saturated design, df = n - p = 0)."""

    def test_update_nuisance_saturated_is_finite(self):
        g = Gaussian()
        n = p = 4
        X = jnp.eye(n, p)
        y = jnp.array([1.0, 2.0, 3.0, 4.0])
        eta = y  # identity link: mu == y, RSS == 0 when perfect fit — still must be finite
        result, _ = g.update_nuisance(X, y, eta, disp=1.0)
        assert jnp.isfinite(result), f"update_nuisance saturated: expected finite, got {result}"

    def test_update_nuisance_saturated_is_non_negative(self):
        g = Gaussian()
        n = p = 4
        X = jnp.eye(n, p)
        y = jnp.array([1.0, 2.0, 3.0, 4.0])
        eta = jnp.zeros(n)  # non-zero RSS to make dispersion positive
        result, _ = g.update_nuisance(X, y, eta, disp=1.0)
        assert result >= 0.0, f"update_nuisance saturated: expected >= 0, got {result}"

    def test_update_nuisance_overparameterised_is_finite(self):
        """n < p (more params than observations) must also be finite."""
        g = Gaussian()
        n, p = 3, 5
        X = jnp.ones((n, p))
        y = jnp.ones(n)
        eta = jnp.ones(n)
        result, _ = g.update_nuisance(X, y, eta, disp=1.0)
        assert jnp.isfinite(result), f"update_nuisance n<p: expected finite, got {result}"


class TestGaussianSampleDispGuard:
    def test_sample_zero_disp_returns_finite(self):
        """Gaussian.sample(key, eta, 0.0) must return finite samples."""
        g = Gaussian()
        eta = jnp.zeros(10)
        s = g.sample(_KEY, eta, 0.0)
        assert jnp.all(jnp.isfinite(s)), f"sample(disp=0.0) produced non-finite values: {s}"

    def test_sample_zero_disp_shape_preserved(self):
        """Shape must be preserved even with sentinel disp=0.0."""
        g = Gaussian()
        eta = jnp.zeros(7)
        s = g.sample(_KEY, eta, 0.0)
        assert s.shape == (7,), f"Expected shape (7,), got {s.shape}"

    def test_sample_negative_disp_returns_finite(self):
        """Gaussian.sample(key, eta, -1.0) must return finite samples."""
        g = Gaussian()
        eta = jnp.ones(5)
        s = g.sample(_KEY, eta, -1.0)
        assert jnp.all(jnp.isfinite(s)), f"sample(disp=-1.0) produced non-finite: {s}"


# ---------------------------------------------------------------------------
# NegativeBinomial numerics
# ---------------------------------------------------------------------------


class TestNBNegloglikelihoodStability:
    def test_nb_nll_finite_for_large_y(self):
        nb = NegativeBinomial()
        y = jnp.array([1000.0])
        eta = jnp.log(y)
        nll = nb.negloglikelihood(y, eta, disp=1.0, aux=0.1)
        assert jnp.all(jnp.isfinite(nll)), f"NB nll must be finite for large y, got {nll}"

    def test_nb_nll_split_disp_aux_signature(self):
        """negloglikelihood(y, eta, disp, aux) uses aux as alpha."""
        nb = NegativeBinomial()
        y = jnp.array([2.0, 3.0, 1.0])
        eta = jnp.array([0.7, 1.1, 0.3])
        nll = nb.negloglikelihood(y, eta, disp=1.0, aux=0.5)
        assert nll.shape == y.shape
        assert jnp.all(jnp.isfinite(nll))

    def test_nb_nll_ignores_disp_and_uses_aux(self):
        nb = NegativeBinomial()
        y = jnp.array([2.0, 3.0, 1.0])
        eta = jnp.array([0.7, 1.1, 0.3])

        baseline = nb.negloglikelihood(y, eta, disp=1.0, aux=0.5)
        ignored_disp = nb.negloglikelihood(y, eta, disp=9.0, aux=0.5)
        changed_aux = nb.negloglikelihood(y, eta, disp=1.0, aux=0.2)

        assert jnp.allclose(ignored_disp, baseline)
        assert not jnp.allclose(changed_aux, baseline)


class TestNBLargeEtaOverflow:
    def test_nb_nll_finite_for_large_eta(self):
        """NB NLL must be finite for eta=800 (exp(800) overflows float64)."""
        nb = NegativeBinomial()
        y = jnp.array([1000.0])
        eta = jnp.array([800.0])
        nll = nb.negloglikelihood(y, eta, disp=1.0, aux=0.1)
        assert jnp.all(jnp.isfinite(nll)), f"NB NLL for eta=800 must be finite, got {nll}"

    def test_nb_nll_finite_for_eta_710(self):
        """NB NLL must be finite at the float64 exp-overflow boundary ~710."""
        nb = NegativeBinomial()
        y = jnp.array([500.0])
        eta = jnp.array([710.0])
        nll = nb.negloglikelihood(y, eta, disp=1.0, aux=0.5)
        assert jnp.all(jnp.isfinite(nll)), f"NB NLL for eta=710 must be finite, got {nll}"


class TestNBNegloglikelihoodGradient:
    """Finite-difference verification for NegativeBinomial.negloglikelihood gradients."""

    def test_fd_grad_wrt_aux(self):
        """AD gradient w.r.t. aux must match central finite-difference to rtol=1e-3."""
        nb = NegativeBinomial()
        y = jnp.array([3.0])
        eta = jnp.array([1.0])
        aux = jnp.asarray(0.1)

        grad_aux = jax.grad(lambda a: jnp.sum(nb.negloglikelihood(y, eta, disp=1.0, aux=a)))(aux)

        eps = 1e-5
        fd_grad = (
            jnp.sum(nb.negloglikelihood(y, eta, disp=1.0, aux=aux + eps))
            - jnp.sum(nb.negloglikelihood(y, eta, disp=1.0, aux=aux - eps))
        ) / (2 * eps)

        assert jnp.allclose(grad_aux, fd_grad, rtol=1e-3), (
            f"AD grad w.r.t. aux {float(grad_aux):.6g} differs from FD {float(fd_grad):.6g}"
        )

    def test_fd_grad_wrt_eta(self):
        """AD gradient w.r.t. eta (scalar) must match central finite-difference to rtol=1e-3."""
        nb = NegativeBinomial()
        y = jnp.array([3.0])
        aux = 0.1
        eta0 = jnp.array([1.0])

        # grad w.r.t. eta (scalar sum, argnums=1)
        grad_eta = jax.grad(lambda e: jnp.sum(nb.negloglikelihood(y, e, disp=1.0, aux=aux)))(eta0)

        eps = 1e-5
        fd_grad = (
            jnp.sum(nb.negloglikelihood(y, eta0 + eps, disp=1.0, aux=aux))
            - jnp.sum(nb.negloglikelihood(y, eta0 - eps, disp=1.0, aux=aux))
        ) / (2 * eps)

        assert jnp.allclose(grad_eta, fd_grad, rtol=1e-3), (
            f"AD grad w.r.t. eta {float(grad_eta):.6g} differs from FD {float(fd_grad):.6g}"
        )


# ---------------------------------------------------------------------------
# Transform safety (JIT/VMAP/AD for all families)
# ---------------------------------------------------------------------------


class TestTransformSafety:
    """All 4 families must be JIT-traceable on the key numerics surfaces."""

    @pytest.mark.parametrize(("FamilyCls", "disp", "aux"), _SPLIT_FAMILY_CASES)
    def test_jit_calc_weight(self, FamilyCls, disp, aux):
        """jax.jit(family.calc_weight)(eta, disp, aux) must trace without error."""
        f = FamilyCls()
        eta = jnp.zeros(5)
        mu, v, w = jax.jit(lambda eta_: f.calc_weight(eta_, disp=disp, aux=aux))(eta)
        assert mu.shape == (5,)
        assert v.shape == (5,)
        assert w.shape == (5,)

    def test_jit_gaussian_variance_sentinel_zero(self):
        """Gaussian.variance(mu, 0.0) sentinel path must trace under JIT."""
        g = Gaussian()
        mu = jnp.ones(4)
        v = jax.jit(g.variance)(mu, 0.0)
        assert v.shape == (4,)
        assert jnp.allclose(v, jnp.ones(4)), f"sentinel 0.0 → fallback 1.0, got {v}"

    def test_jit_gaussian_variance_nonzero_disp(self):
        """Gaussian.variance(mu, 2.0) must trace under JIT and return 2.0."""
        g = Gaussian()
        mu = jnp.ones(4)
        v = jax.jit(g.variance)(mu, 2.0)
        assert jnp.allclose(v, 2.0 * jnp.ones(4)), f"disp=2.0 expected 2.0, got {v}"

    def test_jit_nb_negloglikelihood_logaddexp_path(self):
        """NegativeBinomial.negloglikelihood must JIT-trace (logaddexp path)."""
        nb = NegativeBinomial()
        y = jnp.array([3.0, 5.0, 1.0])
        eta = jnp.array([1.0, 1.5, 0.5])
        nll = jax.jit(lambda y_, eta_, aux_: nb.negloglikelihood(y_, eta_, disp=1.0, aux=aux_))(y, eta, 0.1)
        assert nll.shape == y.shape
        assert jnp.all(jnp.isfinite(nll)), f"JIT NB NLL must be finite, got {nll}"

    def test_ad_nb_negloglikelihood_wrt_aux(self):
        """jax.grad of NB NLL w.r.t. aux must not raise."""
        nb = NegativeBinomial()
        y = jnp.array([3.0, 5.0, 1.0])
        eta = jnp.array([1.0, 1.5, 0.5])
        aux = jnp.asarray(0.1)
        grad_fn = jax.grad(lambda aux_: jnp.sum(nb.negloglikelihood(y, eta, disp=1.0, aux=aux_)))
        g = grad_fn(aux)
        assert jnp.isfinite(g), f"AD through NB NLL w.r.t. aux must be finite, got {g}"

    @pytest.mark.parametrize(("FamilyCls", "disp", "aux"), _SPLIT_FAMILY_CASES)
    def test_vmap_negloglikelihood(self, FamilyCls, disp, aux):
        """jax.vmap over a batch of scalar etas must produce finite outputs for all families."""
        f = FamilyCls()
        eta_scalar_batch = jnp.linspace(-2.0, 2.0, 8)
        result = jax.vmap(lambda e: f.negloglikelihood(jnp.array([1.0]), jnp.array([e]), disp=disp, aux=aux))(
            eta_scalar_batch
        )
        assert result.shape == (8, 1), f"{FamilyCls.__name__}: expected shape (8, 1), got {result.shape}"
        assert jnp.all(jnp.isfinite(result)), (
            f"{FamilyCls.__name__}: vmap negloglikelihood produced non-finite values: {result}"
        )

    @pytest.mark.parametrize(("FamilyCls", "disp", "aux"), _SPLIT_FAMILY_CASES)
    def test_vmap_sample(self, FamilyCls, disp, aux):
        """jax.vmap over a batch of scalar etas must produce finite samples for all families."""
        f = FamilyCls()
        eta_scalar_batch = jnp.linspace(-2.0, 2.0, 8)
        keys = jax.random.split(_KEY, 8)
        result = jax.vmap(lambda key, e: f.sample(key, jnp.array([e]), disp=disp, aux=aux))(keys, eta_scalar_batch)
        assert result.shape == (8, 1), f"{FamilyCls.__name__}: expected shape (8, 1), got {result.shape}"
        assert jnp.all(jnp.isfinite(result)), f"{FamilyCls.__name__}: vmap sample produced non-finite values: {result}"


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


class TestSample:
    @pytest.mark.parametrize(("FamilyCls", "disp", "aux"), _SPLIT_FAMILY_CASES)
    def test_sample_returns_correct_shape(self, FamilyCls, disp, aux):
        """sample(key, eta, disp, aux) returns array with shape == eta.shape."""
        f = FamilyCls()
        eta = jnp.zeros(10)
        s = f.sample(_KEY, eta, disp=disp, aux=aux)
        assert s.shape == (10,), f"{FamilyCls.__name__}.sample shape {s.shape} != (10,)"

    @pytest.mark.parametrize(("FamilyCls", "disp", "aux"), _SPLIT_FAMILY_CASES)
    def test_sample_returns_jax_array(self, FamilyCls, disp, aux):
        """sample must return a JAX array (not numpy)."""
        f = FamilyCls()
        eta = jnp.zeros(5)
        s = f.sample(_KEY, eta, disp=disp, aux=aux)
        assert isinstance(s, jax.Array), f"{FamilyCls.__name__}.sample must return a JAX array"

    @pytest.mark.parametrize(("FamilyCls", "disp", "aux"), _SPLIT_FAMILY_CASES)
    def test_sample_is_finite(self, FamilyCls, disp, aux):
        """Samples must be finite (no NaN/Inf)."""
        f = FamilyCls()
        eta = jnp.zeros(20)
        s = f.sample(_KEY, eta, disp=disp, aux=aux)
        assert jnp.all(jnp.isfinite(s)), f"{FamilyCls.__name__}.sample produced non-finite values"

    def test_gaussian_sample_shape_matches_eta(self):
        """Gaussian: sample shape == eta shape."""
        g = Gaussian()
        eta = jnp.ones(7)
        s = g.sample(_KEY, eta, 2.0)
        assert s.shape == eta.shape

    def test_nb_sample_gamma_poisson_mixture(self):
        """NB sample uses Gamma-Poisson mixture, must be non-negative integers."""
        nb = NegativeBinomial()
        eta = jnp.full(100, jnp.log(5.0))
        s = nb.sample(_KEY, eta, disp=1.0, aux=0.5)
        assert s.shape == (100,)
        assert jnp.all(s >= 0), "NB samples must be non-negative"

    def test_nb_sample_ignores_disp_and_uses_aux(self):
        nb = NegativeBinomial()
        eta = jnp.full(100, jnp.log(5.0))

        baseline = nb.sample(_KEY, eta, disp=1.0, aux=0.5)
        ignored_disp = nb.sample(_KEY, eta, disp=9.0, aux=0.5)
        changed_aux = nb.sample(_KEY, eta, disp=1.0, aux=0.2)

        assert jnp.array_equal(ignored_disp, baseline)
        assert not jnp.array_equal(changed_aux, baseline)

    def test_no_random_gen_method_on_families(self):
        """random_gen must be removed; sample replaces it."""
        for FamilyCls in _ALL_FAMILIES:
            assert not hasattr(FamilyCls(), "random_gen"), f"{FamilyCls.__name__} still has deprecated random_gen"

    def test_different_keys_produce_different_samples(self):
        """Two distinct keys must produce different Gaussian samples."""
        g = Gaussian()
        eta = jnp.zeros(10)
        key1 = jax.random.PRNGKey(0)
        key2 = jax.random.PRNGKey(1)
        s1 = g.sample(key1, eta, 1.0)
        s2 = g.sample(key2, eta, 1.0)
        assert not jnp.allclose(s1, s2), "Different keys must yield different samples"


# ---------------------------------------------------------------------------
# Canonical dispersion values
# ---------------------------------------------------------------------------


def test_init_nuisance_returns_correct_defaults() -> None:
    for family in [Gaussian(), Poisson(), Binomial(), Gamma(), InverseGaussian()]:
        disp, aux = family.init_nuisance()
        assert jnp.allclose(disp, jnp.asarray(1.0))
        assert aux is None

    nb_disp, nb_aux = NegativeBinomial().init_nuisance()
    assert jnp.allclose(nb_disp, jnp.asarray(1.0))
    assert nb_aux is not None
    assert float(nb_aux) > 0.0


@pytest.mark.parametrize(
    ("family", "expected_disp", "expected_aux"),
    [
        (Gaussian(), 7.0, None),
        (Gamma(), 7.0, None),
        (InverseGaussian(), 7.0, None),
        (Poisson(), 1.0, None),
        (Binomial(n_trials=5), 1.0, None),
        (NegativeBinomial(), 1.0, 0.4),
    ],
)
def test_family_resolves_nuisance_warm_start(family, expected_disp, expected_aux):
    disp, aux = family.init_nuisance_from(disp=jnp.array(7.0), aux=jnp.array(0.4))
    assert disp == expected_disp
    assert aux == expected_aux


def test_negative_binomial_missing_alpha_uses_family_default():
    disp, aux = NegativeBinomial().init_nuisance_from(disp=jnp.array(7.0))
    assert disp == 1.0
    assert aux == 0.1


class TestFamilyDocstrings:
    def test_docstrings_describe_disp_aux_split(self):
        assert "dispersion in `disp` and ignores `aux`" in Gaussian.__doc__
        assert "Poisson fixes `disp = 1.0`" in Poisson.__doc__ and "ignores `aux`" in Poisson.__doc__
        assert "Binomial fixes `disp = 1.0`" in Binomial.__doc__ and "ignores `aux`" in Binomial.__doc__
        assert (
            "Negative Binomial fixes `disp = 1.0`" in NegativeBinomial.__doc__
            and "stores overdispersion in `aux`" in NegativeBinomial.__doc__
        )
        assert "uses `disp` as EDM dispersion and ignores `aux`" in Gamma.__doc__
        assert "uses `disp` as EDM dispersion and ignores `aux`" in InverseGaussian.__doc__


# ---------------------------------------------------------------------------
# Gamma numerics
# ---------------------------------------------------------------------------


class TestGamma:
    def test_bounds_lower_is_positive(self):
        """Gamma lower bound must be strictly positive (not zero)."""
        g = Gamma()
        assert g._bounds[0] > 0

    def test_default_link_is_inverse(self):
        from glmax.family import InverseLink

        assert isinstance(Gamma().glink, InverseLink)

    def test_variance(self):
        """Gamma.variance(mu, disp, aux) == disp * mu**2 and ignores aux."""
        g = Gamma()
        mu = jnp.array([1.0, 2.0, 3.0])
        v = g.variance(mu, disp=0.5, aux=0.3)
        assert jnp.allclose(v, 0.5 * mu**2)

    def test_negloglikelihood_finite(self):
        g = Gamma()
        y = jnp.ones(20) * 2.0
        eta = jnp.ones(20) * 0.5  # InverseLink: mu = 1/eta = 2
        nll = g.negloglikelihood(y, eta, disp=1.0, aux=0.3)
        assert nll.shape == y.shape
        assert jnp.all(jnp.isfinite(nll))

    def test_sample_shape_and_positivity(self):
        g = Gamma()
        key = jr.PRNGKey(0)
        eta = jnp.ones(20)  # InverseLink: mu = 1.0
        s = g.sample(key, eta, disp=1.0, aux=0.3)
        assert s.shape == (20,)
        assert jnp.all(s > 0), "Gamma samples must be positive"

    def test_update_nuisance_passthrough(self):
        g = Gamma()
        result_disp, result_aux = g.update_nuisance(jnp.zeros((5, 3)), jnp.ones(5), jnp.ones(5) * 0.5, disp=1.0)
        assert float(result_disp) == 1.0
        assert result_aux is None

    def test_fits_positive_response_dataset(self):
        key = jr.PRNGKey(42)
        key_X, key_y = jr.split(key)
        n, p = 50, 3
        X = jnp.concatenate([jnp.ones((n, 1)), jr.normal(key_X, (n, p - 1))], axis=1)
        y = jr.gamma(key_y, 2.0, shape=(n,))
        result = glmax.fit(Gamma(), X, y)
        assert jnp.all(jnp.isfinite(result.params.beta))
        assert jnp.isfinite(result.params.disp)


# ---------------------------------------------------------------------------
# InverseGaussian numerics
# ---------------------------------------------------------------------------


class TestInverseGaussian:
    def test_is_edf_subclass(self):
        from glmax.family.dist import ExponentialDispersionFamily

        assert isinstance(InverseGaussian(), ExponentialDispersionFamily)

    def test_default_link_is_power_minus_two(self):
        from glmax.family import PowerLink

        ig = InverseGaussian()
        assert isinstance(ig.glink, PowerLink)
        assert float(ig.glink.power) == -2.0

    def test_bounds_lower_is_positive(self):
        assert InverseGaussian()._bounds[0] > 0

    def test_is_not_discrete(self):
        assert InverseGaussian().is_discrete is False

    def test_variance_formula(self):
        ig = InverseGaussian()
        mu = jnp.array([1.0, 2.0, 3.0])
        v = ig.variance(mu, disp=0.5)
        assert jnp.allclose(v, 0.5 * mu**3)

    def test_variance_sentinel_zero_disp(self):
        ig = InverseGaussian()
        mu = jnp.array([1.0, 2.0])
        v = ig.variance(mu, disp=0.0)
        assert jnp.allclose(v, 1.0 * mu**3)

    def test_deviance_contribs_formula(self):
        ig = InverseGaussian()
        y = jnp.array([1.0, 2.0, 3.0])
        mu = jnp.array([1.2, 1.8, 2.8])
        result = ig.deviance_contribs(y, mu)
        expected = (y - mu) ** 2 / (mu**2 * y)
        assert jnp.allclose(result, expected, atol=1e-12)

    def test_deviance_contribs_zero_at_saturation(self):
        ig = InverseGaussian()
        y = jnp.array([1.0, 2.0, 3.0])
        result = ig.deviance_contribs(y, y)
        assert jnp.allclose(result, 0.0, atol=1e-12)

    def test_deviance_contribs_nonnegative(self):
        ig = InverseGaussian()
        y = jnp.array([0.5, 1.0, 2.0, 4.0])
        mu = jnp.array([0.8, 1.5, 1.8, 3.5])
        assert jnp.all(ig.deviance_contribs(y, mu) >= 0)

    def test_negloglikelihood_finite(self):
        ig = InverseGaussian()
        # PowerLink(-2): inverse is eta^{-1/2}, eta=1 -> mu=1
        y = jnp.ones(10) * 1.5
        eta = jnp.ones(10)  # mu = eta^{-1/2} = 1
        nll = ig.negloglikelihood(y, eta, disp=0.5)
        assert nll.shape == y.shape
        assert jnp.all(jnp.isfinite(nll))

    def test_negloglikelihood_matches_formula(self):
        ig = InverseGaussian()
        y = jnp.array([1.0, 2.0, 3.0])
        mu = jnp.array([1.2, 1.8, 2.8])
        # PowerLink(-2): eta = mu^{-2}
        eta = mu ** (-2.0)
        phi = 0.4
        expected = 0.5 * jnp.log(2.0 * jnp.pi * phi) + 1.5 * jnp.log(y) + 0.5 * (y - mu) ** 2 / (phi * mu**2 * y)
        result = ig.negloglikelihood(y, eta, disp=phi)
        assert jnp.allclose(result, expected, atol=1e-10)

    def test_cdf_matches_scipy(self):
        import scipy.stats

        ig = InverseGaussian()
        y = jnp.array([0.5, 1.0, 2.0, 3.0])
        mu = jnp.array([1.0, 1.0, 1.5, 2.0])
        phi = 0.5
        # scipy.stats.invgauss(mu=phi*mu_i, scale=1/phi) matches our parameterisation
        result = ig.cdf(y, mu, disp=phi)
        expected = jnp.array(
            [float(scipy.stats.invgauss(mu=phi * float(m), scale=1.0 / phi).cdf(float(yi))) for yi, m in zip(y, mu)]
        )
        assert jnp.allclose(result, expected, atol=1e-8)

    def test_cdf_range(self):
        ig = InverseGaussian()
        y = jnp.array([0.1, 0.5, 1.0, 5.0])
        mu = jnp.ones(4)
        result = ig.cdf(y, mu, disp=1.0)
        assert jnp.all(result >= 0.0)
        assert jnp.all(result <= 1.0)

    def test_sample_shape_and_positivity(self):
        ig = InverseGaussian()
        key = jr.PRNGKey(0)
        eta = jnp.ones(30)  # PowerLink(-2): mu = 1
        s = ig.sample(key, eta, disp=0.5)
        assert s.shape == (30,)
        assert jnp.all(s > 0), "InverseGaussian samples must be positive"

    def test_sample_is_finite(self):
        ig = InverseGaussian()
        key = jr.PRNGKey(1)
        eta = jnp.ones(50)
        s = ig.sample(key, eta, disp=1.0)
        assert jnp.all(jnp.isfinite(s))

    def test_update_nuisance_pearson_formula(self):
        ig = InverseGaussian()
        X = jnp.ones((5, 2))
        y = jnp.array([1.0, 2.0, 1.5, 0.8, 1.2])
        mu = jnp.array([1.1, 1.9, 1.4, 0.9, 1.3])
        eta = mu ** (-2.0)  # PowerLink(-2) inverse
        result_disp, result_aux = ig.update_nuisance(X, y, eta, disp=1.0)
        expected = jnp.sum((y - mu) ** 2 / ig.variance(mu, disp=1.0)) / (5 - 2)
        assert jnp.allclose(result_disp, expected, atol=1e-10)
        assert result_aux is None

    def test_fits_positive_response_dataset(self):
        key = jr.PRNGKey(7)
        key_X, key_y = jr.split(key)
        n, p = 60, 3
        X = jnp.concatenate([jnp.ones((n, 1)), jr.normal(key_X, (n, p - 1))], axis=1)
        # sample from InverseGaussian with mu=1 (eta=1 for PowerLink(-2))
        ig = InverseGaussian()
        y = ig.sample(key_y, jnp.ones(n), disp=0.3)
        result = glmax.fit(InverseGaussian(), X, y)
        assert jnp.all(jnp.isfinite(result.params.beta))
        assert jnp.isfinite(result.params.disp)
        assert float(result.params.disp) > 0

    def test_fits_matches_statsmodels(self):
        import statsmodels.api as sm

        key = jr.PRNGKey(13)
        key_X, key_y = jr.split(key)
        n = 80
        X = jnp.concatenate([jnp.ones((n, 1)), jr.normal(key_X, (n, 1))], axis=1)
        ig = InverseGaussian()
        y = ig.sample(key_y, jnp.ones(n) * 0.5, disp=0.2)

        glmax_result = glmax.fit(InverseGaussian(), X, y)

        import numpy as np

        sm_model = sm.GLM(
            np.array(y),
            np.array(X),
            family=sm.families.InverseGaussian(link=sm.families.links.InverseSquared()),
        )
        sm_result = sm_model.fit()

        assert jnp.allclose(glmax_result.params.beta, jnp.array(sm_result.params), atol=1e-4), (
            f"glmax beta {glmax_result.params.beta} != statsmodels {sm_result.params}"
        )


# ---------------------------------------------------------------------------
# Binomial numerics (n_trials > 1)
# ---------------------------------------------------------------------------


class TestBinomial:
    def test_default_n_trials_is_1(self):
        assert Binomial().n_trials == 1

    def test_n_trials_is_static(self):
        """n_trials must be a static field — different values cause recompilation, not traces."""
        import equinox as eqx

        b = Binomial(n_trials=10)
        arrays, static = eqx.partition(b, eqx.is_array)
        assert b.n_trials not in jax.tree_util.tree_leaves(arrays)

    def test_n_trials_stored_on_instance(self):
        assert Binomial(n_trials=5).n_trials == 5
        assert Binomial(n_trials=20).n_trials == 20

    @pytest.mark.parametrize("n_trials", [1, 5, 10, 50])
    def test_negloglikelihood_finite_for_valid_counts(self, n_trials):
        f = Binomial(n_trials=n_trials)
        y = jnp.array([0.0, n_trials // 2, n_trials], dtype=jnp.float64)
        eta = jnp.zeros(3)
        nll = f.negloglikelihood(y, eta)
        assert nll.shape == y.shape
        assert jnp.all(jnp.isfinite(nll))

    def test_nll_n1_matches_bernoulli_when_n_trials_1(self):
        """For n_trials=1, NLL must equal the Bernoulli NLL."""
        import jax.scipy.stats as jss

        f = Binomial(n_trials=1)
        y = jnp.array([0.0, 1.0, 0.0, 1.0])
        eta = jnp.array([0.5, -0.3, 1.2, -0.8])
        mu = f.glink.inverse(eta)
        expected = -jss.bernoulli.logpmf(y, mu)
        assert jnp.allclose(f.negloglikelihood(y, eta), expected, atol=1e-10)

    @pytest.mark.parametrize("n_trials", [5, 10, 25])
    def test_fit_converges_for_n_trials(self, n_trials):
        """Fit with n_trials>1 must converge and produce finite betas."""
        key = jr.PRNGKey(42 + n_trials)
        key_X, key_y = jr.split(key)
        n = 100
        X = jnp.concatenate([jnp.ones((n, 1)), jr.normal(key_X, (n, 2))], axis=1)
        true_eta = X @ jnp.array([0.2, 0.5, -0.3])
        prob = jax.nn.sigmoid(true_eta)
        counts = jr.binomial(key_y, n=n_trials, p=prob, shape=(n,)).astype(jnp.float64)

        result = glmax.fit(Binomial(n_trials=n_trials), X, counts)

        assert jnp.all(jnp.isfinite(result.params.beta))
        assert bool(result.converged)

    def test_fit_mu_is_count_scale_for_grouped_binomial(self):
        family = Binomial(n_trials=10)
        X = jnp.ones((5, 1))
        y = jnp.array([2.0, 4.0, 5.0, 6.0, 8.0])

        result = glmax.fit(family, X, y)
        prob = family.glink.inverse(result.eta)

        assert jnp.allclose(result.mu, family.n_trials * prob)
        assert jnp.all(result.mu >= 0.0)
        assert jnp.all(result.mu <= family.n_trials)

    def test_predict_returns_count_scale_for_grouped_binomial(self):
        family = Binomial(n_trials=10)
        X = jnp.ones((5, 1))
        y = jnp.array([2.0, 4.0, 5.0, 6.0, 8.0])

        result = glmax.fit(family, X, y)
        prediction = glmax.predict(family, result.params, X)
        prob = family.glink.inverse(X @ result.params.beta)

        assert jnp.allclose(prediction, result.mu)
        assert jnp.allclose(prediction, family.n_trials * prob)
        assert jnp.all(prediction >= 0.0)
        assert jnp.all(prediction <= family.n_trials)

    def test_grouped_binomial_diagnostics_use_count_scale_mu(self):
        family = Binomial(n_trials=10)
        X = jnp.ones((5, 1))
        y = jnp.array([2.0, 4.0, 5.0, 6.0, 8.0])

        result = glmax.fit(family, X, y)
        pearson = glmax.check(result, diagnostic=glmax.PearsonResidual())
        deviance = glmax.check(result, diagnostic=glmax.DevianceResidual())
        gof = glmax.check(result)
        prob = result.mu / family.n_trials
        compl = family.n_trials - y
        expected_variance = result.mu * (1.0 - prob)
        expected_deviance_contribs = 2.0 * (
            xlogy(y, y)
            + xlogy(compl, compl)
            - family.n_trials * jnp.log(family.n_trials)
            - xlogy(y, prob)
            - xlogy(compl, 1.0 - prob)
        )
        expected_deviance = jnp.sign(y - result.mu) * jnp.sqrt(jnp.clip(expected_deviance_contribs, min=0.0))

        assert jnp.allclose(pearson, (y - result.mu) / jnp.sqrt(expected_variance))
        assert jnp.allclose(deviance, expected_deviance)
        assert jnp.allclose(gof.pearson_chi2, jnp.sum((y - result.mu) ** 2 / expected_variance))
        assert jnp.allclose(gof.deviance, jnp.sum(expected_deviance_contribs))
