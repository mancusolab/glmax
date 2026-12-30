# pattern: Imperative Shell

import importlib
import warnings

from typing import ClassVar

import numpy as np
import pytest
import statsmodels.api as sm

from numpy.testing import assert_allclose
from statsmodels.genmod.families import links as sm_links
from statsmodels.tools.sm_exceptions import DomainWarning

import equinox as eqx
import jax.nn
import jax.numpy as jnp
import jax.random as jr
import lineax as lx

from jax import Array

import glmax

from glmax import AbstractFitter, FitResult, FittedGLM, InferenceResult, Params
from glmax._fit import IRLSFitter
from glmax._fit.irls import _cold_start
from glmax.family import Binomial, Gamma, Gaussian, NegativeBinomial, Poisson
from glmax.family.dist import ExponentialDispersionFamily
from glmax.family.links import (
    CauchitLink,
    CLogLogLink,
    IdentityLink,
    InverseLink,
    LogitLink,
    LogLink,
    LogLogLink,
    PowerLink,
    ProbitLink,
    SqrtLink,
)
from glmax.family.utils import t_cdf


def _make_fit_result() -> FitResult:
    return FitResult(
        params=Params(beta=jnp.array([1.0]), disp=jnp.array(0.0), aux=jnp.array(0.25)),
        X=jnp.array([[1.0], [1.0]]),
        y=jnp.array([1.0, 1.0]),
        eta=jnp.array([1.0, 1.0]),
        mu=jnp.array([1.0, 1.0]),
        glm_wt=jnp.array([1.0, 1.0]),
        converged=jnp.array(True),
        num_iters=jnp.array(1),
        objective=jnp.array(0.0),
        objective_delta=jnp.array(-1e-4),
        score_residual=jnp.array([0.0, 0.0]),
    )


class _CanonicalWarmStartFamily(ExponentialDispersionFamily):
    glink: IdentityLink = IdentityLink()
    _links: ClassVar[list[type[IdentityLink]]] = [IdentityLink]
    _bounds: ClassVar[tuple[float, float]] = (-jnp.inf, jnp.inf)
    is_discrete: ClassVar[bool] = False

    def negloglikelihood(self, y, eta, disp=1.0, aux=None):
        del aux
        resid = jnp.asarray(y) - jnp.asarray(eta)
        safe_disp = jnp.maximum(jnp.asarray(disp), jnp.asarray(1.0))
        return jnp.square(resid) / safe_disp + safe_disp

    def variance(self, mu, disp=1.0, aux=None):
        del aux
        safe_disp = jnp.maximum(jnp.asarray(disp), jnp.asarray(1.0))
        return jnp.ones_like(jnp.asarray(mu)) * safe_disp

    def sample(self, key, eta, disp=1.0, aux=None):
        del key, disp, aux
        return jnp.asarray(eta)

    def cdf(self, y, mu, disp=1.0, aux=None):
        del disp, aux
        return jax.nn.sigmoid(jnp.asarray(y) - jnp.asarray(mu))

    def deviance_contribs(self, y, mu, disp=1.0, aux=None):
        del disp, aux
        return jnp.square(jnp.asarray(y) - jnp.asarray(mu))

    def update_nuisance(self, X, y, eta, disp, step_size=1.0, aux=None):
        del X, y, eta, step_size
        new_disp = jnp.maximum(jnp.asarray(disp), jnp.asarray(1.0))
        new_aux = jnp.maximum(jnp.asarray(aux), jnp.asarray(0.25)) if aux is not None else jnp.asarray(0.25)
        return new_disp, new_aux

    def init_nuisance(self):
        return jnp.asarray(1.0), jnp.asarray(0.25)


class _NonIdempotentCanonicalWarmStartFamily(ExponentialDispersionFamily):
    glink: IdentityLink = IdentityLink()
    _links: ClassVar[list[type[IdentityLink]]] = [IdentityLink]
    _bounds: ClassVar[tuple[float, float]] = (-jnp.inf, jnp.inf)
    is_discrete: ClassVar[bool] = False

    def negloglikelihood(self, y, eta, disp=1.0, aux=None):
        del aux
        resid = jnp.asarray(y) - jnp.asarray(eta)
        safe_disp = jnp.asarray(disp)
        return jnp.square(resid) / safe_disp + safe_disp

    def variance(self, mu, disp=1.0, aux=None):
        del aux
        safe_disp = jnp.asarray(disp)
        return jnp.ones_like(jnp.asarray(mu)) * safe_disp

    def sample(self, key, eta, disp=1.0, aux=None):
        del key, disp, aux
        return jnp.asarray(eta)

    def cdf(self, y, mu, disp=1.0, aux=None):
        del disp, aux
        return jax.nn.sigmoid(jnp.asarray(y) - jnp.asarray(mu))

    def deviance_contribs(self, y, mu, disp=1.0, aux=None):
        del disp, aux
        return jnp.square(jnp.asarray(y) - jnp.asarray(mu))

    def update_nuisance(self, X, y, eta, disp, step_size=1.0, aux=None):
        del X, y, eta, step_size
        disp_array = jnp.asarray(disp)
        new_disp = jnp.where(disp_array < 1.0, jnp.asarray(1.0), jnp.asarray(2.0))
        aux_array = jnp.asarray(aux) if aux is not None else jnp.asarray(0.0)
        new_aux = jnp.where(aux_array < 1.0, jnp.asarray(1.0), jnp.asarray(2.0))
        return new_disp, new_aux

    def init_nuisance(self):
        return jnp.asarray(1.0), jnp.asarray(2.0)


class _AuxSensitiveIRLSFamily(ExponentialDispersionFamily):
    glink: IdentityLink = IdentityLink()
    _links: ClassVar[list[type[IdentityLink]]] = [IdentityLink]
    _bounds: ClassVar[tuple[float, float]] = (-jnp.inf, jnp.inf)
    is_discrete: ClassVar[bool] = False

    def negloglikelihood(self, y, eta, disp=1.0, aux=None):
        del disp
        alpha = jnp.asarray(0.5) if aux is None else jnp.asarray(aux)
        resid = jnp.asarray(y) - jnp.asarray(eta)
        return jnp.square(resid) / alpha + alpha

    def variance(self, mu, disp=1.0, aux=None):
        del disp
        alpha = jnp.asarray(0.5) if aux is None else jnp.asarray(aux)
        return jnp.ones_like(jnp.asarray(mu)) * alpha

    def sample(self, key, eta, disp=1.0, aux=None):
        del key, disp
        alpha = jnp.asarray(0.5) if aux is None else jnp.asarray(aux)
        return jnp.asarray(eta) + alpha

    def cdf(self, y, mu, disp=1.0, aux=None):
        del disp, aux
        return jax.nn.sigmoid(jnp.asarray(y) - jnp.asarray(mu))

    def deviance_contribs(self, y, mu, disp=1.0, aux=None):
        del disp, aux
        return jnp.square(jnp.asarray(y) - jnp.asarray(mu))

    def update_nuisance(self, X, y, eta, disp, step_size=1.0, aux=None):
        del X, y, eta, disp, step_size
        return jnp.asarray(1.0), aux

    def init_nuisance(self):
        return jnp.asarray(1.0), jnp.asarray(0.5)


def test_fit_passes_grammar_nouns_to_custom_fitter() -> None:
    seen: dict[str, object] = {}
    expected = _make_fit_result()
    current_fitted_glm_type = importlib.import_module("glmax._fit").FittedGLM

    class RecordingFitter(AbstractFitter, strict=True):
        solver: lx.AbstractLinearSolver = lx.Cholesky()
        step_size: float = 1.0
        tol: float = 1e-3
        max_iter: int = 1000

        def fit(
            self,
            family: ExponentialDispersionFamily,
            X: Array,
            y: Array,
            offset: Array,
            *,
            init: Params | None = None,
        ) -> FitResult:
            seen["family"] = family
            seen["X"] = X
            seen["y"] = y
            seen["init"] = init
            return expected

    family = Gaussian()
    X = jnp.ones((2, 1))
    y = jnp.ones(2)
    init = Params(beta=jnp.zeros(1), disp=jnp.array(0.0), aux=None)

    result = glmax.fit(family, X, y, init=init, fitter=RecordingFitter())

    assert isinstance(result, current_fitted_glm_type)
    assert bool(eqx.tree_equal(result.result, expected))
    assert isinstance(seen["family"], ExponentialDispersionFamily)
    assert isinstance(seen["X"], jnp.ndarray)
    assert isinstance(seen["y"], jnp.ndarray)
    assert isinstance(seen["init"], Params)
    assert seen["init"]._fields == ("beta", "disp", "aux")


def test_fit_rejects_non_fitresult_from_custom_fitter() -> None:
    class BadFitter(AbstractFitter, strict=True):
        solver: lx.AbstractLinearSolver = lx.Cholesky()
        step_size: float = 1.0
        tol: float = 1e-3
        max_iter: int = 1000

        def fit(
            self,
            family: ExponentialDispersionFamily,
            X: Array,
            y: Array,
            offset: Array,
            *,
            init: Params | None = None,
        ) -> object:
            del family, X, y, offset, init
            return object()

    family = Gaussian()
    X = jnp.ones((2, 1))
    y = jnp.ones(2)

    with pytest.raises(TypeError, match="FitResult"):
        glmax.fit(family, X, y, fitter=BadFitter())


_DEFAULT_X = jnp.array([[0.0], [1.0], [2.0], [3.0]])
# Gamma uses InverseLink (eta = 1/mu); X must not include zero to avoid eta=0 at init.
_GAMMA_X = jnp.array([[1.0], [2.0], [3.0], [4.0]])
_INTERCEPT_ONLY_X = jnp.ones((5, 1))
_BINOMIAL_INTERCEPT_ONLY_X = jnp.ones((6, 1))
_VALID_LINK_COMBINATION_CASES = [
    pytest.param(
        Gaussian(IdentityLink()),
        _INTERCEPT_ONLY_X,
        jnp.array([0.8, 1.0, 1.1, 1.3, 1.6]),
        id="gaussian-identity-link",
    ),
    pytest.param(
        Gaussian(LogLink()),
        _INTERCEPT_ONLY_X,
        jnp.array([0.8, 1.0, 1.1, 1.3, 1.6]),
        id="gaussian-log-link",
    ),
    pytest.param(
        Gaussian(PowerLink(0.5)),
        _INTERCEPT_ONLY_X,
        jnp.array([0.8, 1.0, 1.1, 1.3, 1.6]),
        id="gaussian-power-link",
    ),
    pytest.param(
        Poisson(IdentityLink()),
        _INTERCEPT_ONLY_X,
        jnp.array([1.0, 2.0, 3.0, 2.0, 1.0]),
        id="poisson-identity-link",
    ),
    pytest.param(
        Poisson(LogLink()),
        _INTERCEPT_ONLY_X,
        jnp.array([1.0, 2.0, 3.0, 2.0, 1.0]),
        id="poisson-log-link",
    ),
    pytest.param(
        Poisson(SqrtLink()),
        _INTERCEPT_ONLY_X,
        jnp.array([1.0, 2.0, 3.0, 2.0, 1.0]),
        id="poisson-sqrt-link",
    ),
    pytest.param(
        Binomial(LogitLink()),
        _BINOMIAL_INTERCEPT_ONLY_X,
        jnp.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
        id="binomial-logit-link",
    ),
    pytest.param(
        Binomial(IdentityLink()),
        _BINOMIAL_INTERCEPT_ONLY_X,
        jnp.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
        id="binomial-identity-link",
    ),
    pytest.param(
        Binomial(LogLink()),
        _BINOMIAL_INTERCEPT_ONLY_X,
        jnp.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
        id="binomial-log-link",
    ),
    pytest.param(
        Binomial(ProbitLink()),
        _BINOMIAL_INTERCEPT_ONLY_X,
        jnp.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
        id="binomial-probit-link",
    ),
    pytest.param(
        Binomial(CLogLogLink()),
        _BINOMIAL_INTERCEPT_ONLY_X,
        jnp.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
        id="binomial-cloglog-link",
    ),
    pytest.param(
        Binomial(LogLogLink()),
        _BINOMIAL_INTERCEPT_ONLY_X,
        jnp.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
        id="binomial-loglog-link",
    ),
    pytest.param(
        Binomial(CauchitLink()),
        _BINOMIAL_INTERCEPT_ONLY_X,
        jnp.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
        id="binomial-cauchit-link",
    ),
    pytest.param(
        NegativeBinomial(IdentityLink()),
        _INTERCEPT_ONLY_X,
        jnp.array([1.0, 2.0, 4.0, 3.0, 2.0]),
        id="negative-binomial-identity-link",
    ),
    pytest.param(
        NegativeBinomial(LogLink()),
        _INTERCEPT_ONLY_X,
        jnp.array([1.0, 2.0, 4.0, 3.0, 2.0]),
        id="negative-binomial-log-link",
    ),
    pytest.param(
        NegativeBinomial(PowerLink(0.5)),
        _INTERCEPT_ONLY_X,
        jnp.array([1.0, 2.0, 4.0, 3.0, 2.0]),
        id="negative-binomial-power-link",
    ),
    pytest.param(
        Gamma(IdentityLink()),
        _INTERCEPT_ONLY_X,
        jnp.array([0.8, 1.0, 1.5, 2.0, 2.4]),
        id="gamma-identity-link",
    ),
    pytest.param(
        Gamma(InverseLink()),
        _INTERCEPT_ONLY_X,
        jnp.array([0.8, 1.0, 1.5, 2.0, 2.4]),
        id="gamma-inverse-link",
    ),
    pytest.param(
        Gamma(LogLink()),
        _INTERCEPT_ONLY_X,
        jnp.array([0.8, 1.0, 1.5, 2.0, 2.4]),
        id="gamma-log-link",
    ),
]


def _assert_canonical_params_for_family(family, params: Params) -> None:
    assert params._fields == ("beta", "disp", "aux")
    assert params.beta.ndim == 1
    assert jnp.asarray(params.disp).shape == ()

    if isinstance(family, NegativeBinomial):
        assert jnp.allclose(params.disp, jnp.array(1.0))
        assert params.aux is not None
        assert float(jnp.asarray(params.aux)) > 0.0
        return

    assert params.aux is None
    if isinstance(family, Gaussian):
        assert float(jnp.asarray(params.disp)) > 0.0
    else:
        assert jnp.allclose(params.disp, jnp.array(1.0))


def _statsmodels_result_for_fitted(fitted: FittedGLM):
    family = fitted.family
    glink = family.glink
    scale = float(np.asarray(fitted.params.disp))
    aux = None if fitted.params.aux is None else float(np.asarray(fitted.params.aux))

    if isinstance(family, Gaussian):
        if isinstance(glink, IdentityLink):
            sm_family = sm.families.Gaussian(link=sm_links.Identity())
        elif isinstance(glink, LogLink):
            sm_family = sm.families.Gaussian(link=sm_links.Log())
        else:
            sm_family = sm.families.Gaussian(
                link=sm_links.Power(power=float(np.asarray(glink.power))),
                check_link=False,
            )
    elif isinstance(family, Poisson):
        if isinstance(glink, IdentityLink):
            sm_family = sm.families.Poisson(link=sm_links.Identity())
        elif isinstance(glink, SqrtLink):
            sm_family = sm.families.Poisson(link=sm_links.Sqrt())
        else:
            sm_family = sm.families.Poisson(link=sm_links.Log())
    elif isinstance(family, Binomial):
        if isinstance(glink, LogitLink):
            sm_family = sm.families.Binomial(link=sm_links.Logit())
        elif isinstance(glink, ProbitLink):
            sm_family = sm.families.Binomial(link=sm_links.Probit())
        elif isinstance(glink, CLogLogLink):
            sm_family = sm.families.Binomial(link=sm_links.CLogLog())
        elif isinstance(glink, LogLogLink):
            sm_family = sm.families.Binomial(link=sm_links.LogLog())
        elif isinstance(glink, CauchitLink):
            sm_family = sm.families.Binomial(link=sm_links.Cauchy())
        elif isinstance(glink, LogLink):
            sm_family = sm.families.Binomial(link=sm_links.Log())
        else:
            sm_family = sm.families.Binomial(link=sm_links.Identity())
    elif isinstance(family, Gamma):
        if isinstance(glink, InverseLink):
            sm_family = sm.families.Gamma(link=sm_links.InversePower())
        elif isinstance(glink, LogLink):
            sm_family = sm.families.Gamma(link=sm_links.Log())
        else:
            sm_family = sm.families.Gamma(link=sm_links.Identity())
    elif isinstance(family, NegativeBinomial):
        if isinstance(glink, LogLink):
            sm_link = sm_links.Log()
        elif isinstance(glink, IdentityLink):
            sm_link = sm_links.Identity()
        else:
            sm_link = sm_links.Power(power=float(np.asarray(glink.power)))
        sm_family = sm.families.NegativeBinomial(alpha=aux, link=sm_link)
    else:
        raise TypeError(f"Unsupported statsmodels reference family: {type(family).__name__}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DomainWarning)
        return sm.GLM(np.asarray(fitted.y), np.asarray(fitted.X), family=sm_family).fit(scale=scale)


def _statsmodels_expected_pvalues(fitted: FittedGLM, sm_result) -> np.ndarray:
    if isinstance(fitted.family, Gaussian):
        df = fitted.X.shape[0] - fitted.params.beta.shape[0]
        return np.asarray(2.0 * t_cdf(-jnp.abs(jnp.asarray(sm_result.tvalues)), df))
    return np.asarray(sm_result.pvalues)


@pytest.mark.parametrize(
    ("family", "X", "y"),
    [
        (Gaussian(), _DEFAULT_X, jnp.array([0.2, 1.1, 2.0, 3.3])),
        (Poisson(), _DEFAULT_X, jnp.array([0.0, 1.0, 1.0, 2.0])),
        (Binomial(), _DEFAULT_X, jnp.array([0.0, 1.0, 0.0, 1.0])),
        (NegativeBinomial(), _DEFAULT_X, jnp.array([0.0, 1.0, 2.0, 4.0])),
        (Gamma(), _GAMMA_X, jr.gamma(jr.PRNGKey(1), 2.0, shape=(4,))),
    ],
)
def test_default_fitter_returns_canonical_fitresult_for_supported_families(family, X, y) -> None:
    current_fitted_glm_type = importlib.import_module("glmax._fit").FittedGLM

    result = glmax.fit(family, X, y)

    assert isinstance(result, current_fitted_glm_type)
    assert result.params.beta.shape == (1,)
    assert result.eta.shape == y.shape
    assert result.mu.shape == y.shape
    assert result.glm_wt.shape == y.shape
    assert result.score_residual.shape == y.shape
    _assert_canonical_params_for_family(family, result.params)


@pytest.mark.parametrize(("family", "X", "y"), _VALID_LINK_COMBINATION_CASES)
def test_fit_and_infer_succeed_across_all_supported_family_link_combinations(family, X, y) -> None:
    fitted = glmax.fit(family, X, y)
    inferred = glmax.infer(fitted)

    assert isinstance(fitted, FittedGLM)
    assert bool(fitted.converged)
    assert fitted.params.beta.shape == (1,)
    assert fitted.eta.shape == y.shape
    assert fitted.mu.shape == y.shape
    assert fitted.glm_wt.shape == y.shape
    assert fitted.score_residual.shape == y.shape
    assert jnp.all(jnp.isfinite(fitted.params.beta))
    assert bool(jnp.isfinite(fitted.params.disp))
    assert jnp.all(jnp.isfinite(fitted.eta))
    assert jnp.all(jnp.isfinite(fitted.mu))
    assert jnp.all(jnp.isfinite(fitted.glm_wt))
    assert jnp.all(jnp.isfinite(fitted.score_residual))
    assert bool(jnp.isfinite(fitted.objective))
    assert bool(jnp.isfinite(fitted.objective_delta))
    _assert_canonical_params_for_family(family, fitted.params)

    if isinstance(family, NegativeBinomial):
        assert fitted.params.aux is not None
        assert bool(jnp.isfinite(fitted.params.aux))
    else:
        assert fitted.params.aux is None

    assert isinstance(inferred, InferenceResult)
    assert bool(eqx.tree_equal(inferred.params, fitted.params))
    _assert_canonical_params_for_family(family, inferred.params)
    assert inferred.se.shape == fitted.params.beta.shape
    assert inferred.stat.shape == fitted.params.beta.shape
    assert inferred.p.shape == fitted.params.beta.shape
    assert jnp.all(jnp.isfinite(inferred.se))
    assert jnp.all(jnp.isfinite(inferred.stat))
    assert jnp.all(jnp.isfinite(inferred.p))
    assert jnp.all((inferred.p >= 0.0) & (inferred.p <= 1.0))


@pytest.mark.parametrize(("family", "X", "y"), _VALID_LINK_COMBINATION_CASES)
def test_fit_and_infer_match_statsmodels_across_all_supported_family_link_combinations(family, X, y) -> None:
    fitted = glmax.fit(family, X, y)
    inferred = glmax.infer(fitted)
    sm_result = _statsmodels_result_for_fitted(fitted)
    sm_p = _statsmodels_expected_pvalues(fitted, sm_result)

    assert_allclose(np.asarray(fitted.params.beta), np.asarray(sm_result.params), rtol=1e-4, atol=1e-5)
    assert_allclose(np.asarray(inferred.se), np.asarray(sm_result.bse), rtol=1e-4, atol=1e-5)
    assert_allclose(np.asarray(inferred.stat), np.asarray(sm_result.tvalues), rtol=1e-4, atol=1e-5)
    assert_allclose(np.asarray(inferred.p), sm_p, rtol=1e-4, atol=1e-5)


def test_fit_boundary_rejects_raw_data_and_non_params_init() -> None:
    with pytest.raises(TypeError, match="ExponentialDispersionFamily"):
        glmax.fit(object(), jnp.ones((3, 1)), jnp.ones(3))

    with pytest.raises(TypeError, match="Params"):
        glmax.fit(Gaussian(), jnp.ones((3, 1)), jnp.ones(3), init=jnp.zeros(1))


@pytest.mark.parametrize(
    ("family", "aux", "expected_disp", "expected_aux"),
    [
        (Gaussian(), 0.2, 7.0, None),
        (Gamma(), 0.2, 7.0, None),
        (Poisson(), 0.2, 1.0, None),
        (Binomial(), 0.2, 1.0, None),
        (NegativeBinomial(), None, 1.0, 0.1),
        (NegativeBinomial(), 0.2, 1.0, 0.2),
    ],
)
def test_fit_prepares_nuisance_warm_start_before_custom_fitter(family, aux, expected_disp, expected_aux) -> None:
    seen = {"called": False}

    class RecordingFitter(AbstractFitter, strict=True):
        solver: lx.AbstractLinearSolver = lx.Cholesky()
        step_size: float = 1.0
        tol: float = 1e-3
        max_iter: int = 1000

        def fit(
            self,
            family: ExponentialDispersionFamily,
            X: Array,
            y: Array,
            offset: Array,
            *,
            init: Params | None = None,
        ) -> FitResult:
            del family, X, y, offset
            seen["called"] = True
            assert init is not None
            return FitResult(
                params=init,
                X=jnp.array([[1.0], [1.0]]),
                y=jnp.array([1.0, 1.0]),
                eta=jnp.array([1.0, 1.0]),
                mu=jnp.array([1.0, 1.0]),
                glm_wt=jnp.array([1.0, 1.0]),
                converged=jnp.array(True),
                num_iters=jnp.array(1),
                objective=jnp.array(0.0),
                objective_delta=jnp.array(-1e-4),
                score_residual=jnp.array([0.0, 0.0]),
            )

    X = jnp.ones((3, 1))
    y = jnp.ones(3)
    init = Params(beta=jnp.zeros(1), disp=jnp.array(7.0), aux=None if aux is None else jnp.array(aux))

    result = glmax.fit(family, X, y, init=init, fitter=RecordingFitter())

    assert isinstance(result, FittedGLM)
    assert seen["called"]
    assert type(result.params) is Params
    assert result.params.aux == expected_aux
    assert result.params.disp == expected_disp


def test_fitter_is_abstract_equinox_model() -> None:
    assert issubclass(AbstractFitter, eqx.Module)

    with pytest.raises(TypeError):
        AbstractFitter()


def test_canonical_fit_supports_non_default_solver_path() -> None:
    X = jnp.array([[1.0, 0.5], [1.0, 1.5], [1.0, 2.0], [1.0, 3.0]])
    y = jnp.array([0.8, 1.7, 2.1, 2.9])

    result = glmax.fit(Gaussian(), X, y, fitter=IRLSFitter(solver=lx.QR()))

    assert isinstance(result, FittedGLM)
    assert result.params.beta.shape == (2,)
    assert bool(result.converged)
    assert jnp.all(jnp.isfinite(result.params.beta))


def test_default_fitter_applies_offset_to_linear_predictor() -> None:
    X = jnp.array([[1.0, 2.0], [3.0, 4.0], [0.5, -1.0]])
    y = jnp.array([1.0, 0.0, 1.0])
    offset = jnp.array([0.2, 0.1, 0.3])
    init = Params(beta=jnp.array([0.4, -0.1]), disp=jnp.array(0.7), aux=None)

    with_offset = glmax.fit(Gaussian(), X, y, offset=offset, init=init)
    without_offset = glmax.fit(Gaussian(), X, y, init=init)

    assert isinstance(with_offset, FittedGLM)
    assert jnp.allclose(with_offset.eta, X @ with_offset.beta + offset)
    assert not jnp.allclose(with_offset.eta, without_offset.eta)
    assert with_offset.params.aux is None


def test_irls_fitter_canonicalizes_supported_warm_start_params() -> None:
    family = _CanonicalWarmStartFamily()
    X = jnp.array([[1.0], [2.0], [3.0], [4.0]])
    y = jnp.array([1.2, 1.9, 3.1, 4.0])
    offset = jnp.zeros_like(y)
    raw_init = Params(beta=jnp.array([0.1]), disp=jnp.array(0.7), aux=jnp.array(0.1))
    canonical_init = Params(beta=jnp.array([0.1]), disp=jnp.array(1.0), aux=jnp.array(0.25))

    raw_result = IRLSFitter().fit(family, X, y, offset, init=raw_init)
    canonical_result = IRLSFitter().fit(family, X, y, offset, init=canonical_init)

    assert jnp.allclose(raw_result.params.disp, canonical_result.params.disp)
    assert jnp.allclose(raw_result.params.aux, canonical_result.params.aux)
    assert jnp.allclose(raw_result.objective, canonical_result.objective)


def test_public_fit_matches_single_canonicalization_reference_for_non_idempotent_warm_starts() -> None:
    family = _NonIdempotentCanonicalWarmStartFamily()
    X = jnp.array([[1.0], [2.0], [3.0], [4.0]])
    y = jnp.array([1.2, 1.9, 3.1, 4.0])
    seed = Params(beta=jnp.array([0.1]), disp=jnp.array(0.7), aux=jnp.array(2.0))

    expected = IRLSFitter().fit(family, X, y, jnp.zeros_like(y), init=seed)
    first = glmax.fit(family, X, y, init=seed)
    inferred = glmax.infer(first)
    second = glmax.fit(family, X, y, init=first.params)

    assert jnp.allclose(first.glm_wt, expected.glm_wt)
    assert jnp.allclose(first.objective, expected.objective)
    assert jnp.allclose(first.params.disp, expected.params.disp)
    assert jnp.allclose(first.params.aux, expected.params.aux)
    assert jnp.allclose(second.params.disp, first.params.disp)
    assert jnp.allclose(second.params.aux, first.params.aux)
    assert jnp.allclose(inferred.params.disp, first.params.disp)
    assert jnp.allclose(inferred.params.aux, first.params.aux)


@pytest.mark.parametrize("fitter", [IRLSFitter(max_iter=0), glmax.NewtonFitter(max_iter=0)])
@pytest.mark.parametrize("path", ["direct", "public", "delegated"])
def test_family_initializes_warm_start_once(fitter, path) -> None:
    class WarmStartFamily(_AuxSensitiveIRLSFamily):
        def init_nuisance_from(self, disp, aux=None):
            # A second initialization would increment the seed twice.
            return jnp.array(1.0), jnp.array(0.0) if aux is None else aux + 1.0

    class DelegatingFitter(AbstractFitter, strict=True):
        wrapped: AbstractFitter
        solver: lx.AbstractLinearSolver = lx.Cholesky()
        step_size: float = 1.0
        tol: float = 1e-3
        max_iter: int = 0

        def fit(self, family, X, y, offset, *, init=None):
            return self.wrapped.fit(family, X, y, offset, init=init)

    family = WarmStartFamily()
    X = jnp.ones((3, 1))
    y = jnp.array([1.0, 2.0, 3.0])
    init = Params(jnp.array([1.0]), jnp.array(7.0), jnp.array(2.0))
    if path == "direct":
        result = fitter.fit(family, X, y, jnp.zeros_like(y), init=init)
    else:
        if path == "delegated":
            fitter = DelegatingFitter(fitter)
        result = glmax.fit(family, X, y, init=init, fitter=fitter)
    assert result.params.disp == 1.0
    assert result.params.aux == 3.0


def test_warm_start_accepts_legacy_nuisance_defaults_with_optional_argument() -> None:
    class LegacyFamily(_AuxSensitiveIRLSFamily):
        def init_nuisance(self, default=0.5):
            return jnp.array(1.0), jnp.array(default)

    init = Params(jnp.zeros(1), jnp.array(7.0), None)
    result = glmax.fit(LegacyFamily(), jnp.ones((3, 1)), jnp.ones(3), init=init, fitter=IRLSFitter(max_iter=0))
    assert result.params.disp == 7.0
    assert result.params.aux == 0.5


def test_default_fitter_initializes_aux_for_aux_aware_families() -> None:
    X = jnp.array([[1.0], [1.0], [1.0]])
    y = jnp.array([1.0, 2.0, 3.0])

    result = glmax.fit(_AuxSensitiveIRLSFamily(), X, y)

    assert isinstance(result, FittedGLM)
    assert jnp.allclose(result.params.disp, jnp.array(1.0))
    assert result.params.aux is not None
    assert jnp.allclose(result.params.aux, jnp.array(0.5))


def test_irls_fitter_threads_aux_through_kernel_state() -> None:
    family = _AuxSensitiveIRLSFamily()
    X = jnp.array([[1.0], [1.0], [1.0]])
    y = jnp.array([1.0, 2.0, 3.0])
    offset = jnp.zeros_like(y)
    small_aux = Params(beta=jnp.array([0.0]), disp=jnp.array(1.0), aux=jnp.array(0.5))
    large_aux = Params(beta=jnp.array([0.0]), disp=jnp.array(1.0), aux=jnp.array(2.0))

    small_fit = IRLSFitter().fit(family, X, y, offset, init=small_aux)
    large_fit = IRLSFitter().fit(family, X, y, offset, init=large_aux)

    assert jnp.allclose(small_fit.params.aux, small_aux.aux)
    assert jnp.allclose(large_fit.params.aux, large_aux.aux)
    assert not jnp.allclose(small_fit.glm_wt, large_fit.glm_wt)
    assert not jnp.allclose(small_fit.objective, large_fit.objective)


def test_negative_binomial_fit_glm_weights_match_final_auxiliary_parameter() -> None:
    family = NegativeBinomial()

    fitted = glmax.fit(family, _DEFAULT_X, jnp.array([0.0, 1.0, 2.0, 4.0]))
    _, _, expected_weight = family.calc_weight(fitted.eta, fitted.params.disp, fitted.params.aux)

    assert fitted.params.aux is not None
    assert jnp.allclose(fitted.glm_wt, expected_weight, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize(
    ("family", "y"),
    [
        (Gaussian(), jnp.array([0.1, 1.0, 2.1, 2.9, 4.2])),
        (Poisson(), jnp.array([0.0, 1.0, 1.0, 2.0, 3.0])),
        (Binomial(), jnp.array([0.0, 0.0, 1.0, 1.0, 1.0])),
        (NegativeBinomial(), jnp.array([0.0, 1.0, 2.0, 1.0, 4.0])),
    ],
)
def test_all_families_succeed_with_default_fitter(family, y) -> None:
    X = jnp.array([[0.0], [1.0], [2.0], [3.0], [4.0]])
    result = glmax.fit(family, X, y)

    assert isinstance(result, FittedGLM)
    assert isinstance(result.params, Params)
    assert result.score_residual.shape == (y.shape[0],)
    assert bool(jnp.isfinite(result.objective))
    assert bool(jnp.isfinite(result.objective_delta))
    _assert_canonical_params_for_family(family, result.params)


def test_single_feature_beta_shape_roundtrip() -> None:
    X = jnp.array([[1.0], [2.0], [3.0], [4.0]])
    y = jnp.array([1.2, 1.9, 3.1, 4.0])

    first = glmax.fit(Gaussian(), X, y)
    assert first.beta.shape == (1,)

    second = glmax.fit(Gaussian(), X, y, init=first.params)
    assert second.beta.shape == (1,)
    assert jnp.allclose(second.params.disp, first.params.disp)
    assert second.params.aux is None


def test_fit_rejects_offset_that_would_broadcast_across_samples() -> None:
    X = jnp.array([[0.0], [1.0], [2.0], [3.0]])
    y = jnp.array([0.2, 0.9, 2.2, 2.8])

    with pytest.raises(ValueError, match="offset"):
        glmax.fit(Gaussian(), X, y, offset=jnp.ones((1,)))


def test_fit_accepts_scalar_offset() -> None:
    X = jnp.array([[0.0], [1.0], [2.0], [3.0]])
    y = jnp.array([0.2, 0.9, 2.2, 2.8])

    result = glmax.fit(Gaussian(), X, y, offset=jnp.array(0.1))

    assert result.eta.shape == y.shape


def test_fit_is_filter_vmappable_over_y() -> None:
    key1, key2 = jr.split(jr.key(0))
    n, batch = 30, 4
    X = jnp.column_stack([jnp.ones(n), jr.normal(key1, (n,))])
    ys = jr.normal(key2, (batch, n))

    fitted = eqx.filter_vmap(lambda y: glmax.fit(Gaussian(), X, y))(ys)

    assert fitted.params.beta.shape == (batch, 2)
    assert fitted.eta.shape == (batch, n)
    assert bool(jnp.all(fitted.converged))


def test_fit_is_filter_vmappable_over_x_and_y() -> None:
    key1, key2 = jr.split(jr.key(0))
    n, batch = 30, 4
    X = jnp.column_stack([jnp.ones(n), jr.normal(key1, (n,))])
    Xs = jnp.broadcast_to(X, (batch, n, 2))
    ys = jr.normal(key2, (batch, n))

    fitted = eqx.filter_vmap(lambda X, y: glmax.fit(Gaussian(), X, y))(Xs, ys)

    assert fitted.params.beta.shape == (batch, 2)
    assert bool(jnp.all(fitted.converged))


@pytest.mark.parametrize("fitter", [IRLSFitter(), glmax.NewtonFitter()])
def test_offset_warm_start_at_optimum(fitter):
    y = jnp.array([1.0, 2.0, 3.0, 6.0])
    init = Params(beta=jnp.array([jnp.log(3.0) - 20.0]), disp=jnp.array(1.0), aux=None)
    fitted = glmax.fit(Poisson(), jnp.ones((4, 1)), y, offset=20.0, init=init, fitter=fitter)
    assert fitted.converged
    assert fitted.num_iters == 1
    assert_allclose(fitted.beta, init.beta, atol=1e-12)


@pytest.mark.parametrize("fitter", [IRLSFitter(max_iter=1), glmax.NewtonFitter(max_iter=1)])
def test_iteration_limit_and_final_objective(fitter):
    y = jnp.array([1.0, 2.0, 3.0, 6.0])
    family = Gaussian()
    init = Params(beta=jnp.array([4.0]), disp=jnp.array(1.0), aux=None)
    fitted = glmax.fit(family, jnp.ones((4, 1)), y, init=init, fitter=fitter)
    assert fitted.num_iters == 1
    assert not fitted.converged
    assert_allclose(fitted.beta, [3.0])
    assert_allclose(fitted.objective, family.negloglikelihood(y, fitted.eta, fitted.params.disp).sum())


@pytest.mark.parametrize("fitter", [IRLSFitter(), glmax.NewtonFitter()])
def test_float32_fit(fitter):
    y = jnp.array([1.0, 2.0, 3.0, 6.0], dtype=jnp.float32)
    fitted = glmax.fit(Poisson(), jnp.ones((4, 1), dtype=y.dtype), y, fitter=fitter)
    assert fitted.converged
    assert_allclose(fitted.mu, 3.0, rtol=1e-5)


def test_irls_first_step_uses_complete_starting_predictor():
    y = jnp.array([1.0, 2.0, 3.0, 6.0])
    offset = jnp.log(jnp.array([0.5, 1.0, 2.0, 10.0]))
    X = jnp.ones((y.size, 1))
    fitted = glmax.fit(Poisson(), X, y, offset=offset, fitter=IRLSFitter(max_iter=1))

    # Poisson with a log link has working weights equal to the starting means.
    mu = (y + y.mean()) / 2
    z = jnp.log(mu) - offset + (y - mu) / mu
    beta = jnp.average(z, weights=mu)
    assert fitted.num_iters == 1
    assert_allclose(fitted.beta, [beta])
    assert_allclose(fitted.eta, beta + offset)


@pytest.mark.parametrize("init", [None, Params(jnp.array([2.0]), jnp.array(1.0), None)])
def test_irls_zero_iterations_reports_objective_at_returned_coefficients(init):
    family = Poisson()
    y = jnp.array([1.0, 2.0, 3.0, 6.0])
    X = jnp.ones((y.size, 1))
    fitted = glmax.fit(family, X, y, offset=0.5, init=init, fitter=IRLSFitter(max_iter=0))
    assert fitted.num_iters == 0
    assert not fitted.converged
    assert_allclose(fitted.beta, jnp.zeros(1) if init is None else init.beta)
    assert_allclose(fitted.objective, family.negloglikelihood(y, X @ fitted.beta + 0.5).sum())


def test_irls_joint_warm_start_converges_in_one_step_at_optimum():
    family = NegativeBinomial()
    y = jnp.array([0.0, 1.0, 1.0, 10.0])
    X = jnp.ones((y.size, 1))
    offset = jnp.log(2.0)
    fitted = glmax.fit(family, X, y, offset=offset)
    assert fitted.converged
    warm = glmax.fit(family, X, y, offset=offset, init=fitted.params, fitter=IRLSFitter(max_iter=1))
    assert_allclose(warm.beta, fitted.beta, atol=1e-7)
    assert_allclose(warm.params.aux, fitted.params.aux, rtol=1e-5)
    assert warm.converged


@pytest.mark.parametrize("fitter", [IRLSFitter(max_iter=1), glmax.NewtonFitter(max_iter=1)])
@pytest.mark.parametrize("count", [1.0, 4.0])
def test_nb2_underflowing_mean_does_not_erase_score(fitter, count):
    init = Params(jnp.zeros(1), jnp.array(1.0), jnp.array(1e-9))
    # The first observation contributes its count even when exp(eta) underflows.
    result = glmax.fit(
        NegativeBinomial(),
        jnp.ones((2, 1)),
        jnp.full(2, count),
        offset=jnp.array([-800.0, jnp.log(count)]),
        init=init,
        fitter=fitter,
    )
    assert not result.converged
    assert_allclose(result.beta, [1.0], rtol=1e-6)


def test_nb2_float32_newton_recovers_from_tiny_alpha():
    with jax.enable_x64(False):
        y = jnp.array([0.0, 1.0, 1.0, 10.0])
        init = Params(jnp.log(y.mean())[None], jnp.array(1.0), jnp.array(1e-9))
        result = glmax.fit(NegativeBinomial(), jnp.ones((4, 1)), y, init=init, fitter=glmax.NewtonFitter())
        assert result.converged
        assert result.params.aux.dtype == jnp.float32
        assert_allclose(result.params.aux, 1.651, rtol=1e-4)


@pytest.mark.parametrize("fitter", [IRLSFitter(max_iter=1), glmax.NewtonFitter(max_iter=1)])
@pytest.mark.parametrize(("use_x64", "offset"), [(False, 88.0), (True, 709.0)])
def test_nb2_tiny_reciprocal_mean_does_not_erase_score(fitter, use_x64, offset):
    with jax.enable_x64(use_x64):
        init = Params(jnp.zeros(1), jnp.array(1.0), jnp.array(1.0))
        result = glmax.fit(NegativeBinomial(), jnp.ones((2, 1)), jnp.ones(2), offset=offset, init=init, fitter=fitter)
        # The log-link residual y / mu - 1 tends to -1 even when 1 / mu rounds to zero.
        assert_allclose(result.beta, [-1.0], rtol=1e-6)
        assert_allclose(result.score_residual, -1.0, rtol=1e-6)
        assert not result.converged


@pytest.mark.parametrize("fitter", [IRLSFitter, glmax.NewtonFitter])
def test_nb2_cold_start_matches_refined_poisson_moments(fitter):
    # Each exposure group has its own sample mean equal to its exposure.
    # The two excess variances on the relative scale are 0 and 0.5.
    y = jnp.array([0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 4.0, 4.0])
    X = jnp.ones((8, 1))
    offset = jnp.log(jnp.repeat(jnp.array([1.0, 2.0]), 4))
    family = NegativeBinomial()
    _, alpha = family.update_nuisance(X, y, offset, 1.0, 1.0, aux=0.25)
    init = Params(jnp.zeros(1), jnp.array(1.0), alpha)
    strategy = fitter(max_iter=1, tol=1e-10)
    cold = glmax.fit(family, X, y, offset=offset, fitter=strategy)
    warm = glmax.fit(family, X, y, offset=offset, fitter=strategy, init=init)
    assert_allclose(cold.beta, warm.beta, atol=1e-8)
    assert_allclose(cold.params.aux, warm.params.aux, rtol=1e-7)


def test_nb2_dispersion_escapes_small_mean_warm_start():
    # This fit can stall near alpha=0 if updates can only multiply a tiny
    # starting value by a bounded factor. The interior solution fits better.
    y = jnp.ones(2)
    init = Params(jnp.zeros(1), jnp.array(1.0), jnp.array(1e-9))
    fit = glmax.fit(NegativeBinomial(), jnp.ones((2, 1)), y, offset=jnp.array([-50.0, 0.0]), init=init)
    assert fit.converged
    assert fit.params.aux > 1
    assert fit.objective < 9


@pytest.mark.parametrize("fitter", [IRLSFitter, glmax.NewtonFitter])
def test_nb2_zero_iterations_preserves_default_alpha(fitter):
    result = glmax.fit(NegativeBinomial(), jnp.ones((4, 1)), jnp.array([0.0, 0.0, 0.0, 8.0]), fitter=fitter(max_iter=0))
    assert result.num_iters == 0
    assert not result.converged
    assert result.params.aux == 0.1


def test_nb2_poisson_start_is_continuous_for_fractional_counts():
    family = NegativeBinomial()
    X = jnp.ones((4, 1))
    y = jnp.array([0.0, 0.0, 1.0, 10.0])
    eta, _, alpha = _cold_start(family, X, y.at[-1].add(1e-9), jnp.zeros_like(y), IRLSFitter(tol=1e-10))
    assert_allclose(eta, jnp.log(y.mean()), atol=1e-8)
    assert alpha > 1


def test_nb2_failed_poisson_solve_uses_family_defaults():
    family = NegativeBinomial()
    X = jnp.column_stack((jnp.ones(5), jnp.arange(5.0)))
    y = jnp.array([1.0, 2.0, 1.0, 4.0, 2.0])
    fitter = IRLSFitter(solver=lx.CG(rtol=1e-8, atol=1e-8, max_steps=1))
    eta, disp, alpha = _cold_start(family, X, y, jnp.zeros_like(y), fitter)
    assert_allclose(eta, family.init_eta(y))
    assert_allclose((disp, alpha), family.init_nuisance())
