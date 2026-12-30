# pattern: Functional Core

from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx

from jax import Array
from jaxtyping import ArrayLike

from .._misc import default_floating_dtype, inexact_asarray
from ..family import _nb2, ExponentialDispersionFamily, NegativeBinomial
from .irls import IRLSFitter
from .types import _PreparedStart, AbstractFitter, FittedGLM, Params


__all__ = ["fit", "predict"]


@eqx.filter_custom_jvp
def _fit_core(
    X: Array,
    y: Array,
    offset: Array,
    *,
    family: ExponentialDispersionFamily,
    init: Params | None,
    fitter: AbstractFitter,
) -> FittedGLM:
    result = fitter.fit(family, X, y, offset, init=init)
    return FittedGLM(family=family, result=result)


@_fit_core.def_jvp
def _fit_core_jvp(
    primals: tuple[Array, Array, Array],
    tangents: tuple[Array | None, Array | None, Array | None],
    *,
    family: ExponentialDispersionFamily,
    init: Params | None,
    fitter: AbstractFitter,
) -> tuple[FittedGLM, FittedGLM]:
    X, y, offset = primals
    dX, dy, doffset = tangents

    fitted = _fit_core(X, y, offset, family=family, init=init, fitter=fitter)
    beta = fitted.result.params.beta
    disp = fitted.result.params.disp
    aux = fitted.result.params.aux

    # Materialise symbolically-zero tangents.
    dX = jnp.zeros_like(X) if dX is None else dX
    dy = jnp.zeros_like(y) if dy is None else dy
    doffset = jnp.zeros_like(offset) if doffset is None else doffset

    # IFT for dbeta: at convergence ∇_β nll = 0.
    # Differentiating implicitly: H dbeta = -∂_data(∇_β nll) · d(data)
    # where H = X^T W X is the Fisher information evaluated at the converged fit.
    def score(X_, y_, offset_):
        def objective(b):
            eta_ = X_ @ b + offset_
            contribs = family.negloglikelihood(y_, eta_, disp, aux)
            return jnp.sum(contribs)

        return jax.grad(objective)(beta)

    _, rhs = jax.jvp(score, (X, y, offset), (dX, dy, doffset))
    # H = X^T W X is SPD under a well-specified GLM. Use lineax with throw=True so
    # that a singular H (e.g. rank-deficient design) raises rather than silently
    # producing NaN tangents — there is no status channel in a JVP path.
    H = X.T @ (fitted.glm_wt[:, None] * X)
    dbeta = lx.linear_solve(
        lx.MatrixLinearOperator(H, lx.positive_semidefinite_tag),
        -rhs,
        solver=lx.Cholesky(),
        throw=True,
    ).value

    # Linear predictor and response-mean tangents.
    deta = X @ dbeta + dX @ beta + doffset
    _, dmu = jax.jvp(lambda eta_: family.response_mean(eta_, disp, aux), (fitted.eta,), (deta,))

    if isinstance(family, NegativeBinomial) and aux is not None:
        # Differentiate the fitted alpha score. Differentiating a halved
        # optimization step would also halve the estimated sensitivity.
        def nll(alpha, counts, predictor):
            return jnp.sum(family.negloglikelihood(counts, predictor, aux=alpha))

        alpha_score = jax.grad(nll)
        curvature, score_y, score_eta = jax.grad(alpha_score, argnums=(0, 1, 2))(aux, y, fitted.eta)
        interior = (aux > _nb2.ALPHA_MIN) & (aux < _nb2.ALPHA_MAX)
        # A strictly active bound fixes alpha under small perturbations.
        partial = score_y @ dy + score_eta @ deta
        daux = -jnp.where(interior, partial, 0.0) / jnp.where(interior, curvature, 1.0)
        ddisp = jnp.zeros_like(disp)
    else:

        def nuisance_fn(X_, y_, eta_):
            return family.update_nuisance(X_, y_, eta_, disp, step_size=1.0, aux=aux)

        _, (ddisp, daux) = jax.jvp(nuisance_fn, (X, y, fitted.eta), (dX, dy, deta))

    # Working weights depend on the fitted nuisance parameters as well as eta.
    _, (dscore_res, dglm_wt) = jax.jvp(
        family._working_residual_and_weight,
        (y, fitted.eta, disp, aux),
        (dy, deta, ddisp, daux),
    )

    # Objective tangent at converged beta.
    def objective_fn(X_, y_, offset_):
        eta_ = X_ @ beta + offset_
        contribs = family.negloglikelihood(y_, eta_, disp, aux)
        return jnp.sum(contribs)

    _, dobjective = jax.jvp(objective_fn, (X, y, offset), (dX, dy, doffset))

    # Assemble the tangent FittedGLM via eqx.tree_at, which bypasses __check_init__.
    # Non-inexact leaves (converged: bool, num_iters: int) get float0 tangents, which
    # is the dtype JAX uses to represent tangents of non-differentiable values.
    _float0 = jax.dtypes.float0
    tangent = eqx.tree_at(
        lambda f: (
            f.result.params.beta,
            f.result.params.disp,
            f.result.X,
            f.result.y,
            f.result.eta,
            f.result.mu,
            f.result.glm_wt,
            f.result.converged,
            f.result.num_iters,
            f.result.objective,
            f.result.objective_delta,
            f.result.score_residual,
        ),
        fitted,
        (
            dbeta,
            ddisp,
            dX,
            dy,
            deta,
            dmu,
            dglm_wt,
            jnp.zeros((), dtype=_float0),
            jnp.zeros((), dtype=_float0),
            dobjective,
            jnp.zeros_like(fitted.objective_delta),
            dscore_res,
        ),
    )
    if aux is not None:
        tangent = eqx.tree_at(lambda f: f.result.params.aux, tangent, daux)

    return fitted, tangent


@eqx.filter_jit
def fit(
    family: ExponentialDispersionFamily,
    X: ArrayLike,
    y: ArrayLike,
    *,
    offset: ArrayLike | None = None,
    init: Params | None = None,
    fitter: AbstractFitter = IRLSFitter(),
) -> FittedGLM:
    r"""Fit a GLM to observed data and return a fitted noun.

    This is the canonical `fit` grammar verb. It is `@eqx.filter_jit`-wrapped;
    the fitter strategy is treated as static structure under JIT. Inputs and
    warm starts use the default JAX floating-point precision (float64 with
    x64 enabled). The returned [`glmax.FittedGLM`][] binds the family and
    the full [`glmax.FitResult`][] contract.

    Differentiation is supported via a registered `custom_jvp` rule based on
    the Implicit Function Theorem: at convergence the score is zero, so the
    tangent for $\hat\beta$ satisfies $H \, d\hat\beta = -\partial_{\text{data}}
    \nabla_\beta \ell \cdot d(\text{data})$, where $H = X^\top W X$ is the
    Fisher information at the converged fit.

    **Arguments:**

    - `family`: [`glmax.ExponentialDispersionFamily`][] instance.
    - `X`: covariate matrix, shape `(n, p)`.
    - `y`: response vector, shape `(n,)`.
    - `offset`: optional offset vector added to the linear predictor. For
      log-link count models with exposure, pass `log(exposure)`, not raw
      exposure.
    - `init`: optional [`glmax.Params`][] for warm-starting; `None` uses the
      family default. Poisson, Binomial and Negative Binomial keep
      `disp=1.0` regardless of the supplied value.
    - `fitter`: [`glmax.AbstractFitter`][] strategy. Defaults to
      [`glmax.IRLSFitter`][].

    **Returns:**

    [`glmax.FittedGLM`][] noun binding the family and the
    [`glmax.FitResult`][] contract.

    **Raises:**

    - `TypeError`: if `family`, `init`, or `fitter` have wrong types.
    - `ValueError`: if array shapes or values are invalid.
    """

    if not isinstance(family, ExponentialDispersionFamily):
        raise TypeError("fit(...) expects `family` to be an ExponentialDispersionFamily instance.")
    if init is not None and not isinstance(init, Params):
        raise TypeError("fit(...) expects `init` to be a Params instance or None.")
    if not isinstance(fitter, AbstractFitter):
        raise TypeError("fit(...) expects `fitter` to be an AbstractFitter instance.")

    # Keep loop carries and custom JVP inputs at the same precision.
    dtype = default_floating_dtype()
    X = jnp.asarray(X, dtype=dtype)
    y = jnp.asarray(y, dtype=dtype)
    offset = jnp.zeros_like(y) if offset is None else jnp.asarray(offset, dtype=dtype)

    if X.ndim != 2:
        raise ValueError("X must be rank-2 with shape (n, p).")
    if y.ndim != 1:
        raise ValueError("y must be rank-1 with shape (n,).")
    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must share the sample dimension n.")
    if offset.ndim > 0 and offset.shape != y.shape:
        raise ValueError("offset must be scalar or rank-1 with shape (n,).")

    X = cast(Array, eqx.error_if(X, ~jnp.all(jnp.isfinite(X)), "X must contain only finite values."))
    y = cast(Array, eqx.error_if(y, ~jnp.all(jnp.isfinite(y)), "y must contain only finite values."))
    offset = cast(
        Array,
        eqx.error_if(offset, ~jnp.all(jnp.isfinite(offset)), "offset must contain only finite values."),
    )

    if init is not None:
        init = init._replace(
            beta=jnp.asarray(init.beta, dtype=dtype),
            disp=jnp.asarray(init.disp, dtype=dtype),
            aux=None if init.aux is None else jnp.asarray(init.aux, dtype=dtype),
        )
        init = _PreparedStart.from_params(family, init)

    return _fit_core(X, y, offset, family=family, init=init, fitter=fitter)


@eqx.filter_jit
def predict(
    family: ExponentialDispersionFamily,
    params: Params,
    X: ArrayLike,
    *,
    offset: ArrayLike | None = None,
) -> Array:
    r"""Apply a fitted family to new data and return predicted means.

    This is the canonical `predict` grammar verb. It is `@eqx.filter_jit`-wrapped.
    Prediction computes the family-specific response-scale mean for
    $\eta = X \hat{\beta} + o$, where $X$ is the design matrix,
    $\hat{\beta}$ is the fitted coefficient vector, and $o$ is the optional
    offset.

    **Arguments:**

    - `family`: [`glmax.ExponentialDispersionFamily`][] instance.
    - `params`: fitted [`glmax.Params`][] (for example `fitted.params` from
      [`glmax.fit`][]).
    - `X`: covariate matrix, shape `(n, p)`.
    - `offset`: optional offset vector added to the linear predictor. Use the
      same convention as `fit(...)`; for log-link count exposure, pass
      `log(exposure)`.

    **Returns:**

    Predicted mean response vector, shape `(n,)`, on the same scale as `y`.

    **Raises:**

    - `TypeError`: if `family`, `params`, or `X` have wrong types.
    """

    if not isinstance(family, ExponentialDispersionFamily):
        raise TypeError("predict(...) expects `family` to be an ExponentialDispersionFamily instance.")
    if not isinstance(params, Params):
        raise TypeError("predict(...) expects `params` to be a Params instance.")

    X = cast(Array, inexact_asarray(X))

    eta = X @ params.beta

    if offset is not None:
        offset = cast(Array, inexact_asarray(offset))
        eta = eta + offset

    return family.response_mean(eta, params.disp, params.aux)
