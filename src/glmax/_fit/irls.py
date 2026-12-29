# pattern: Functional Core

"""IRLS optimizer kernels and default fitter strategy."""

from typing import cast, NamedTuple

import jax.numpy as jnp
import lineax as lx

from jax import Array, lax

from ..family import ExponentialDispersionFamily
from .types import _PreparedStart, AbstractFitter, FitResult, Params


__all__ = ["IRLSFitter"]


class _IRLSState(NamedTuple):
    beta: Array
    num_iters: int
    converged: Array
    disp: Array
    aux: Array | None
    objective: Array
    objective_delta: Array


def _irls(
    X: Array,
    y: Array,
    family: ExponentialDispersionFamily,
    solver: lx.AbstractLinearSolver,
    eta_init: Array,
    offset: Array,
    disp_init: Array,
    aux_init: Array | None,
    max_iter: int = 1000,
    tol: float = 1e-3,
    step_size: float = 1.0,
) -> _IRLSState:
    """Run IRLS from a complete starting predictor on the link scale."""

    step_size = cast(Array, jnp.asarray(step_size))
    if not isinstance(solver, lx.QR | lx.SVD):
        solver = lx.Normal(solver)

    def objective_fn(eta, disp, aux):
        return jnp.sum(family.negloglikelihood(y, eta, disp, aux))

    def body_fun(val: tuple[Array, ...]):
        objective, _, num_iter, beta, eta, disp, aux, _ = val
        residual, weight = family._working_residual_and_weight(y, eta, disp, aux)
        # The weighted solve targets X @ beta, so remove the known offset from eta.
        z = (eta - offset) + step_size * residual

        # Scale rows directly to avoid materializing a diagonal weight matrix.
        sqrt_w = jnp.sqrt(weight)
        A = lx.MatrixLinearOperator(X * sqrt_w[:, jnp.newaxis])
        beta_new = lx.linear_solve(A, z * sqrt_w, solver=solver).value

        eta_new = X @ beta_new + offset
        disp_new, aux_new = family.update_nuisance(X, y, eta_new, disp, step_size, aux=aux)
        objective_new = objective_fn(eta_new, disp_new, aux_new)
        diff = objective_new - objective
        # Near the Poisson limit, log alpha can move substantially on a nearly flat likelihood.
        params_stable = True
        if aux is not None:
            # Before the first solve only the starting predictor is meaningful.
            fit_stable = lax.cond(
                num_iter == 0,
                lambda: jnp.allclose(eta_new, eta, rtol=tol),
                lambda: jnp.allclose(beta_new, beta, rtol=tol),
            )
            params_stable = fit_stable & jnp.isclose(aux_new, aux, rtol=tol, atol=0)
            params_stable = lax.cond(
                params_stable & (jnp.abs(diff) <= tol),
                lambda: family._joint_stationary(X, y, eta_new, aux_new, tol),
                lambda: params_stable,
            )
        return objective_new, diff, num_iter + 1, beta_new, eta_new, disp_new, aux_new, params_stable

    def cond_fun(val: tuple):
        _, diff, num_iter, *_, params_stable = val
        return ((jnp.abs(diff) > tol) | jnp.logical_not(params_stable)) & (num_iter < max_iter)

    # The initial predictor need not lie in the design space. Only the
    # weighted solve produces coefficients, so the loop needs a placeholder.
    beta_placeholder = jnp.zeros(X.shape[1], dtype=X.dtype)
    objective_init = objective_fn(eta_init, disp_init, aux_init)
    initial = (objective_init, jnp.inf, 0, beta_placeholder, eta_init, disp_init, aux_init, True)

    objective, objective_delta, num_iters, beta, _, disp, aux, params_stable = lax.while_loop(
        cond_fun, body_fun, initial
    )
    converged = params_stable & (jnp.abs(objective_delta) <= tol)

    return _IRLSState(beta, num_iters, converged, disp, aux, objective, objective_delta)


class IRLSFitter(AbstractFitter, strict=True):
    r"""Iteratively Reweighted Least Squares (IRLS) fit strategy.

    The default [`glmax.AbstractFitter`][] used by [`glmax.fit`][]. At each
    iteration IRLS forms the offset-adjusted working response

    $$z_i = (\eta_i - \mathrm{offset}_i) + s \cdot g'(\mu_i)(y_i - \mu_i)$$

    and solves the weighted normal equations

    $$(X^\top W X)\,\hat\beta = X^\top W z$$

    where $W = \text{diag}(w)$ are the GLM working weights from
    [`glmax.ExponentialDispersionFamily.calc_weight`][] and $s$ is
    `step_size`. The linear system is solved with a `lineax` solver and the
    linear predictor is updated as $\eta \leftarrow X\hat\beta + \text{offset}$.

    IRLS expresses Fisher scoring as a sequence of weighted least-squares
    problems. For Gaussian/identity, one full step gives the least-squares
    coefficients. Testing objective convergence can take another iteration.
    The fixed `step_size` controls the update magnitude; use
    [`glmax.NewtonFitter`][] if you want automatic backtracking line search.
    """

    solver: lx.AbstractLinearSolver
    step_size: float
    tol: float
    max_iter: int

    def __init__(
        self,
        solver: lx.AbstractLinearSolver = lx.Cholesky(),
        step_size: float = 1.0,
        tol: float = 1e-3,
        max_iter: int = 1000,
    ):
        r"""Construct an IRLS fitter.

        **Arguments:**

        - `solver`: `lineax` solver used for each IRLS weighted least-squares
          step. Defaults to `lx.Cholesky()`. Any `lx.AbstractLinearSolver`
          that handles symmetric positive-semidefinite systems works here.
        - `step_size`: IRLS update step-size multiplier. Defaults to `1.0`.
        - `tol`: tolerance on absolute objective change. For joint estimation,
          also check relative changes in the auxiliary parameter and coefficients
          (the linear predictor on the first step). Negative Binomial also
          checks scaled gradients per observation. Defaults to `1e-3`.
        - `max_iter`: maximum number of IRLS iterations. Defaults to `1000`.
          Zero returns the supplied coefficients or zeros with `converged=False`.
        """
        self.solver = solver
        self.step_size = step_size
        self.tol = tol
        self.max_iter = max_iter

    def fit(
        self,
        family: ExponentialDispersionFamily,
        X: Array,
        y: Array,
        offset: Array,
        *,
        init: Params | None = None,
    ) -> FitResult:
        r"""Run IRLS to convergence and return a `FitResult`.

        IRLS iterates on the linear predictor $\eta$ and nuisance state until
        the objective and any jointly estimated parameters satisfy the
        tolerance or the iteration count reaches `self.max_iter`.

        **Arguments:**

        - `family`: [`glmax.ExponentialDispersionFamily`][] instance.
        - `X`: covariate matrix, shape `(n, p)`.
        - `y`: response vector, shape `(n,)`.
        - `offset`: offset vector, shape `(n,)`.
        - `init`: optional [`glmax.Params`][] for warm-starting; `None` uses
          the family default.

        **Returns:**

        [`glmax.FitResult`][] with final parameters, fit artifacts, and
        convergence metadata.
        """
        if init is None:
            eta_init = family.init_eta(y)
            disp_init, aux_init = family.init_nuisance()
        else:
            start = _PreparedStart.from_params(family, init)
            eta_init = X @ start.beta + offset
            disp_init, aux_init = start.disp, start.aux

        irls_state = _irls(
            X,
            y,
            family,
            self.solver,
            eta_init,
            offset,
            disp_init,
            aux_init,
            self.max_iter,
            self.tol,
            self.step_size,
        )
        beta, n_iter, converged, disp, aux, objective, objective_delta = irls_state

        if self.max_iter == 0 and init is not None:
            beta = init.beta
        eta = X @ beta + offset
        if self.max_iter == 0:
            objective = jnp.sum(family.negloglikelihood(y, eta, disp, aux))
        score_residual, weight = family._working_residual_and_weight(y, eta, disp, aux)
        mu = family.response_mean(eta, disp, aux)
        beta = jnp.ravel(beta)

        return FitResult(
            params=Params(beta=beta, disp=disp, aux=aux),
            X=X,
            y=y,
            eta=eta,
            mu=mu,
            glm_wt=weight,
            converged=converged,
            num_iters=n_iter,
            objective=objective,
            objective_delta=objective_delta,
            score_residual=score_residual,
        )
