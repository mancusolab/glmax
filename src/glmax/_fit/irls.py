# pattern: Functional Core

"""IRLS optimizer kernels and default fitter strategy."""

from typing import cast, NamedTuple

import jax.numpy as jnp
import lineax as lx

from jax import Array, lax

from ..family import ExponentialDispersionFamily
from .types import AbstractFitter, FitResult, Params


__all__ = ["IRLSFitter"]


class _IRLSState(NamedTuple):
    beta: Array
    num_iters: int
    converged: Array
    disp: Array
    aux: Array
    objective: Array
    objective_delta: Array


def _irls(
    X: Array,
    y: Array,
    family: ExponentialDispersionFamily,
    solver: lx.AbstractLinearSolver,
    beta_init: Array | None,
    offset_eta: Array,
    disp_init: Array,
    aux_init: Array | None,
    max_iter: int = 1000,
    tol: float = 1e-3,
    step_size: float = 1.0,
) -> _IRLSState:
    """IRLS to solve GLM."""

    step_size = cast(Array, jnp.asarray(step_size))
    if not isinstance(solver, lx.QR | lx.SVD):
        solver = lx.Normal(solver)

    def objective_fn(y_, eta_, disp_, aux_):
        contribs = family.negloglikelihood(y_, eta_, disp_, aux_)
        return jnp.sum(contribs)

    def body_fun(val: tuple[Array, ...]):
        likelihood_o, diff, num_iter, beta_o, eta_o, disp_o, aux_o, _ = val

        # compute means, weights, and gradients
        mu_k, g_deriv_k, weight = family.calc_weight(eta_o, disp_o, aux_o)
        r = eta_o + g_deriv_k * (y - mu_k) * step_size - offset_eta

        # Scale rows directly to avoid materializing a diagonal weight matrix.
        sqrt_w = jnp.sqrt(weight)
        A = lx.MatrixLinearOperator(X * sqrt_w[:, jnp.newaxis])
        b = r * sqrt_w
        beta = lx.linear_solve(A, b, solver=solver).value

        # update eta
        eta_n = X @ beta + offset_eta

        # update any nuisance params (disp, overdisp)
        disp_n, aux_n = family.update_nuisance(X, y, eta_n, disp_o, step_size, aux=aux_o)

        # re-evaluate
        likelihood_n = objective_fn(y, eta_n, disp_n, aux_n)
        diff = likelihood_n - likelihood_o

        params_stable = aux_o is None or (
            jnp.isclose(aux_n, aux_o, rtol=tol, atol=0) & jnp.allclose(beta, beta_o, rtol=tol)
        )
        return likelihood_n, diff, num_iter + 1, beta, eta_n, disp_n, aux_n, params_stable

    def cond_fun(val: tuple):
        _, diff, num_iter, *_, params_stable = val
        return ((jnp.abs(diff) > tol) | jnp.logical_not(params_stable)) & (num_iter < max_iter)

    init_beta = jnp.zeros(X.shape[1], dtype=X.dtype) if beta_init is None else beta_init
    init_eta = (family.init_eta(y) if beta_init is None else X @ beta_init) + offset_eta
    init_likelihood = objective_fn(y, init_eta, disp_init, aux_init)
    init_tuple = (init_likelihood, jnp.inf, 0, init_beta, init_eta, disp_init, aux_init, True)

    objective, objective_delta, num_iters, beta, eta, disp, aux, params_stable = lax.while_loop(
        cond_fun, body_fun, init_tuple
    )
    converged = params_stable & (jnp.abs(objective_delta) <= tol)

    return _IRLSState(beta, num_iters, converged, disp, aux, objective, objective_delta)


class IRLSFitter(AbstractFitter, strict=True):
    r"""Iteratively Reweighted Least Squares (IRLS) fit strategy.

    The default [`glmax.AbstractFitter`][] used by [`glmax.fit`][]. At each
    iteration IRLS forms the adjusted response

    $$z_i = \eta_i + s \cdot g'(\mu_i)(y_i - \mu_i)$$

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
        - `tol`: tolerance on absolute objective change and relative change
          in jointly estimated coefficients and auxiliary parameters. Defaults to `1e-3`.
        - `max_iter`: maximum number of IRLS iterations. Defaults to `1000`.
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

        [`glmax.FitResult`][] with converged parameters, fit artifacts, and
        convergence metadata.
        """
        disp_init, aux_init = family.init_nuisance()
        if init is not None:
            disp_init = init.disp
            if init.aux is not None:
                aux_init = init.aux

        irls_state = _irls(
            X,
            y,
            family,
            self.solver,
            None if init is None else init.beta,
            offset,
            disp_init,
            aux_init,
            self.max_iter,
            self.tol,
            self.step_size,
        )
        beta, n_iter, converged, disp, aux, objective, objective_delta = irls_state

        eta = X @ beta + offset
        mu_fit, link_deriv, weight = family.calc_weight(eta, disp, aux)
        score_residual = (y - mu_fit) * link_deriv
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
