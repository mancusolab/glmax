# pattern: Functional Core

"""Fisher scoring Newton optimizer kernel and fitter strategy."""

from typing import cast, NamedTuple

import jax.numpy as jnp
import lineax as lx

from jax import Array, lax

from ..family import ExponentialDispersionFamily
from .types import _PreparedStart, AbstractFitter, FitResult, Params


__all__ = ["NewtonFitter"]


class _NewtonState(NamedTuple):
    beta: Array
    num_iters: int
    converged: Array
    disp: Array
    aux: Array | None
    objective: Array
    objective_delta: Array


def _newton(
    X: Array,
    y: Array,
    family: ExponentialDispersionFamily,
    solver: lx.AbstractLinearSolver,
    beta_init: Array,
    offset: Array,
    disp_init: Array,
    aux_init: Array | None,
    max_iter: int = 200,
    tol: float = 1e-6,
    step_size: float = 1.0,
    armijo_c: float = 0.1,
    armijo_factor: float = 0.5,
    armijo_max_steps: int = 30,
) -> _NewtonState:
    """Run Fisher scoring from an initial coefficient vector."""
    step_size = cast(Array, jnp.asarray(step_size))

    def objective_fn(eta, disp, aux):
        return jnp.sum(family.negloglikelihood(y, eta, disp, aux))

    def body_fun(val: tuple[Array, ...]):
        objective, diff, num_iter, beta, eta, disp, aux, _ = val

        residual, weight = family._working_residual_and_weight(y, eta, disp, aux)

        # Newton direction: solve (X^T W X) delta = X^T [w * g'(mu) * (mu - y)].
        # Expressed as weighted normal equations: (W^{1/2} X)^T (W^{1/2} X) delta
        #   = (W^{1/2} X)^T (W^{1/2} r) where r = g'(mu) * (mu - y).
        r = -residual

        sqrt_w = jnp.sqrt(weight)
        A = lx.MatrixLinearOperator(X * sqrt_w[:, jnp.newaxis])
        b = r * sqrt_w
        delta_beta = lx.linear_solve(A, b, solver=solver).value

        # We step along -delta_beta, so the predicted decrease at step s
        # is s * gradient^T delta_beta = s * ||sqrt(W) X delta_beta||^2.
        gradient = X.T @ (weight * r)
        grad_dot_delta = jnp.dot(gradient, delta_beta)
        roundoff = jnp.finfo(objective.dtype).eps * jnp.abs(objective)

        def acceptable(s, obj):
            # With nuisance parameters fixed, Armijo requires a finite trial
            # NLL that achieves at least armijo_c of the predicted decrease.
            bound = objective - armijo_c * s * grad_dot_delta
            # When the required decrease rounds away, a rounding error in
            # the trial NLL must not block the nuisance update.
            tied = (bound == objective) & (jnp.abs(obj - objective) <= roundoff)
            return jnp.isfinite(obj) & ((obj <= bound) | tied)

        def trial_objective(s):
            beta_try = beta - s * delta_beta
            # If the step changes no coefficients, the objective is identical.
            # Recomputing it in a different reduction can introduce several ulps.
            trial = objective_fn(X @ beta_try + offset, disp, aux)
            return jnp.where(jnp.all(beta_try == beta), objective, trial)

        def armijo_cond(ls_val: tuple) -> Array:
            s, obj, step = ls_val
            return ~acceptable(s, obj) & (step < armijo_max_steps)

        def armijo_body(ls_val: tuple) -> tuple:
            s, _, step = ls_val
            s_new = s * armijo_factor
            return s_new, trial_objective(s_new), step + 1

        s, obj, _ = lax.while_loop(armijo_cond, armijo_body, (step_size, trial_objective(step_size), 0))

        def accept():
            beta_new = beta - s * delta_beta
            eta_new = X @ beta_new + offset
            # The coefficient line search can shrink near a stationary beta
            # while the nuisance parameters still need a full update.
            disp_new, aux_new = family.update_nuisance(X, y, eta_new, disp, 1.0, aux=aux)
            # The next line search needs the objective at the updated nuisance values.
            objective_new = objective_fn(eta_new, disp_new, aux_new)
            diff_new = objective_new - objective
            params_stable = True
            if aux is not None:
                params_stable = jnp.isclose(aux_new, aux, rtol=tol, atol=0) & jnp.allclose(beta_new, beta, rtol=tol)
                params_stable = lax.cond(
                    params_stable & (jnp.abs(diff_new) <= tol),
                    lambda: family._joint_stationary(X, y, eta_new, aux_new, tol),
                    lambda: params_stable,
                )
            return objective_new, diff_new, num_iter + 1, beta_new, eta_new, disp_new, aux_new, params_stable

        def reject():
            # Keep the previous fit. NaN makes both |diff| > tol and |diff| <= tol
            # false, so the loop stops with converged=False.
            return objective, jnp.full_like(diff, jnp.nan), num_iter + 1, beta, eta, disp, aux, True

        # The search can also stop because it ran out of backtracking steps.
        return lax.cond(acceptable(s, obj), accept, reject)

    def cond_fun(val: tuple) -> Array:
        _, diff, num_iter, *_, params_stable = val
        return ((jnp.abs(diff) > tol) | jnp.logical_not(params_stable)) & (num_iter < max_iter)

    eta_init = X @ beta_init + offset
    objective_init = objective_fn(eta_init, disp_init, aux_init)
    initial = (objective_init, jnp.inf, 0, beta_init, eta_init, disp_init, aux_init, True)

    objective, objective_delta, num_iters, beta, _, disp, aux, params_stable = lax.while_loop(
        cond_fun, body_fun, initial
    )
    converged = params_stable & (jnp.abs(objective_delta) <= tol)

    return _NewtonState(beta, num_iters, converged, disp, aux, objective, objective_delta)


class NewtonFitter(AbstractFitter, strict=True):
    r"""Fisher scoring Newton fit strategy with backtracking Armijo line search.

    An [`glmax.AbstractFitter`][] that solves the GLM log-likelihood directly
    using Newton's method with the Fisher information matrix as the Hessian.
    Each Newton step solves

    $$\Delta\beta = (X^\top W X)^{-1} X^\top [w \odot g'(\mu) \odot (\mu - y)]$$

    where $W = \text{diag}(w)$ are the GLM working weights from
    [`glmax.ExponentialDispersionFamily.calc_weight`][]. Step size is chosen by
    backtracking Armijo: starting from `step_size` and shrinking by
    `armijo_factor` until the sufficient-decrease condition holds. If the
    required decrease rounds away, the line search allows a relative
    discrepancy of one machine epsilon in the objective.

    **Failure Modes:**

    If no finite trial satisfies the Armijo condition after 30 reductions,
    the fit retains the previous parameters and objective, with
    `converged=False` and `objective_delta=NaN`.
    """

    solver: lx.AbstractLinearSolver
    step_size: float
    tol: float
    max_iter: int
    armijo_c: float
    armijo_factor: float

    def __init__(
        self,
        solver: lx.AbstractLinearSolver = lx.Cholesky(),
        step_size: float = 1.0,
        tol: float = 1e-6,
        max_iter: int = 200,
        armijo_c: float = 0.1,
        armijo_factor: float = 0.5,
    ):
        r"""Construct a Newton fitter.

        **Arguments:**

        - `solver`: `lineax` solver for each Newton weighted normal-equations
          step. Defaults to `lx.Cholesky()`. Any `lx.AbstractLinearSolver`
          that handles symmetric positive-semidefinite systems works here.
        - `step_size`: initial trial step size for the Armijo line search.
          Defaults to `1.0` (pure Newton step). Shrunk geometrically by
          `armijo_factor` until sufficient decrease is satisfied.
        - `tol`: tolerance on absolute objective change and relative change
          in jointly estimated coefficients and auxiliary parameters. Negative Binomial
          also checks scaled gradients per observation. Defaults to `1e-6`.
        - `max_iter`: maximum number of Newton iterations. Defaults to `200`.
        - `armijo_c`: sufficient-decrease constant $c$ in the Armijo condition
          $f(\beta - s\Delta\beta) \leq f(\beta) - cs \cdot \nabla f^\top
          \Delta\beta$. Defaults to `0.1`.
        - `armijo_factor`: geometric backtracking multiplier. Each rejected
          trial step is shrunk by this factor. Defaults to `0.5`.
        """
        self.solver = solver
        self.step_size = step_size
        self.tol = tol
        self.max_iter = max_iter
        self.armijo_c = armijo_c
        self.armijo_factor = armijo_factor

    def fit(
        self,
        family: ExponentialDispersionFamily,
        X: Array,
        y: Array,
        offset: Array,
        *,
        init: Params | None = None,
    ) -> FitResult:
        r"""Run Fisher scoring Newton to convergence and return a `FitResult`.

        Each iteration computes the full Newton step using the Fisher
        information matrix, then uses backtracking Armijo to find a step size
        that gives sufficient decrease at fixed nuisance parameters.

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
        solver = self.solver if isinstance(self.solver, lx.QR | lx.SVD) else lx.Normal(self.solver)
        if init is None:
            # Project the full starting predictor onto the model X @ beta + offset.
            target = family.init_eta(y) - offset
            beta_init = lx.linear_solve(lx.MatrixLinearOperator(X), target, solver=solver).value
            disp_init, aux_init = family.init_nuisance()
        else:
            start = _PreparedStart.from_params(family, init)
            beta_init = start.beta
            disp_init, aux_init = start.disp, start.aux

        newton_state = _newton(
            X,
            y,
            family,
            solver,
            beta_init,
            offset,
            disp_init,
            aux_init,
            self.max_iter,
            self.tol,
            self.step_size,
            self.armijo_c,
            self.armijo_factor,
        )
        beta, n_iter, converged, disp, aux, objective, objective_delta = newton_state

        eta = X @ beta + offset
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
