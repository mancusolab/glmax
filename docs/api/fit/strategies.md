# Fitting strategies

`glmax.fit` defaults to `IRLSFitter`. Pass `fitter=` to swap strategies without
changing anything else in the workflow.

```python
fitted_irls   = glmax.fit(family, X, y)
fitted_newton = glmax.fit(family, X, y, fitter=glmax.NewtonFitter())
```

Both strategies return the same `FittedGLM` noun and work with JIT compilation and JAX transforms.

## Starting values and offsets

The linear predictor $\eta = X\beta + \mathrm{offset}$ includes the offset.
With `init=None`, IRLS starts directly from `family.init_eta(y)`, an estimate of
the complete predictor. Newton needs starting coefficients, so it first
projects `family.init_eta(y) - offset` onto the columns of `X` by least squares.

With a warm start, both fitters use `X @ init.beta + offset` as the initial
predictor.

## Negative Binomial convergence

Once the objective and parameters stabilize, both fitters check the gradients
at the accepted coefficients and overdispersion. Each coefficient gradient
is scaled by the root mean square of its design column. The overdispersion
check uses the derivative with respect to $\alpha$ because multiplying it
by $\alpha$ can hide a descent direction near zero. At either bound, the
check ignores directions that would move outside the allowed interval.
Above $\alpha=1$, the check also uses the log-scale derivative so large
overdispersion cannot hide a relative improvement. The resulting absolute
gradients per observation must be within `tol`.

## Fitter strategies

??? abstract "`glmax.AbstractFitter`"

    ::: glmax.AbstractFitter
        options:
            members:
                - fit

::: glmax.IRLSFitter
    options:
        members:
            - __init__

---

::: glmax.NewtonFitter
    options:
        members:
            - __init__

## Linear solvers

Each fitter uses a [lineax](https://docs.kidger.site/lineax/) solver for its internal linear system.
Pass any `lineax.AbstractLinearSolver` as `solver=` when constructing a fitter.
`lineax.Cholesky()` is the default and the fastest option for well-conditioned
systems. Use `lineax.QR()` when the design matrix is rank-deficient.

