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
With `init=None`, IRLS usually starts from `family.init_eta(y)`, an estimate of
the complete predictor. Newton needs starting coefficients, so it first
projects the starting predictor minus the offset onto the columns of `X` by least squares.

With a warm start, both fitters use `X @ init.beta + offset` as the initial
predictor.

### Negative Binomial starting values

With `NegativeBinomial()` and `init=None`, both fitters first run Poisson
IRLS with the same design, log link, and offset. Each fitted mean
$\hat\mu_i$ includes the exposure. The initial overdispersion estimate
subtracts the Poisson contribution to the relative variance.

$$\alpha_0 = \frac{1}{n}\sum_i \left[
\left(\frac{y_i}{\hat\mu_i}-1\right)^2-\frac{1}{\hat\mu_i}\right]$$

The fitters clip this estimate to $[10^{-9}, 10^9]$ and take one
backtracked Riemannian Newton step at the Poisson means. They then
alternate coefficient and overdispersion updates. `num_iters` and
`max_iter` count only these alternating iterations. The Poisson fit
has its own limit of 100 iterations and uses the fitter's solver and
tolerance.

If the Poisson fit fails to converge or the estimate is invalid, fitting
falls back to `family.init_eta(y)` and `aux=0.1`. Other links use these
defaults directly. A warm start or `max_iter=0` skips the Poisson fit.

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

