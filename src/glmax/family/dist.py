# pattern: Functional Core

from abc import abstractmethod
from typing import ClassVar, TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as rdm
import jax.scipy.stats as jaxstats

from equinox import AbstractVar
from jax.scipy.special import betainc, xlogy
from jaxtyping import Array, Scalar

from . import _nb2
from .links import (
    AbstractLink,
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


if TYPE_CHECKING:
    from typing import ClassVar as AbstractClassVar
else:
    from equinox import AbstractClassVar


def _resolve_aux(disp: Scalar, aux: Scalar | None) -> Scalar:
    return disp if aux is None else aux


class ExponentialDispersionFamily(eqx.Module):
    r"""Abstract base for one-parameter exponential dispersion family distributions.

    A GLM models the conditional mean $\mu = \mathrm{E}(Y \mid X)$ via a link
    function $g$ such that $g(\mu) = \eta = X \beta + \mathrm{offset}$.

    Subclasses implement the family-specific density, variance function, and split
    `(disp, aux)` handling, where `disp` stores the dispersion parameter $\phi$ and
    `aux` stores optional family-specific state $a$.
    """

    glink: AbstractVar[AbstractLink]
    is_discrete: AbstractClassVar[bool]

    # A fixed dispersion always uses the family's default, even on a warm start.
    _fixed_dispersion: ClassVar[bool] = False
    _links: AbstractClassVar[list[type[AbstractLink]]]
    _bounds: AbstractClassVar[tuple[float, float]]

    def __check_init__(self):
        if not any([isinstance(self.glink, link) for link in self._links]):
            raise ValueError(f"Link {self.glink} is invalid for Family {self}")

    @abstractmethod
    def negloglikelihood(
        self,
        y: Array,
        eta: Array,
        disp: Scalar = 0.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Compute per-observation negative log-likelihood contributions.

        This returns the vector of contributions
        $-\log p(y_i \mid \eta_i, \phi, a)$, where $y$ is the response
        vector, $\eta$ is the linear predictor, $\phi$ is the dispersion
        scalar, and $a$ is optional auxiliary state. Callers that need a
        scalar objective must reduce explicitly, usually with `jnp.sum(...)`.

        **Arguments:**

        - `y`: observed responses, shape `(n,)`.
        - `eta`: linear predictor, shape `(n,)`.
        - `disp`: dispersion parameter, scalar.
        - `aux`: optional family-specific auxiliary scalar.

        **Returns:**

        Negative log-likelihood contributions, shape `(n,)`.
        """

    @abstractmethod
    def variance(self, mu: Array, disp: Scalar = 0.0, aux: Scalar | None = None) -> Array:
        r"""Variance function $V(\mu)$.

        This returns the family-specific variance expression evaluated at
        the mean response $\mu$. The dispersion scalar $\phi$ is passed via
        `disp` when the family uses it.

        **Arguments:**

        - `mu`: mean parameter, shape `(n,)`.
        - `disp`: dispersion parameter, scalar.
        - `aux`: optional family-specific auxiliary scalar.

        **Returns:**

        Variance, shape `(n,)`.
        """

    @abstractmethod
    def cdf(
        self,
        y: Array,
        mu: Array,
        disp: Scalar = 0.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Cumulative distribution function for the family.

        This returns $F(y_i \mid \mu_i, \phi, a)$ elementwise, where $F$ is
        the fitted cumulative distribution function.

        **Arguments:**

        - `y`: observed responses, shape `(n,)`.
        - `mu`: fitted means, shape `(n,)`.
        - `disp`: dispersion parameter, scalar.
        - `aux`: optional family-specific auxiliary scalar.

        **Returns:**

        CDF values $F(y_i \mid \mu_i)$, shape `(n,)`, values in `[0, 1]`.
        """

    @abstractmethod
    def deviance_contribs(
        self,
        y: Array,
        mu: Array,
        disp: Scalar = 0.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Per-observation deviance contributions for the family.

        The returned vector contains one deviance contribution $d_i$ for
        each observation $i$.

        **Arguments:**

        - `y`: observed responses, shape `(n,)`.
        - `mu`: fitted means, shape `(n,)`.
        - `disp`: dispersion parameter, scalar.
        - `aux`: optional family-specific auxiliary scalar.

        **Returns:**

        Non-negative deviance contributions, shape `(n,)`.
        """

    @abstractmethod
    def sample(
        self,
        key: Array,
        eta: Array,
        disp: Scalar = 0.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Draw samples from the family's distribution.

        Sampling uses the parameterization implied by the link-transformed
        mean $\mu = g^{-1}(\eta)$ together with the family's dispersion
        scalar $\phi$ and auxiliary state $a$ when present.

        **Arguments:**

        - `key`: JAX PRNGKey.
        - `eta`: linear predictor, shape `(n,)`.
        - `disp`: dispersion parameter, scalar.
        - `aux`: optional family-specific auxiliary scalar.

        **Returns:**

        Samples, shape `(n,)`, same dtype as JAX float default.
        """

    def calc_weight(
        self,
        eta: Array,
        disp: Scalar = 0.0,
        aux: Scalar | None = None,
    ) -> tuple[Array, Array, Array]:
        r"""Compute IRLS weights.

        Clips $\mu$ to `_bounds` and variance to `(tiny, inf)` before
        computing the working weights. This returns $(\mu, g'(\mu), w)$ where
        $w = 1 / \left(V(\mu) [g'(\mu)]^2\right)$. Here $\mu$ is the mean
        response, $V(\mu)$ is the family variance function, and $g$ is the
        link function.

        **Arguments:**

        - `eta`: linear predictor, shape `(n,)`.
        - `disp`: dispersion parameter, scalar.
        - `aux`: optional family-specific auxiliary scalar.

        **Returns:**

        Tuple `(mu, g_deriv, weight)` each of shape `(n,)`, where
        `g_deriv` is the per-sample link derivative $g'(\mu_i)$ and
        `weight` is the per-sample GLM working weight $w_i = 1 / (V(\mu_i) [g'(\mu_i)]^2)$.
        """
        mu = jnp.clip(self.glink.inverse(eta), *self._bounds)
        v = jnp.clip(self.variance(mu, disp, aux=aux), min=jnp.finfo(float).tiny)
        g_deriv = self.glink.deriv(mu)
        w = 1.0 / (v * g_deriv**2)
        return mu, g_deriv, w

    def _working_residual_and_weight(
        self, y: Array, eta: Array, disp: Scalar, aux: Scalar | None
    ) -> tuple[Array, Array]:
        """Return the working residual (y - mu) g'(mu) and its Fisher weight."""
        mu, derivative, weight = self.calc_weight(eta, disp, aux)
        return (y - mu) * derivative, weight

    def response_mean(
        self,
        eta: Array,
        disp: Scalar = 0.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Return the fitted mean on the response scale.

        The default response mean is the inverse-link value
        $\mu = g^{-1}(\eta)$. Families whose link parameter differs from the
        observed response scale override this method.

        **Arguments:**

        - `eta`: linear predictor, shape `(n,)`.
        - `disp`: dispersion parameter, scalar.
        - `aux`: optional family-specific auxiliary scalar.

        **Returns:**

        Mean response, shape `(n,)`, on the same scale as `y`.
        """
        del disp, aux
        return self.glink.inverse(eta)

    def init_eta(self, y: Array) -> Array:
        """Return the starting linear predictor on the link scale.

        The response already reflects any exposure. Use this predictor
        directly without adding the offset again.
        """
        return self.glink((y + y.mean()) / 2)

    def update_nuisance(
        self,
        X: Array,
        y: Array,
        eta: Array,
        disp: Scalar,
        step_size: Scalar = 1.0,
        aux: Scalar | None = None,
    ) -> tuple[Array, Array | None]:
        r"""Update nuisance parameters during one fitting iteration.

        The default implementation keeps both parameters unchanged. Families
        that estimate dispersion $\phi$ or an auxiliary parameter override this
        method to update the corresponding value.

        **Arguments:**

        - `X`: design matrix, shape `(n, p)`.
        - `y`: observed responses, shape `(n,)`.
        - `eta`: linear predictor at current iteration, shape `(n,)`.
        - `disp`: current EDM dispersion scalar.
        - `step_size`: step-size multiplier for the nuisance update.
        - `aux`: optional family-specific auxiliary scalar.

        **Returns:**

        Tuple `(new_disp, new_aux)`.
        """
        del X, y, eta, step_size
        return disp, aux

    def _joint_stationary(self, X: Array, y: Array, eta: Array, aux: Array, tol: float) -> Array:
        """Apply any additional stationarity check for jointly fitted parameters."""
        return jnp.array(True)

    def init_nuisance(self) -> tuple[Array, Array | None]:
        r"""Return the default nuisance parameters for a fit.

        **Returns:**

        The initial `(disp, aux)` pair. By default, dispersion starts at
        1.0 and the family has no auxiliary parameter.
        """
        return jnp.array(1.0), None

    def init_nuisance_from(self, disp: Array, aux: Array | None = None) -> tuple[Array, Array | None]:
        r"""Apply the family's nuisance parameter rules to a warm start.

        **Arguments:**

        - `disp`: starting dispersion. Fixed-dispersion families keep
          their default value.
        - `aux`: optional starting value for a family-specific parameter.
          Families without auxiliary state ignore this value.

        **Returns:**

        The starting `(disp, aux)` pair. Missing auxiliary values use the
        default from `init_nuisance()`.
        """
        default_disp, default_aux = self.init_nuisance()
        if self._fixed_dispersion:
            disp = default_disp
        if aux is None or default_aux is None:
            aux = default_aux
        return disp, aux


class Gaussian(ExponentialDispersionFamily):
    r"""Gaussian (normal) exponential family with density

    $$f(y \mid \mu, \phi) = \frac{1}{\sqrt{2\pi\phi}}
    \exp\!\left(-\frac{(y - \mu)^2}{2\phi}\right)$$

    The mean is $\mu \in \mathbb{R}$, the dispersion is $\phi = \sigma^2 > 0$,
    and the variance function is $V(\mu) = 1$, so $\mathrm{Var}(Y \mid \mu) = \phi$.

    The canonical link is the identity $g(\mu) = \mu$. Gaussian stores
    dispersion in `disp` and ignores `aux`.
    """

    glink: AbstractLink = IdentityLink()
    is_discrete: ClassVar[bool] = False
    _links: ClassVar[list[type[AbstractLink]]] = [IdentityLink, LogLink, PowerLink]
    _bounds: ClassVar[tuple[float, float]] = (-jnp.inf, jnp.inf)

    def __init__(self, glink: AbstractLink = IdentityLink()) -> None:
        r"""Construct a Gaussian family.

        **Arguments:**

        - `glink`: link function (default: `IdentityLink()`).
        """
        self.glink = glink

    def negloglikelihood(
        self,
        y: Array,
        eta: Array,
        disp: Scalar = 1.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Gaussian negative log-likelihood contributions.

        This evaluates the Gaussian log density with mean
        $\mu = g^{-1}(\eta)$ and variance $\phi = \sigma^2$.

        **Arguments:**

        - `y`: observed responses, shape `(n,)`.
        - `eta`: linear predictor, shape `(n,)`.
        - `disp`: variance $\phi = \sigma^2$, scalar. When `disp <= 0` (for
          example the
          IRLS sentinel `0.0` before dispersion estimation is wired in),
          falls back to `1.0` so the contributions remain finite and comparable.
        - `aux`: ignored.

        **Returns:**

        Negative log-likelihood contributions, shape `(n,)`.
        """
        del aux
        mu = self.glink.inverse(eta)
        safe_disp = jnp.where(disp > 0, disp, 1.0)
        return -jaxstats.norm.logpdf(y, mu, jnp.sqrt(safe_disp))

    def variance(self, mu: Array, disp: Scalar = 1.0, aux: Scalar | None = None) -> Array:
        r"""Gaussian variance term $\phi V(\mu) = \phi$.

        When `disp <= 0` (e.g. the IRLS sentinel `0.0` on the first step
        before dispersion estimation is available), falls back to `1.0` so
        the first-step weight is unit weight and the WLS step is equivalent
        to OLS (uniform weights, correct for identity-link Gaussian). For the
        Gaussian family the unit variance function is $V(\mu) = 1$, so the
        full variance is $\phi V(\mu) = \phi$.

        **Arguments:**

        - `mu`: mean, shape `(n,)`.
        - `disp`: dispersion scalar $\phi = \sigma^2$.
        - `aux`: ignored.

        **Returns:**

        $\sigma^2 \cdot \mathbf{1}$, shape `(n,)`.
        """
        del aux
        safe_disp = jnp.where(disp > 0, disp, 1.0)
        return jnp.ones_like(mu) * safe_disp

    def update_nuisance(
        self,
        X: Array,
        y: Array,
        eta: Array,
        disp: Scalar,
        step_size: Scalar = 1.0,
        aux: Scalar | None = None,
    ) -> tuple[Array, Array | None]:
        r"""Compute RSS/df and return as the updated `(disp, aux)` pair.

        This sets $\hat{\phi} = \mathrm{RSS} / (n - p)$, where
        $\mathrm{RSS} = \sum_i (y_i - \mu_i)^2$.

        **Arguments:**

        - `X`: design matrix, shape `(n, p)`.
        - `y`: responses, shape `(n,)`.
        - `eta`: linear predictor at current iteration, shape `(n,)`.
        - `disp`: unused.
        - `step_size`: unused.
        - `aux`: ignored.

        **Returns:**

        `(\hat{\phi}, None)` where $\hat{\phi} = \mathrm{RSS} / (n - p)$.
        When $n \le p$ (saturated or over-parameterised design), the denominator
        is clamped to 1 to keep the result finite and non-negative.
        """
        del disp, step_size, aux
        mu = self.glink.inverse(eta)
        n, p = X.shape
        df = jnp.maximum(n - p, 1)
        return jnp.sum((y - mu) ** 2) / df, None

    def sample(
        self,
        key: Array,
        eta: Array,
        disp: Scalar = 1.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Sample from $\mathcal{N}(\mu, \sigma^2)$ where $\mu = g^{-1}(\eta)$.

        Here $\mu$ is the mean response and $\sigma^2 = \phi$ is the Gaussian
        variance.

        **Arguments:**

        - `key`: JAX PRNGKey.
        - `eta`: linear predictor, shape `(n,)`.
        - `disp`: variance $\sigma^2$, scalar.
        - `aux`: ignored.

        **Returns:**

        Gaussian samples, shape `(n,)`.
        """
        del aux
        mu = self.glink.inverse(eta)
        safe_disp = jnp.where(disp > 0, disp, 1.0)
        return mu + rdm.normal(key, shape=mu.shape) * jnp.sqrt(safe_disp)

    def cdf(
        self,
        y: Array,
        mu: Array,
        disp: Scalar = 1.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Gaussian cumulative distribution function.

        This evaluates the Gaussian CDF with mean $\mu$ and variance
        $\phi = \sigma^2$.

        **Arguments:**

        - `y`: observed responses, shape `(n,)`.
        - `mu`: fitted means, shape `(n,)`.
        - `disp`: variance $\sigma^2$, scalar.
        - `aux`: ignored.

        **Returns:**

        CDF values, shape `(n,)`.
        """
        del aux
        safe_disp = jnp.where(disp > 0, disp, 1.0)
        return jaxstats.norm.cdf(y, loc=mu, scale=jnp.sqrt(safe_disp))

    def deviance_contribs(
        self,
        y: Array,
        mu: Array,
        disp: Scalar = 1.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Gaussian deviance contributions.

        **Arguments:**

        - `y`: observed responses, shape `(n,)`.
        - `mu`: fitted means, shape `(n,)`.
        - `disp`: ignored for unscaled deviance.
        - `aux`: ignored.

        **Returns:**

        Non-negative deviance contributions, shape `(n,)`.
        """
        del disp, aux
        return (y - mu) ** 2


class Binomial(ExponentialDispersionFamily):
    r"""Binomial exponential family for Bernoulli or grouped count responses.

    $$P(Y = y \mid p) = \binom{N}{y} p^y (1 - p)^{N - y},
    \quad y \in \{0, 1, \ldots, N\}$$

    The inverse link gives the success probability
    $p = g^{-1}(\eta) \in (0, 1)$. The response-scale mean returned by
    `fit(...).mu` and `predict(...)` is $\mu = Np$, matching the count scale
    of `y`. The response variance is $N p(1 - p)$ with fixed dispersion
    $\phi = 1$. When `n_trials=1` this reduces to the Bernoulli model, and
    the probability scale and response scale coincide.

    The canonical link is the logit $g(p) = \log(p / (1 - p))$.
    Binomial fixes `disp = 1.0` and ignores `aux`.
    """

    glink: AbstractLink = LogitLink()
    is_discrete: ClassVar[bool] = True
    _fixed_dispersion: ClassVar[bool] = True
    _links: ClassVar[list[type[AbstractLink]]] = [
        LogitLink,
        ProbitLink,
        CauchitLink,
        CLogLogLink,
        LogLogLink,
        LogLink,
        IdentityLink,
    ]
    _bounds: ClassVar[tuple[float, float]] = (jnp.finfo(float).tiny, 1.0 - jnp.finfo(float).eps)
    n_trials: int = eqx.field(default=1, static=True)

    def __init__(self, glink: AbstractLink = LogitLink(), n_trials: int = 1) -> None:
        r"""Construct a Binomial family.

        **Arguments:**

        - `glink`: link function (default: `LogitLink()`).
        - `n_trials`: number of Binomial trials per observation (default: `1`).
        """
        self.glink = glink
        self.n_trials = n_trials

    def calc_weight(
        self,
        eta: Array,
        disp: Scalar = 0.0,
        aux: Scalar | None = None,
    ) -> tuple[Array, Array, Array]:
        r"""Compute IRLS weights for grouped Binomial count data.

        Returns `(mu, g_deriv, weight)` where `mu = n_trials * p` is the
        expected count (same scale as `y`), `g_deriv = g'(p) / n_trials` is the
        effective link derivative, and `weight = n_trials / (p*(1-p) * g'(p)^2)`
        is the Fisher information weight.  For `n_trials=1` this reduces to the
        Bernoulli result.
        """
        del disp, aux
        prob = jnp.clip(self.glink.inverse(eta), *self._bounds)
        n = self.n_trials
        v_unit = jnp.clip(prob * (1.0 - prob), min=jnp.finfo(float).tiny)
        g_prime = self.glink.deriv(prob)
        return n * prob, g_prime / n, n / (v_unit * g_prime**2)

    def response_mean(
        self,
        eta: Array,
        disp: Scalar = 0.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Return expected success counts on the response scale."""
        del disp, aux
        prob = jnp.clip(self.glink.inverse(eta), *self._bounds)
        return self.n_trials * prob

    def negloglikelihood(
        self,
        y: Array,
        eta: Array,
        disp: Scalar = 0.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Binomial negative log-likelihood contributions.

        **Arguments:**

        - `y`: success counts in `{0, 1, ..., n_trials}`, shape `(n,)`.
        - `eta`: linear predictor, shape `(n,)`.
        - `disp`: ignored; Binomial fixes `disp = 1.0`.
        - `aux`: ignored.

        **Returns:**

        Negative log-likelihood contributions, shape `(n,)`.
        """
        del disp, aux
        return -jaxstats.binom.logpmf(y, self.n_trials, self.glink.inverse(eta))

    def variance(self, mu: Array, disp: Scalar = 0.0, aux: Scalar | None = None) -> Array:
        del disp, aux
        return mu * (1 - mu / self.n_trials)

    def init_eta(self, y: Array) -> Array:
        """Estimate the complete linear predictor from smoothed success proportions."""
        return self.glink((y + 0.5) / (self.n_trials + 1.0))

    def sample(
        self,
        key: Array,
        eta: Array,
        disp: Scalar = 0.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Sample from $\mathrm{Binomial}(N, \mu)$ where $\mu = g^{-1}(\eta)$.

        **Arguments:**

        - `key`: JAX PRNGKey.
        - `eta`: linear predictor, shape `(n,)`.
        - `disp`: ignored; Binomial fixes `disp = 1.0`.
        - `aux`: ignored.

        **Returns:**

        Integer-valued count samples, shape `(n,)`.
        """
        del disp, aux
        mu = self.glink.inverse(eta)
        return rdm.binomial(key, n=self.n_trials, p=mu, shape=mu.shape).astype(jnp.float64)

    def cdf(
        self,
        y: Array,
        mu: Array,
        disp: Scalar = 0.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Binomial cumulative distribution function.

        **Arguments:**

        - `y`: success counts in `{0, 1, ..., n_trials}`, shape `(n,)`.
        - `mu`: fitted mean success counts, shape `(n,)`.
        - `disp`: ignored.
        - `aux`: ignored.

        **Returns:**

        CDF values, shape `(n,)`.
        """
        del disp, aux
        mu_ = jnp.clip(mu / self.n_trials, *self._bounds)
        n = self.n_trials
        # P(Y <= y; n, p) = I_{1-p}(n-y, y+1) = betainc(n-y, y+1, 1-p) for y < n
        return jnp.where(y >= n, 1.0, betainc(n - y, y + 1, 1.0 - mu_))

    def deviance_contribs(
        self,
        y: Array,
        mu: Array,
        disp: Scalar = 0.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Binomial deviance contributions.

        **Arguments:**

        - `y`: success counts in `{0, 1, ..., n_trials}`, shape `(n,)`.
        - `mu`: fitted mean success counts, shape `(n,)`.
        - `disp`: ignored.
        - `aux`: ignored.

        **Returns:**

        Non-negative deviance contributions, shape `(n,)`.
        """
        del disp, aux
        n = self.n_trials
        mu_ = jnp.clip(mu / self.n_trials, *self._bounds)
        compl = n - y
        return 2.0 * (xlogy(y, y) + xlogy(compl, compl) - n * jnp.log(n) - xlogy(y, mu_) - xlogy(compl, 1.0 - mu_))


class Poisson(ExponentialDispersionFamily):
    r"""Poisson exponential family for count responses with PMF

    $$P(Y = y \mid \mu) = \frac{e^{-\mu} \mu^y}{y!},
    \quad y \in \{0, 1, 2, \ldots\}$$

    The mean is $\mu > 0$ and the variance function is $V(\mu) = \mu$, so
    $\mathrm{Var}(Y \mid \mu) = \mu$ with fixed dispersion $\phi = 1$.

    The canonical link is $g(\mu) = \log(\mu)$. Poisson fixes `disp = 1.0`
    and ignores `aux`.
    """

    glink: AbstractLink = LogLink()
    is_discrete: ClassVar[bool] = True
    _fixed_dispersion: ClassVar[bool] = True
    _links: ClassVar[list[type[AbstractLink]]] = [IdentityLink, LogLink, SqrtLink]
    _bounds: ClassVar[tuple[float, float]] = (jnp.finfo(float).tiny, jnp.inf)

    def __init__(self, glink: AbstractLink = LogLink()) -> None:
        r"""Construct a Poisson family.

        **Arguments:**

        - `glink`: link function (default: `LogLink()`).
        """
        self.glink = glink

    def negloglikelihood(
        self,
        y: Array,
        eta: Array,
        disp: Scalar = 0.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Poisson negative log-likelihood contributions.

        This uses the Poisson likelihood with rate $\mu = g^{-1}(\eta)$.

        **Arguments:**

        - `y`: count responses, shape `(n,)`.
        - `eta`: linear predictor, shape `(n,)`.
        - `disp`: ignored; Poisson fixes `disp = 1.0`.
        - `aux`: ignored.

        **Returns:**

        Negative log-likelihood contributions, shape `(n,)`.
        """
        del disp, aux
        return -jaxstats.poisson.logpmf(y, self.glink.inverse(eta))

    def variance(self, mu: Array, disp: Scalar = 0.0, aux: Scalar | None = None) -> Array:
        del disp, aux
        return mu

    def sample(
        self,
        key: Array,
        eta: Array,
        disp: Scalar = 0.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Sample from $\mathrm{Poisson}(\mu)$ where $\mu = g^{-1}(\eta)$.

        **Arguments:**

        - `key`: JAX PRNGKey.
        - `eta`: linear predictor, shape `(n,)`.
        - `disp`: ignored; Poisson fixes `disp = 1.0`.
        - `aux`: ignored.

        **Returns:**

        Count samples, shape `(n,)`.
        """
        del disp, aux
        lam = self.glink.inverse(eta)
        return rdm.poisson(key, lam=lam).astype(jnp.float64)

    def cdf(
        self,
        y: Array,
        mu: Array,
        disp: Scalar = 0.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Poisson cumulative distribution function.

        **Arguments:**

        - `y`: count responses, shape `(n,)`.
        - `mu`: fitted means (rates), shape `(n,)`.
        - `disp`: ignored.
        - `aux`: ignored.

        **Returns:**

        CDF values, shape `(n,)`.
        """
        del disp, aux
        return jaxstats.poisson.cdf(y, mu=mu)

    def deviance_contribs(
        self,
        y: Array,
        mu: Array,
        disp: Scalar = 0.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Poisson deviance contributions.

        **Arguments:**

        - `y`: count responses, shape `(n,)`.
        - `mu`: fitted means (rates), shape `(n,)`.
        - `disp`: ignored.
        - `aux`: ignored.

        **Returns:**

        Non-negative deviance contributions, shape `(n,)`.
        """
        del disp, aux
        mu = jnp.clip(mu, *self._bounds)
        return 2.0 * (xlogy(y, y) - xlogy(y, mu) - (y - mu))


class NegativeBinomial(ExponentialDispersionFamily):
    r"""Negative-binomial (NB-2) exponential family for overdispersed counts with PMF

    $$P(Y = y \mid \mu, \alpha) = \binom{y + r - 1}{y}
    \left(\frac{r}{r + \mu}\right)^r \left(\frac{\mu}{r + \mu}\right)^y,
    \quad r = 1/\alpha, \; y \in \{0, 1, 2, \ldots\}$$

    The mean is $\mu > 0$, the overdispersion is $\alpha > 0$, and the
    variance function is $V(\mu) = \mu + \alpha\mu^2$ with fixed $\phi = 1$.
    As $\alpha \to 0$ the distribution converges to Poisson.

    Negative Binomial fixes `disp = 1.0` and stores overdispersion in `aux`.
    """

    glink: AbstractLink = LogLink()
    is_discrete: ClassVar[bool] = True
    _fixed_dispersion: ClassVar[bool] = True
    _links: ClassVar[list[type[AbstractLink]]] = [IdentityLink, LogLink, PowerLink]
    _bounds: ClassVar[tuple[float, float]] = (jnp.finfo(float).tiny, jnp.inf)

    def __init__(self, glink: AbstractLink = LogLink()) -> None:
        r"""Construct a Negative Binomial family.

        **Arguments:**

        - `glink`: link function (default: `LogLink()`).
        """
        self.glink = glink

    def calc_weight(self, eta: Array, disp: Scalar = 0.0, aux: Scalar | None = None) -> tuple[Array, Array, Array]:
        r"""Compute NB2 working weights without squaring large log-link means.

        **Arguments:**

        - `eta`: linear predictor, shape `(n,)`.
        - `disp`: legacy alpha value if `aux` is omitted.
        - `aux`: overdispersion $\alpha$.

        **Returns:**

        The mean, link derivative, and working weight for each observation.
        """
        if not isinstance(self.glink, LogLink):
            return super().calc_weight(eta, disp, aux)

        # With the log link, mu = exp(eta) and 1 / mu = exp(-eta).
        alpha = _resolve_aux(disp, aux)
        mu = self.glink.inverse(eta)
        tiny = jnp.finfo(mu.dtype).tiny
        mu = jnp.maximum(mu, tiny)
        # Mask before exp so the unused branch cannot overflow under AD.
        # At alpha=0 preserve any representable mean without reciprocating twice.
        small = (eta <= 0) | ((alpha == 0) & jnp.isfinite(mu))
        # Match the floor in the link derivative so w * g'(mu) stays near one.
        small_mu = jnp.maximum(jnp.exp(jnp.where(small, eta, 0.0)), tiny)
        large_inverse_mu = jnp.exp(jnp.where(small, 0.0, -eta))
        weight = jnp.where(small, small_mu / (1 + alpha * small_mu), 1 / (large_inverse_mu + alpha))
        return mu, 1 / mu, weight

    def _working_residual_and_weight(
        self, y: Array, eta: Array, disp: Scalar, aux: Scalar | None
    ) -> tuple[Array, Array]:
        if not isinstance(self.glink, LogLink):
            return super()._working_residual_and_weight(y, eta, disp, aux)

        mu, _, weight = self.calc_weight(eta, disp, aux)
        # Keep the unweighted residual representable even when exp(eta)
        # underflows. Raise the weight with the mean to preserve the score.
        tiny = jnp.finfo(mu.dtype).tiny
        floor = tiny * jnp.maximum(y, 1.0)
        clipped = mu <= floor
        weight = jnp.where(clipped, floor, weight)

        # Subtract first near a fit. Below half a count cancellation is
        # harmless, but differentiating the quotient can overflow as y / mu**2.
        # At the other extreme avoid squaring a large mean during AD.
        moderate = (mu >= 0.5) & (mu <= 1 / jnp.sqrt(tiny))
        safe_mu = jnp.exp(jnp.where(moderate, eta, 0.0))
        inverse = jnp.exp(jnp.where(moderate | clipped, 0.0, -eta))
        residual = jnp.where(moderate, (y - safe_mu) / safe_mu, y * inverse - 1)
        # At the floor, y / (tiny * max(y, 1)) simplifies before division.
        return jnp.where(clipped, jnp.minimum(y, 1.0) / tiny - 1, residual), weight

    def negloglikelihood(
        self,
        y: Array,
        eta: Array,
        disp: Scalar = 1.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Negative-binomial negative log-likelihood contributions.

        The likelihood has a differentiable Poisson limit at $\alpha=0$.
        The log link uses $\eta$ directly even when $\exp(\eta)$ would overflow.

        **Arguments:**

        - `y`: count responses, shape `(n,)`.
        - `eta`: linear predictor, shape `(n,)`.
        - `disp`: fixed at `1.0` in fits. Used as the legacy alpha value if `aux` is omitted.
        - `aux`: overdispersion $\alpha \geq 0$, scalar.

        **Returns:**

        Negative log-likelihood contributions, shape `(n,)`.
        """
        alpha = _resolve_aux(disp, aux)
        if isinstance(self.glink, LogLink):
            log_mu = eta
        else:
            log_mu = jnp.log(jnp.clip(self.glink.inverse(eta), *self._bounds))
        return _nb2.negloglikelihood(y, log_mu, alpha)

    def variance(self, mu: Array, disp: Scalar = 1.0, aux: Scalar | None = None) -> Array:
        alpha = _resolve_aux(disp, aux)
        return mu + alpha * (mu**2)

    def sample(
        self,
        key: Array,
        eta: Array,
        disp: Scalar = 1.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Sample from $\mathrm{NB}(r, \mu)$ via Gamma-Poisson mixture.

        $\mathrm{NB}(r, \mu)$ is equivalent to $\mathrm{Poisson}(\lambda)$ where
        $\lambda \sim \mathrm{Gamma}(r, \mu/r)$. Here $r = 1 / \alpha$, where
        $\alpha$ is the overdispersion parameter.

        **Arguments:**

        - `key`: JAX PRNGKey.
        - `eta`: linear predictor, shape `(n,)`.
        - `disp`: fixed at `1.0`; ignored when `aux` is provided.
        - `aux`: overdispersion $\alpha > 0$, scalar.

        **Returns:**

        Count samples, shape `(n,)`.
        """
        key1, key2 = rdm.split(key)
        mu = self.glink.inverse(eta)
        alpha = _resolve_aux(disp, aux)
        r = 1.0 / alpha
        # jax.random.gamma samples Gamma(a=r, scale=1); multiply by mu/r to get Gamma(a=r, scale=mu/r)
        gamma_sample = rdm.gamma(key1, r, shape=mu.shape) * (mu / r)
        return rdm.poisson(key2, lam=gamma_sample).astype(jnp.float64)

    def alpha_score_and_hessian(self, X: Array, y: Array, eta: Array, alpha: Scalar) -> tuple[Array, Array]:
        r"""Gradient and Hessian of the summed negative log-likelihood w.r.t. $\alpha$.

        Here $\alpha > 0$ is the Negative Binomial overdispersion parameter.

        **Arguments:**

        - `X`: design matrix (unused, kept for API symmetry).
        - `y`: observed counts, shape `(n,)`.
        - `eta`: linear predictor, shape `(n,)`.
        - `alpha`: overdispersion $\alpha > 0$, scalar.

        **Returns:**

        Tuple `(score, hessian)` — scalar gradient and scalar second derivative.
        """

        def _ll(alpha):
            return jnp.sum(self.negloglikelihood(y, eta, aux=alpha))

        _alpha_score = jax.grad(_ll)
        _alpha_hess = jax.hessian(_ll)
        return _alpha_score(alpha), _alpha_hess(alpha)

    def log_alpha_score_and_hessian(self, X: Array, y: Array, eta: Array, log_alpha: Scalar) -> tuple[Array, Array]:
        r"""Gradient and Hessian of the summed negative log-likelihood w.r.t. $\log\alpha$.

        Differentiates in log-space to ensure $\alpha > 0$ throughout Newton
        steps. Here $\log \alpha$ is the unconstrained parameter used for
        Newton updates.

        **Arguments:**

        - `X`: design matrix (unused, kept for API symmetry).
        - `y`: observed counts, shape `(n,)`.
        - `eta`: linear predictor, shape `(n,)`.
        - `log_alpha`: $\log\alpha$, scalar.

        **Returns:**

        Tuple `(score, hessian)` — scalar gradient and scalar second derivative.
        """

        def _ll(log_alpha_):
            alpha_ = jnp.exp(log_alpha_)
            return jnp.sum(self.negloglikelihood(y, eta, aux=alpha_))

        _alpha_score = jax.grad(_ll)
        _alpha_hess = jax.hessian(_ll)

        return _alpha_score(log_alpha), _alpha_hess(log_alpha)

    def _joint_stationary(self, X: Array, y: Array, eta: Array, aux: Array, tol: float) -> Array:
        """Check the accepted fit for feasible coefficient and dispersion descent."""

        def objective(predictor, alpha):
            return jnp.sum(self.negloglikelihood(y, predictor, aux=alpha))

        eta_grad, gradient = jax.grad(objective, argnums=(0, 1))(eta, aux)
        score = X.T @ eta_grad
        # Scale each column so changing its units leaves the test unchanged.
        rms = jnp.sqrt(jnp.mean(X**2, axis=0))
        beta_error = jnp.abs(score) / jnp.where(rms > 0, rms, 1.0)

        # The log-alpha gradient vanishes near zero even far from an optimum.
        # At a bound, ignore only gradients pointing downhill out of bounds.
        projected = jnp.where(aux <= _nb2.ALPHA_MIN, jnp.minimum(gradient, 0.0), gradient)
        projected = jnp.where(aux >= _nb2.ALPHA_MAX, jnp.maximum(projected, 0.0), projected)
        # At large alpha the raw derivative can be tiny even when a relative
        # change would improve the fit. Check both alpha and log-alpha scales.
        alpha_error = jnp.abs(projected) * jnp.maximum(1.0, aux)
        limit = y.size * tol
        return jnp.all(beta_error <= limit) & jnp.isfinite(gradient) & (alpha_error <= limit)

    def update_nuisance(
        self,
        X: Array,
        y: Array,
        eta: Array,
        disp: Scalar,
        step_size: Scalar = 0.1,
        aux: Scalar | None = None,
    ) -> tuple[Array, Array]:
        r"""Update $\log\alpha$ with a safeguarded Newton step.

        Use the downhill direction when curvature is nonpositive. Limit the
        change to one log unit before damping and halve the step until the
        negative log-likelihood is finite and does not increase beyond
        floating-point roundoff. Keep the previous alpha if no trial
        succeeds after 30 halvings.

        **Arguments:**

        - `X`: design matrix, shape `(n, p)`.
        - `y`: observed counts, shape `(n,)`.
        - `eta`: linear predictor at current iteration, shape `(n,)`.
        - `disp`: ignored; Negative Binomial fixes `disp = 1.0`.
        - `step_size`: Newton step damping factor (default `0.1`).
        - `aux`: current overdispersion $\alpha > 0$.

        **Returns:**

        `(1.0, new_alpha)`.
        """
        alpha = jnp.clip(_resolve_aux(disp, aux), _nb2.ALPHA_MIN, _nb2.ALPHA_MAX)
        log_alpha = jnp.log(alpha)
        score, hess = self.log_alpha_score_and_hessian(X, y, eta, log_alpha)
        # Nonpositive curvature can send Newton uphill. In that case subtract
        # the gradient sign, keeping the division safe in both JAX branches.
        curvature = jnp.where(hess > 0, hess, 1.0)
        direction = jnp.where(hess > 0, jnp.clip(score / curvature, -1.0, 1.0), jnp.sign(score))
        baseline = jnp.sum(self.negloglikelihood(y, eta, aux=alpha))

        # Roundoff at a stationary point must not damp the local derivative.
        slack = 8 * jnp.finfo(baseline.dtype).eps * jnp.maximum(1.0, jnp.abs(baseline))

        def trial(halvings):
            change = step_size * direction * 0.5**halvings
            # Clip in alpha space so a boundary solution lands exactly on the bound.
            return jnp.clip(alpha * jnp.exp(-change), _nb2.ALPHA_MIN, _nb2.ALPHA_MAX)

        def acceptable(candidate):
            objective = jnp.sum(self.negloglikelihood(y, eta, aux=candidate))
            return jnp.isfinite(objective) & (objective <= baseline + slack)

        # Only the discrete step selection is outside the derivative path.
        halvings = jax.lax.while_loop(lambda k: (k < 30) & ~acceptable(trial(k)), lambda k: k + 1, 0)
        candidate = trial(halvings)
        return jnp.array(1.0), jnp.where(acceptable(candidate), candidate, alpha)

    def init_nuisance(self) -> tuple[Array, Array]:
        r"""Return the default Negative Binomial nuisance parameters.

        **Returns:**

        The pair `(1.0, 0.1)`. GLM dispersion is fixed at 1.0 and
        overdispersion $\alpha$ starts at 0.1.
        """
        return jnp.array(1.0), jnp.array(0.1)

    def cdf(
        self,
        y: Array,
        mu: Array,
        disp: Scalar = 1.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Negative-binomial cumulative distribution function.

        **Arguments:**

        - `y`: count responses, shape `(n,)`.
        - `mu`: fitted means, shape `(n,)`.
        - `disp`: legacy alpha carrier (used if `aux` is `None`).
        - `aux`: overdispersion $\alpha > 0$, scalar.

        **Returns:**

        CDF values, shape `(n,)`.
        """
        alpha = _resolve_aux(disp, aux)
        r = 1.0 / alpha
        p_fail = r / (r + mu)
        return betainc(r, jnp.floor(y) + 1.0, p_fail)

    def deviance_contribs(
        self,
        y: Array,
        mu: Array,
        disp: Scalar = 1.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Negative-binomial deviance contributions.

        **Arguments:**

        - `y`: count responses, shape `(n,)`.
        - `mu`: fitted means, shape `(n,)`.
        - `disp`: legacy alpha carrier (used if `aux` is `None`).
        - `aux`: overdispersion $\alpha > 0$, scalar.

        **Returns:**

        Non-negative deviance contributions, shape `(n,)`.
        """
        alpha = _resolve_aux(disp, aux)
        r = 1.0 / alpha
        mu = jnp.clip(mu, *self._bounds)
        log_ratio = jnp.log1p(mu / r) - jnp.log1p(y / r)
        return 2.0 * ((y + r) * log_ratio + xlogy(y, y) - xlogy(y, mu))


class Gamma(ExponentialDispersionFamily):
    r"""Gamma exponential family with density

    $$f(y \mid \mu, \phi) = \frac{y^{1/\phi - 1} \exp(-y / (\mu\phi))}
    {\Gamma(1/\phi)(\mu\phi)^{1/\phi}}$$

    The mean is $\mu > 0$ and the variance is $\phi V(\mu)$ with
    $V(\mu) = \mu^2$.

    The canonical link for Gamma is `InverseLink` ($g(\mu) = 1/\mu$).
    Gamma uses `disp` as EDM dispersion and ignores `aux`.
    """

    glink: AbstractLink = InverseLink()
    is_discrete: ClassVar[bool] = False
    _links: ClassVar[list[type[AbstractLink]]] = [IdentityLink, InverseLink, LogLink]
    _bounds: ClassVar[tuple[float, float]] = (jnp.finfo(float).tiny, jnp.inf)

    def __init__(self, glink: AbstractLink = InverseLink()) -> None:
        r"""Construct a Gamma family.

        **Arguments:**

        - `glink`: link function (default: `InverseLink()`).
        """
        self.glink = glink

    def negloglikelihood(
        self,
        y: Array,
        eta: Array,
        disp: Scalar = 1.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Gamma negative log-likelihood contributions.

        Uses `jax.scipy.stats.gamma.logpdf` with shape $k = 1/\phi$ and
        scale $\theta = \mu \phi$.

        When `disp <= 0` (e.g. the IRLS sentinel `0.0` before dispersion
        estimation is wired in), falls back to `1.0` so the contributions
        remain finite. The Gamma shape-scale parameterization uses
        $k = 1 / \phi$ and $\theta = \mu \phi$, where $\phi$ is the
        dispersion scalar.

        **Arguments:**

        - `y`: positive responses, shape `(n,)`.
        - `eta`: linear predictor, shape `(n,)`.
        - `disp`: dispersion $\phi > 0$, scalar.
        - `aux`: ignored.

        **Returns:**

        Negative log-likelihood contributions, shape `(n,)`.
        """
        del aux
        safe_disp = jnp.where(disp > 0, disp, 1.0)
        mu = jnp.clip(self.glink.inverse(eta), *self._bounds)
        k = 1.0 / safe_disp
        theta = mu * safe_disp
        return -jaxstats.gamma.logpdf(y, a=k, scale=theta)

    def variance(self, mu: Array, disp: Scalar = 1.0, aux: Scalar | None = None) -> Array:
        r"""Gamma variance term $\phi V(\mu) = \phi \mu^2$.

        When `disp <= 0` (e.g. the IRLS sentinel `0.0` on the first step
        before dispersion estimation is available), falls back to `1.0` so
        the first-step weights remain finite. The unit variance function is
        $V(\mu) = \mu^2$, so the full variance is
        $\phi V(\mu) = \phi \mu^2$.

        **Arguments:**

        - `mu`: mean, shape `(n,)`.
        - `disp`: dispersion $\phi$, scalar.
        - `aux`: ignored.

        **Returns:**

        $\phi \mu^2$, shape `(n,)`.
        """
        del aux
        safe_disp = jnp.where(disp > 0, disp, 1.0)
        return safe_disp * mu**2

    def sample(
        self,
        key: Array,
        eta: Array,
        disp: Scalar = 1.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Sample from $\mathrm{Gamma}(k, \theta)$ where $k = 1/\phi$, $\theta = \mu\phi$.

        Here $k$ is the Gamma shape parameter and $\theta$ is the Gamma scale
        parameter.

        **Arguments:**

        - `key`: JAX PRNGKey.
        - `eta`: linear predictor, shape `(n,)`.
        - `disp`: dispersion $\phi > 0$, scalar.
        - `aux`: ignored.

        **Returns:**

        Positive samples, shape `(n,)`.
        """
        del aux
        mu = jnp.clip(self.glink.inverse(eta), *self._bounds)
        disp = jnp.clip(disp, min=jnp.finfo(float).tiny)
        k = 1.0 / disp
        theta = mu * disp
        return rdm.gamma(key, k, shape=mu.shape) * theta

    def cdf(
        self,
        y: Array,
        mu: Array,
        disp: Scalar = 1.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Gamma cumulative distribution function.

        **Arguments:**

        - `y`: positive responses, shape `(n,)`.
        - `mu`: fitted means, shape `(n,)`.
        - `disp`: dispersion $\phi > 0$, scalar.
        - `aux`: ignored.

        **Returns:**

        CDF values, shape `(n,)`.
        """
        del aux
        safe_disp = jnp.where(disp > 0, disp, 1.0)
        mu_ = jnp.clip(mu, *self._bounds)
        k = 1.0 / safe_disp
        theta = mu_ * safe_disp
        return jaxstats.gamma.cdf(y, a=k, scale=theta)

    def deviance_contribs(
        self,
        y: Array,
        mu: Array,
        disp: Scalar = 1.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Gamma deviance contributions.

        **Arguments:**

        - `y`: positive responses, shape `(n,)`.
        - `mu`: fitted means, shape `(n,)`.
        - `disp`: ignored for unscaled deviance.
        - `aux`: ignored.

        **Returns:**

        Non-negative deviance contributions, shape `(n,)`.
        """
        del disp, aux
        relative_residual = (y - mu) / mu
        return 2.0 * (relative_residual - jnp.log1p(relative_residual))


class InverseGaussian(ExponentialDispersionFamily):
    r"""Inverse-Gaussian exponential family with density

    $$f(y \mid \mu, \phi) = \left(\frac{1}{2\pi\phi y^3}\right)^{1/2}
    \exp\!\left(-\frac{(y - \mu)^2}{2\phi\mu^2 y}\right), \quad y > 0$$

    The mean is $\mu > 0$ and the variance is $\phi V(\mu)$ with
    $V(\mu) = \mu^3$.

    The canonical link is $g(\mu) = \mu^{-2}$, i.e. `PowerLink(-2.0)`.
    Inverse Gaussian uses `disp` as EDM dispersion and ignores `aux`.
    """

    glink: AbstractLink = PowerLink(-2.0)
    is_discrete: ClassVar[bool] = False
    _links: ClassVar[list[type[AbstractLink]]] = [PowerLink, InverseLink, LogLink, IdentityLink]
    _bounds: ClassVar[tuple[float, float]] = (jnp.finfo(float).tiny, jnp.inf)

    def __init__(self, glink: AbstractLink = PowerLink(-2.0)) -> None:
        r"""Construct an InverseGaussian family.

        **Arguments:**

        - `glink`: link function (default: `PowerLink(-2.0)`).
        """
        self.glink = glink

    def negloglikelihood(
        self,
        y: Array,
        eta: Array,
        disp: Scalar = 1.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Inverse-Gaussian negative log-likelihood contributions.

        Per-observation NLL contributions including constants:

        $$\frac{1}{2}\log(2\pi\phi) + \frac{3}{2}\log y_i
        + \frac{(y_i - \mu_i)^2}{2\phi\mu_i^2 y_i}$$

        When `disp <= 0` (e.g. the IRLS sentinel `0.0` before dispersion
        estimation is wired in), falls back to `1.0` so the contributions
        remain finite.

        **Arguments:**

        - `y`: positive responses, shape `(n,)`.
        - `eta`: linear predictor, shape `(n,)`.
        - `disp`: dispersion $\phi > 0$, scalar.
        - `aux`: ignored.

        **Returns:**

        Negative log-likelihood contributions, shape `(n,)`.
        """
        del aux
        safe_disp = jnp.where(disp > 0, disp, 1.0)
        mu = jnp.clip(self.glink.inverse(eta), *self._bounds)
        return (
            0.5 * jnp.log(2.0 * jnp.pi * safe_disp) + 1.5 * jnp.log(y) + 0.5 * (y - mu) ** 2 / (safe_disp * mu**2 * y)
        )

    def variance(self, mu: Array, disp: Scalar = 1.0, aux: Scalar | None = None) -> Array:
        r"""Inverse-Gaussian variance term $\phi V(\mu) = \phi \mu^3$.

        When `disp <= 0` (e.g. the IRLS sentinel `0.0` on the first step
        before dispersion estimation is available), falls back to `1.0` so
        the first-step weights remain finite. The unit variance function is
        $V(\mu) = \mu^3$, so the full variance is $\phi V(\mu) = \phi \mu^3$.

        **Arguments:**

        - `mu`: mean, shape `(n,)`.
        - `disp`: dispersion $\phi$, scalar.
        - `aux`: ignored.

        **Returns:**

        $\phi \mu^3$, shape `(n,)`.
        """
        del aux
        safe_disp = jnp.where(disp > 0, disp, 1.0)
        return safe_disp * mu**3

    def update_nuisance(
        self,
        X: Array,
        y: Array,
        eta: Array,
        disp: Scalar,
        step_size: Scalar = 1.0,
        aux: Scalar | None = None,
    ) -> tuple[Array, None]:
        r"""Estimate Inverse Gaussian dispersion from the Pearson chi-squared statistic.

        $$\hat\phi = \frac{1}{n - p} \sum \frac{(y_i - \mu_i)^2}{\mu_i^3}$$

        **Arguments:**

        - `X`: design matrix, shape `(n, p)`.
        - `y`: positive responses, shape `(n,)`.
        - `eta`: linear predictor at current iteration, shape `(n,)`.
        - `disp`: ignored (replaced by Pearson estimate).
        - `step_size`: ignored.
        - `aux`: ignored.

        **Returns:**

        `(phi_hat, None)`.
        """
        del disp, step_size, aux
        mu = jnp.clip(self.glink.inverse(eta), *self._bounds)
        n, p = X.shape
        df = jnp.maximum(n - p, 1)
        return jnp.sum((y - mu) ** 2 / mu**3) / df, None

    def deviance_contribs(
        self,
        y: Array,
        mu: Array,
        disp: Scalar = 1.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Inverse-Gaussian deviance contributions $(y - \mu)^2 / (\mu^2 y)$.

        **Arguments:**

        - `y`: positive responses, shape `(n,)`.
        - `mu`: fitted means, shape `(n,)`.
        - `disp`: ignored for unscaled deviance.
        - `aux`: ignored.

        **Returns:**

        Non-negative deviance contributions, shape `(n,)`.
        """
        del disp, aux
        mu_ = jnp.clip(mu, *self._bounds)
        return (y - mu_) ** 2 / (mu_**2 * y)

    def cdf(
        self,
        y: Array,
        mu: Array,
        disp: Scalar = 1.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Inverse-Gaussian cumulative distribution function.

        Uses the numerically stable two-term formula with `jax.scipy.stats.norm.logcdf`
        for the second term to avoid overflow.

        **Arguments:**

        - `y`: positive responses, shape `(n,)`.
        - `mu`: fitted means, shape `(n,)`.
        - `disp`: dispersion $\phi > 0$, scalar.
        - `aux`: ignored.

        **Returns:**

        CDF values in $[0, 1]$, shape `(n,)`.
        """
        del aux
        safe_disp = jnp.where(disp > 0, disp, 1.0)
        lam = 1.0 / safe_disp
        t = jnp.sqrt(lam / y)
        term1 = jaxstats.norm.cdf(t * (y / mu - 1.0))
        term2 = jnp.exp(2.0 * lam / mu + jaxstats.norm.logcdf(-t * (y / mu + 1.0)))
        return term1 + term2

    def sample(
        self,
        key: Array,
        eta: Array,
        disp: Scalar = 1.0,
        aux: Scalar | None = None,
    ) -> Array:
        r"""Sample from the Inverse-Gaussian distribution.

        Uses the Michael-Schucany-Haas Wackerle (1976) algorithm, which
        generates exact samples in $O(1)$ per draw via a chi-squared
        acceptance step.

        **Arguments:**

        - `key`: JAX PRNGKey.
        - `eta`: linear predictor, shape `(n,)`.
        - `disp`: dispersion $\phi > 0$, scalar.
        - `aux`: ignored.

        **Returns:**

        Positive samples, shape `(n,)`.
        """
        del aux
        key1, key2 = rdm.split(key)
        mu = jnp.clip(self.glink.inverse(eta), *self._bounds)
        safe_disp = jnp.where(disp > 0, disp, 1.0)
        lam = 1.0 / safe_disp
        v = rdm.normal(key1, shape=mu.shape)
        y_chi = v**2
        x = mu + mu**2 * y_chi / (2.0 * lam) - (mu / (2.0 * lam)) * jnp.sqrt(4.0 * mu * lam * y_chi + mu**2 * y_chi**2)
        u = rdm.uniform(key2, shape=mu.shape)
        return jnp.where(u <= mu / (mu + x), x, mu**2 / x)
