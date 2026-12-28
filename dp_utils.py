"""Tight DP accounting utilities for GP posterior sampling.

Only the tightened bounds are implemented:

* the exact RDP order cutoff for unit-diagonal kernels;
* the signed rank-two covariance term with the sharp relative covariance scale;
* the improved RDP-to-DP conversion;
* the minimum of the coupled, operator, and spectral generic sensitivity bounds;
* the scalar sensitivity refinement for bounded responses and unit-diagonal kernels;
* the sharp common-core covariance comparison for unit-diagonal kernels; and
* the weighted-residual mean bounds for bounded responses, fixed noiseless
  RKHS responses, and the one-dimensional exponential kernel.

The optional ``eta`` parameter is the scale of an independent draw from the
GP prior added to the posterior draw.  For ``eta > 0`` the tightened enhanced
mechanism bound is used.
"""

from __future__ import annotations

import heapq
import math
from functools import lru_cache
from typing import Callable

import numpy as np


ACCOUNTANT_VERSION = "tight-rdp-2026-12-split-mean"


def _validate_common(n: int, r: float, kappa: float) -> None:
    if n < 1:
        raise ValueError("n must be at least 1")
    if r <= 0.0:
        raise ValueError("r must be positive")
    if not (0.0 <= kappa <= 1.0):
        raise ValueError("kappa must lie in [0, 1]")


def v_n(n: int, r: float, kappa: float) -> float:
    """Return V_n(r) = 1 - kappa^2 (n-1)/(n-1+r^2)."""
    _validate_common(n, r, kappa)
    q = r * r
    core_size = n - 1
    return (q + core_size * (1.0 - kappa) * (1.0 + kappa)) / (core_size + q)


def tau_star(n: int, r: float, kappa: float) -> float:
    """Return 1/(alpha_crit - 1) for a unit-diagonal kernel with inf |k| = kappa."""
    _validate_common(n, r, kappa)
    q = r * r
    # Solve q(n+q) tau^2 = (1-kappa^2)(1+n tau) directly to avoid
    # subtracting n from the square root in the formula for alpha_crit.
    coefficient = (1.0 - kappa) * (1.0 + kappa) / q / (n + q)
    half_linear = 0.5 * n * coefficient
    return half_linear + math.hypot(half_linear, math.sqrt(coefficient))


def alpha_crit(n: int, r: float, kappa: float) -> float:
    """Return the upper order, exact for repeatable inputs and the kernel infimum."""
    tau = tau_star(n, r, kappa)
    return 1.0 + 1.0 / tau if tau > 0.0 else math.inf


def phi_from_v(r: float, v: float) -> float:
    """Return sup_{0 <= u <= v} u/(r^2+u)^2."""
    if r <= 0.0:
        raise ValueError("r must be positive")
    if v < 0.0:
        raise ValueError("v must be nonnegative")
    u_star = min(v, r * r)
    return u_star / (r * r + u_star) ** 2


def phi_n(n: int, r: float, kappa: float) -> float:
    """Return Phi_n(r)."""
    return phi_from_v(r, v_n(n, r, kappa))


def tau_tilde(
    n: int,
    r: float,
    kappa: float,
    sigma: float,
    eta: float = 0.0,
) -> float:
    """Return the relative covariance bound after adding independent prior noise."""
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")
    if eta < 0.0:
        raise ValueError("eta must be nonnegative")
    tau = tau_star(n, r, kappa)
    # The prior dominates both posterior covariances. Combining this
    # with K_D - K_D' <= tau K_D' gives the attenuated relative bound.
    noise_ratio = eta / sigma
    return tau / (1.0 + noise_ratio * noise_ratio * (1.0 + tau))


def _coupled_supremum_upper(
    n: int,
    r: float,
    v: float,
    tolerance: float = 1e-10,
) -> float:
    """Certified numerical upper enclosure of the coupled scalar maximum."""
    if not (0.0 <= v <= 1.0 + 1e-12):
        raise ValueError("the coupled bound requires 0 <= V_n(r) <= 1")
    if v <= 0.0:
        return 0.0

    q = r * r
    scale = math.sqrt(max(0.0, n - 1.0)) / r
    peak_second = 4.0 * q / (
        math.sqrt(9.0 * q * q + 8.0 * q) + 3.0 * q
    )

    def first(u: float) -> float:
        return math.sqrt(max(0.0, u)) / (q + u)

    def second(u: float) -> float:
        return scale * u * math.sqrt(max(0.0, 1.0 - u)) / (q + u)

    def objective(u: float) -> float:
        return first(u) + second(u)

    def clip(value: float, lower: float, upper: float) -> float:
        return min(upper, max(lower, value))

    def interval_upper(lower: float, upper: float) -> float:
        return (
            first(clip(q, lower, upper))
            + second(clip(peak_second, lower, upper))
        )

    candidates = [0.0, v, 0.5 * v, min(q, v), min(peak_second, v)]
    best = max(objective(u) for u in candidates)
    heap: list[tuple[float, float, float]] = [
        (-interval_upper(0.0, v), 0.0, v)
    ]

    for _ in range(200_000):
        upper = max(best, -heap[0][0])
        if upper - best <= tolerance * max(1.0, best):
            return upper * (1.0 + 2e-14) + 2e-14

        _, lower, right = heapq.heappop(heap)
        midpoint = 0.5 * (lower + right)
        best = max(best, objective(midpoint))

        for sub_lower, sub_upper in ((lower, midpoint), (midpoint, right)):
            bound = interval_upper(sub_lower, sub_upper)
            if bound >= best:
                heapq.heappush(heap, (-bound, sub_lower, sub_upper))

        if not heap:
            return best * (1.0 + 2e-14) + 2e-14

    # At the iteration limit the largest remaining interval bound still
    # encloses the maximum, even if its gap to `best` exceeds tolerance.
    return max(best, -heap[0][0]) * (1.0 + 2e-14) + 2e-14


def generic_sensitivity_components(
    n: int,
    r: float,
    kappa: float,
    M_Y: float = 1.0,
    tolerance: float = 1e-10,
    *,
    unit_diagonal: bool = False,
) -> dict[str, float]:
    """Return sensitivity bounds for k(x,x) <= 1 and their minimum.

    Set unit_diagonal=True when k(x,x)=1 to include the scalar refinement.
    """
    _validate_common(n, r, kappa)
    if M_Y < 0.0:
        raise ValueError("M_Y must be nonnegative")

    v = v_n(n, r, kappa)
    coupled = 2.0 * M_Y * _coupled_supremum_upper(
        n=n, r=r, v=v, tolerance=tolerance
    )
    direct = 2.0 * M_Y * math.sqrt(phi_from_v(r, v))
    core_scale = M_Y * math.sqrt(n - 1) / r
    operator = direct + core_scale * (v / (r * r + v))

    # For s = sqrt(1 + r^2), 1 - r/s = 1/[s(s+r)]. The latter is
    # accurate even when the ridge is large and r/s rounds to one.
    s = math.hypot(1.0, r)
    spectral = direct + (core_scale / s) / (s + r)
    bounds = {
        "coupled": coupled,
        "operator": operator,
        "spectral": spectral,
    }
    if unit_diagonal:
        bounds["unit_diagonal_scalar"] = delta_n_unit_diagonal_scalar(n, r, M_Y)
    bounds["minimum"] = min(bounds.values())
    return bounds


def delta_n_generic(
    n: int,
    r: float,
    kappa: float,
    M_Y: float = 1.0,
    tolerance: float = 1e-10,
    *,
    unit_diagonal: bool = False,
) -> float:
    """Return the best generic bound, optionally including unit-diagonal sensitivity."""
    return generic_sensitivity_components(
        n=n,
        r=r,
        kappa=kappa,
        M_Y=M_Y,
        tolerance=tolerance,
        unit_diagonal=unit_diagonal,
    )["minimum"]


@lru_cache(maxsize=512)
def delta_n_unit_diagonal_scalar(n: int, r: float, M_Y: float = 1.0) -> float:
    """Bound Delta_n(r) by M_Y sqrt(S_n(r^2)) for k(x,x)=1.

    S_n(a) is the infimum over 0 < t < a of
    [1/(a-t) + (n-1)/(a*(sqrt(1+t)+sqrt(t))^2)]/(1+t).
    Any evaluated t yields a valid upper bound. The endpoint t=0 is used
    through its continuous limit. Cache the scalar search across RDP orders.
    Here t is an auxiliary scalar, independent of the prior-noise parameter eta.
    """
    _validate_common(n, r, 0.0)
    if M_Y < 0.0:
        raise ValueError("M_Y must be nonnegative")
    if M_Y == 0.0:
        return 0.0

    a = r * r

    def squared_bound(fraction: float) -> float:
        if fraction >= 1.0:
            return math.inf
        t = a * fraction
        root_sum = math.sqrt(1.0 + t) + math.sqrt(t)
        return (
            1.0 / (a * (1.0 - fraction))
            + ((n - 1) / a) / root_sum**2
        ) / (1.0 + t)

    optimum, _ = _golden_section_minimize(
        squared_bound, 0.0, 1.0, tolerance=1e-12,
    )
    best = min(squared_bound(0.0), squared_bound(0.5), optimum)
    return M_Y * math.sqrt(best) * (1.0 + 2e-14)


def delta_n_rkhs(
    n: int,
    r: float,
    kappa: float,
    rkhs_norm: float,
) -> float:
    """Return ||f_*||_H V_n(r)/(r^2+V_n(r))."""
    if rkhs_norm < 0.0:
        raise ValueError("rkhs_norm must be nonnegative")
    v = v_n(n, r, kappa)
    return rkhs_norm * v / (r * r + v)


def delta_n_exp_1d(
    n: int,
    r: float,
    kappa: float,
    M_Y: float = 1.0,
) -> float:
    """Return the O(1) 1D-exponential sensitivity 2 M_Y sqrt(2 Phi_n)."""
    if M_Y < 0.0:
        raise ValueError("M_Y must be nonnegative")
    return 4.0 * M_Y * math.sqrt(phi_n(n, r, kappa)/2.)


def psi_alpha_tight(alpha: float, tau: float) -> float:
    """Signed rank-two covariance contribution for one posterior draw."""
    if alpha <= 1.0:
        raise ValueError("alpha must be greater than 1")
    if tau < 0.0:
        raise ValueError("tau must be nonnegative")
    if tau == 0.0:
        return 0.0

    a = alpha - 1.0
    beta = a * tau
    if beta >= 1.0 or alpha >= 1.0 + 1.0 / tau:
        return math.inf
    if beta > 0.5:
        # The factored log keeps the small distance to the pole explicit.
        log_argument = math.log1p(-beta) + math.log1p(beta / (1.0 + tau))
    else:
        log_argument = math.log1p(-beta * ((beta + tau) / (1.0 + tau)))
    return -log_argument / (2.0 * a)


def _unit_diagonal_mean_bound(
    *,
    alpha: float,
    n: int,
    r: float,
    kappa: float,
    sigma: float,
    sensitivity: float,
    tau: float,
    model: str | None,
    M_Y: float | None,
    rkhs_norm: float | None,
) -> float:
    """Return the best applicable ordinary-mechanism mean refinement."""
    a = r * r
    s = alpha - 1.0
    beta = s * tau
    if beta >= 1.0 or (tau > 0.0 and alpha >= 1.0 + 1.0 / tau):
        return math.inf

    m = n + s
    gap = (1.0 - kappa) * (1.0 + kappa)
    ridge_fraction = a / (a + m)
    # Factor H(s) = a - s U(s) at the exact cutoff. This also applies at
    # kappa = 1, where tau and beta vanish and the order range is unbounded.
    denominator = (
        a * ((a + n) / (a + m)) * (1.0 - beta)
        * (1.0 + beta / (1.0 + n * tau))
    )

    # In the extremal design the common-core variances are h and V.
    # If t_plus and t_minus are the two rank-update eigenvalues,
    # det(I-T) = (a+alpha*h) H(s) / [(a+h)(a+V)].
    # Use (1-t_minus)/det(I-T) to avoid subtracting t_plus from one.
    h = a / (a + (n - 1))
    V = v_n(n, r, kappa)
    positive = alpha * (V / (a + V))
    negative = s * (h / (a + h))
    trace = V / (a + V) + s * (a / (a + h)) * ((1.0 - h) * gap / (a + V))
    discriminant = math.hypot(
        trace, 2.0 * math.sqrt(positive) * math.sqrt(negative) * math.sqrt(gap / V)
    )
    inverse_scale = (
        (1.0 + 0.5 * (discriminant - trace))
        * ((a + h) / (a + alpha * h)) * ((a + V) / denominator)
    )
    mean = 0.5 * alpha * (sensitivity / sigma) ** 2 * inverse_scale

    if model == "rkhs" and rkhs_norm is not None:
        regular = (V / (a + V)) * (alpha * V / (a + alpha * V))
        residual_squared = gap + (kappa * ridge_fraction) ** 2
        rkhs_mean = 0.5 * (rkhs_norm / sigma) ** 2 * (
            regular + residual_squared / denominator
        )
        return min(mean, rkhs_mean)

    if model in {"generic", "exp_1d"} and M_Y is not None:
        if M_Y == 0.0:
            return 0.0
        b = 1.0 + kappa * (m / (a + m))
        pole_term = b * b / denominator
        v_peak = min(V, a / math.sqrt(alpha))
        regular_factor = (alpha * v_peak / (a + alpha * v_peak)) / (a + v_peak)
        bounded_mean = 0.5 * (M_Y / sigma) ** 2 * (
            regular_factor * (1.0 + math.sqrt(n - 1) / r) ** 2
            + pole_term + (m / s) / a
        )
        mean = min(mean, bounded_mean)
        if model == "exp_1d":
            # Evaluate a - s(1-kappa) as H(s) + s[U(s)-(1-kappa)].
            exp_denominator = denominator + s * kappa * (1.0 - kappa + kappa * ridge_fraction)
            exp_mean = 0.5 * (M_Y / sigma) ** 2 * (
                4.0 * regular_factor + max(4.0 / exp_denominator, pole_term)
            )
            mean = min(mean, exp_mean)

    return mean


@lru_cache(maxsize=8192)
def split_mean_coefficient(
    n: int, r: float, alpha: float, *, split: bool = True,
) -> float:
    """Upper bound on B_alpha = 2 sigma^2 mean_RDP/(alpha M_Y^2).

    Implements the stronger split bound on p. 3 of
    mean_refinement.pdf, for unit-diagonal kernels and |y_i| <= M_Y.
    Valid for 1 < alpha < 1+r^2.  The infimum is approximated from
    above: every evaluated eta gives a valid privacy upper bound.
    """
    if n < 1 or r <= 0 or alpha <= 1:
        raise ValueError("require n >= 1, r > 0 and alpha > 1")
    ridge = r*r
    b = alpha - 1.0
    if b >= ridge:
        return math.inf
    N = (n-1)/ridge

    def candidate(eta: float) -> float:
        if not (b < eta < ridge):
            return math.inf
        ell1 = (1+eta)*(eta-b)/(1+2*eta)
        ell2 = (1+eta)*(eta+alpha)/(1+2*eta)
        g = (math.sqrt(ell1)+math.sqrt(ell1+b))**2
        # Use the larger positive root for the second multiplier.
        j = (math.sqrt(ell2)+math.sqrt(max(0.0, eta*(eta-b)/(1+2*eta))))**2
        P = g*j
        if not split:
            return (N + (g+j)/(ridge-eta))/P
        c1 = math.sqrt(ell1/g)
        c2 = math.sqrt(ell2/j)
        z1 = min(c1/(c1+c2), ridge*ell1/(ridge-eta))
        z2 = 1-z1
        e1 = (ridge*ell1-(ridge-eta)*z1)/(ell1+(ridge-eta)*z1)
        e2 = (ridge*ell2-(ridge-eta)*z2)/(ell2+(ridge-eta)*z2)
        if min(e1,e2) < -1e-10 or max(e1,e2) >= ridge:
            return math.inf
        e1=max(0.0,e1); e2=max(0.0,e2)
        response = 1/(g*(ridge-e1)) + 1/(j*(ridge-e2))
        A=g*e1+j*e2
        B=(g+j-1)**2/4
        E=e1*e2
        # The unrestricted maximum A^2/(P Z^2) is a valid bound,
        # including when E=0.  It is at least the constrained maximum.
        Z=math.sqrt(max(0.0,B*E))+math.sqrt(max(0.0,B*E+eta*A))
        core = (A/Z)**2/P if Z>0 else math.inf
        return response+N*core

    # Optimize on a grid of relative distances from both endpoints.
    # This is robust when the minimum approaches either endpoint.
    grid = sorted(set([i/64 for i in range(1,64)] +
                      [10**(-k) for k in range(1,13)] +
                      [1-10**(-k) for k in range(1,13)]))
    def obj(t: float) -> float:
        return candidate(b+(ridge-b)*t)
    values=[obj(t) for t in grid]
    best=min(values)
    for i in range(1,len(grid)-1):
        if values[i] <= values[i-1] and values[i] <= values[i+1]:
            val,_=_golden_section_minimize(obj,grid[i-1],grid[i+1],1e-11)
            best=min(best,val)
    return best*(1+1e-13)


def rdp_bound_components(
    *,
    alpha: float,
    v: float,
    r: float,
    sigma: float,
    sensitivity: float,
    eta: float = 0.0,
    pointwise_sensitivity: float | None = None,
    tau: float | None = None,
    n: int | None = None,
    kappa: float | None = None,
    model: str | None = None,
    M_Y: float | None = None,
    rkhs_norm: float | None = None,
) -> tuple[float, float]:
    """Return the covariance and mean contributions to the one-draw RDP bound.

    With model='generic', bounded responses and unit diagonal also supply
    the scalar sensitivity refinement.

    Supply ``n`` and ``kappa = inf |k|`` for the unit-diagonal refinements.
    For eta=0, select the response-model refinement with ``model`` and its
    ``M_Y`` or ``rkhs_norm``. The mean is the smallest applicable upper
    bound, including the supplied common-core and optional pointwise bounds.
    Calls without ``n`` and ``kappa`` support the variance-based accounting API.
    """
    if r <= 0.0 or sigma <= 0.0:
        raise ValueError("r and sigma must be positive")
    if eta < 0.0 or sensitivity < 0.0:
        raise ValueError("eta and sensitivity must be nonnegative")
    if pointwise_sensitivity is not None and pointwise_sensitivity < 0.0:
        raise ValueError("pointwise_sensitivity must be nonnegative")
    if pointwise_sensitivity is not None and eta != 0.0:
        raise ValueError("the pointwise refinement is implemented only for eta=0")
    if (n is None) != (kappa is None):
        raise ValueError("n and kappa must be supplied together")
    if model is not None and model not in {"generic", "rkhs", "exp_1d"}:
        raise ValueError("model must be 'generic', 'rkhs', or 'exp_1d'")
    if M_Y is not None and M_Y < 0.0:
        raise ValueError("M_Y must be nonnegative")
    if rkhs_norm is not None and rkhs_norm < 0.0:
        raise ValueError("rkhs_norm must be nonnegative")

    q = r * r
    core_scale = sigma * sigma * q / (q + v) + eta * eta
    unit_tau = tau_star(n, r, kappa) if n is not None and kappa is not None else None
    if tau is None:
        if unit_tau is None:
            tau = sigma * sigma * v / ((q + v) * core_scale)
        elif eta == 0.0:
            tau = unit_tau
        else:
            tau = tau_tilde(n, r, kappa, sigma, eta)
    if tau < 0.0:
        raise ValueError("tau must be nonnegative")
    alpha_limit = 1.0 + 1.0 / tau if tau > 0.0 else math.inf
    if not (1.0 < alpha < alpha_limit):
        return math.inf, math.inf
    if unit_tau is not None and model == "generic" and M_Y is not None:
        sensitivity = min(sensitivity, delta_n_unit_diagonal_scalar(n, r, M_Y))

    a = alpha - 1.0
    margin = 1.0 - a * tau
    if margin <= 0.0:
        return math.inf, math.inf
    d2 = sensitivity * sensitivity
    mean = alpha / (2.0 * core_scale * margin) * d2

    if pointwise_sensitivity is not None:
        denominator = q - a * v
        if denominator > 0.0:
            directional2 = min(v * d2, pointwise_sensitivity**2)
            pointwise_mean = alpha / (2.0 * sigma * sigma) * (
                d2 + alpha * directional2 / denominator
            )
            mean = min(mean, pointwise_mean)

    if eta == 0.0 and unit_tau is not None and model == "generic" and M_Y is not None:
        if alpha < 1.0 + q and M_Y > 0.0:
            # The new refinement directly controls the mean in the RDP
            # covariance metric; do not multiply by the old sensitivity.
            coefficient = split_mean_coefficient(n, r, alpha, split=True)
            mean = min(mean, alpha * (M_Y/sigma)**2 * coefficient / 2.0)
    if eta == 0.0 and unit_tau is not None:
        mean = min(mean, _unit_diagonal_mean_bound(
            alpha=alpha,
            n=n,
            r=r,
            kappa=kappa,
            sigma=sigma,
            sensitivity=sensitivity,
            tau=unit_tau,
            model=model,
            M_Y=M_Y,
            rkhs_norm=rkhs_norm,
        ))

    return psi_alpha_tight(alpha, tau), mean


def rdp_bound_tight(
    *,
    alpha: float,
    v: float,
    r: float,
    sigma: float,
    sensitivity: float,
    eta: float = 0.0,
    pointwise_sensitivity: float | None = None,
    tau: float | None = None,
    n: int | None = None,
    kappa: float | None = None,
    model: str | None = None,
    M_Y: float | None = None,
    rkhs_norm: float | None = None,
) -> float:
    """Return the sum of the bounds from ``rdp_bound_components``."""
    covariance, mean = rdp_bound_components(
        alpha=alpha, v=v, r=r, sigma=sigma, sensitivity=sensitivity,
        eta=eta, pointwise_sensitivity=pointwise_sensitivity, tau=tau,
        n=n, kappa=kappa, model=model, M_Y=M_Y, rkhs_norm=rkhs_norm,
    )
    return covariance + mean


def _model_sensitivity(
    *,
    model: str,
    n: int,
    r: float,
    kappa: float,
    M_Y: float,
    rkhs_norm: float | None,
    sensitivity_tolerance: float,
) -> tuple[float, float | None]:
    if model == "generic":
        return (
            delta_n_generic(
                n=n,
                r=r,
                kappa=kappa,
                M_Y=M_Y,
                tolerance=sensitivity_tolerance,
                unit_diagonal=True,
            ),
            None,
        )
    if model == "rkhs":
        if rkhs_norm is None:
            raise ValueError("rkhs_norm is required for model='rkhs'")
        return delta_n_rkhs(n, r, kappa, rkhs_norm), None
    if model == "exp_1d":
        return delta_n_exp_1d(n, r, kappa, M_Y), 2.0 * M_Y
    raise ValueError("model must be 'generic', 'rkhs', or 'exp_1d'")


def _golden_section_minimize(
    objective: Callable[[float], float],
    left: float,
    right: float,
    tolerance: float,
    max_iterations: int = 200,
) -> tuple[float, float]:
    inverse_phi = (math.sqrt(5.0) - 1.0) / 2.0
    x1 = right - inverse_phi * (right - left)
    x2 = left + inverse_phi * (right - left)
    f1 = objective(x1)
    f2 = objective(x2)

    for _ in range(max_iterations):
        if right - left <= tolerance:
            break
        if f1 > f2:
            left = x1
            x1, f1 = x2, f2
            x2 = left + inverse_phi * (right - left)
            f2 = objective(x2)
        else:
            right = x2
            x2, f2 = x1, f1
            x1 = right - inverse_phi * (right - left)
            f1 = objective(x1)

    minimizer = 0.5 * (left + right)
    return objective(minimizer), minimizer


def _minimize_over_beta(
    objective: Callable[[float], float],
    beta_safety: float,
    grid_size: int,
    xatol: float,
) -> tuple[float, float]:
    if not (0.0 < beta_safety < 0.5):
        raise ValueError("beta_safety must lie in (0, 0.5)")
    if grid_size < 12:
        raise ValueError("grid_size must be at least 12")

    lower = beta_safety
    upper = 1.0 - beta_safety
    split = min(0.1, upper)
    geometric_count = max(6, grid_size // 2)
    linear_count = max(6, grid_size - geometric_count)
    grid = np.unique(
        np.concatenate(
            (
                np.geomspace(lower, split, geometric_count),
                np.linspace(split, upper, linear_count),
            )
        )
    )
    values = np.asarray([objective(float(beta)) for beta in grid])
    finite_indices = np.flatnonzero(np.isfinite(values))
    if finite_indices.size == 0:
        return math.inf, math.nan

    best = finite_indices[np.argmin(values[finite_indices])]
    candidates = [(float(values[best]), float(grid[best]))]
    previous = np.r_[math.inf, values[:-1]]
    following = np.r_[values[1:], math.inf]
    # Different mean bounds can be active at different orders. Refine each
    # sampled local minimum of the envelope.
    local_minima = np.flatnonzero(
        np.isfinite(values)
        & (values <= previous) & (values <= following)
        & ((values < previous) | (values < following))
    )
    for index in local_minima:
        lo = float(grid[max(0, index - 1)])
        hi = float(grid[min(len(grid) - 1, index + 1)])
        if hi > lo:
            candidates.append(
                _golden_section_minimize(
                    objective,
                    lo,
                    hi,
                    tolerance=xatol,
                )
            )

    return min(candidates, key=lambda item: item[0])


def improved_rdp_to_dp(
    *,
    alpha: float,
    rdp_epsilon: float,
    L: int,
    delta: float,
) -> float:
    """Compose L RDP releases and apply the improved conversion."""
    if alpha <= 1.0:
        raise ValueError("alpha must be greater than 1")
    if L < 1:
        raise ValueError("L must be at least 1")
    if not (0.0 < delta < 1.0):
        raise ValueError("delta must lie in (0, 1)")
    a = alpha - 1.0
    return (
        L * rdp_epsilon
        + math.log(a / alpha)
        - (math.log(delta) + math.log(alpha)) / a
    )


def epsilon_for_delta(
    *,
    n: int,
    r: float,
    kappa: float,
    sigma: float,
    L: int,
    delta: float,
    model: str,
    M_Y: float = 1.0,
    rkhs_norm: float | None = None,
    eta: float = 0.0,
    sensitivity_override: float | None = None,
    beta_safety: float = 1e-8,
    grid_size: int = 72,
    xatol: float = 1e-7,
    sensitivity_tolerance: float = 1e-10,
    return_details: bool = False,
) -> float | dict[str, float | str | tuple[float, float]]:
    """Optimize the tightened RDP guarantee and improved conversion."""
    _validate_common(n, r, kappa)
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")
    if eta < 0.0:
        raise ValueError("eta must be nonnegative")
    if M_Y < 0.0:
        raise ValueError("M_Y must be nonnegative")
    if not (0.0 < delta < 1.0):
        raise ValueError("delta must lie in (0, 1)")
    if L < 1:
        raise ValueError("L must be at least 1")
    if model not in {"generic", "rkhs", "exp_1d"}:
        raise ValueError("model must be 'generic', 'rkhs', or 'exp_1d'")
    if model == "exp_1d" and eta != 0.0:
        raise ValueError("the exp_1d pointwise refinement requires eta=0")

    v = v_n(n, r, kappa)
    if sensitivity_override is None:
        sensitivity, pointwise = _model_sensitivity(
            model=model,
            n=n,
            r=r,
            kappa=kappa,
            M_Y=M_Y,
            rkhs_norm=rkhs_norm,
            sensitivity_tolerance=sensitivity_tolerance,
        )
    else:
        if sensitivity_override < 0.0:
            raise ValueError("sensitivity_override must be nonnegative")
        sensitivity = sensitivity_override
        pointwise = 2.0 * M_Y if model == "exp_1d" else None
    if model == "generic":
        sensitivity = min(sensitivity, delta_n_unit_diagonal_scalar(n, r, M_Y))
    tau = tau_tilde(n, r, kappa, sigma, eta)

    if tau == 0.0 and sensitivity == 0.0:
        details: dict[str, float | str | tuple[float, float]] = {
            "Model": model,
            "Epsilon": 0.0,
            "Delta": delta,
            "OptimalAlpha": math.inf,
            "OptimalBeta": 0.0,
            "RDPAtOptimalAlpha": 0.0,
            "Vn": v,
            "PhiN": phi_from_v(r, v),
            "DeltaN": sensitivity,
            "Tau": 0.0,
            "AlphaRange": (1.0, math.inf),
        }
        return details if return_details else 0.0

    def order(beta: float) -> float:
        if tau == 0.0:
            # Constant kernels have an unbounded order range and can still
            # leak through a response-dependent posterior mean.
            return 1.0 + beta / (1.0 - beta)
        return 1.0 + beta / tau

    def rdp_at_order(alpha: float) -> float:
        return rdp_bound_tight(
            alpha=alpha,
            v=v,
            r=r,
            sigma=sigma,
            sensitivity=sensitivity,
            eta=eta,
            pointwise_sensitivity=pointwise,
            tau=tau,
            n=n,
            kappa=kappa,
            model=model,
            M_Y=M_Y,
            rkhs_norm=rkhs_norm,
        )

    def objective(beta: float) -> float:
        alpha = order(beta)
        if alpha <= 1.0:
            return math.inf
        return improved_rdp_to_dp(
            alpha=alpha,
            rdp_epsilon=rdp_at_order(alpha),
            L=L,
            delta=delta,
        )

    epsilon, beta = _minimize_over_beta(
        objective,
        beta_safety=beta_safety,
        grid_size=grid_size,
        xatol=xatol,
    )
    epsilon = max(0.0, epsilon)
    alpha = order(beta)
    rho = rdp_at_order(alpha)

    details = {
        "Model": model,
        "Epsilon": epsilon,
        "Delta": delta,
        "OptimalAlpha": alpha,
        "OptimalBeta": beta if tau > 0.0 else 0.0,
        "RDPAtOptimalAlpha": rho,
        "Vn": v,
        "PhiN": phi_from_v(r, v),
        "DeltaN": sensitivity,
        "Tau": tau,
        "AlphaRange": (1.0, 1.0 + 1.0 / tau if tau > 0.0 else math.inf),
    }
    return details if return_details else epsilon


def log10_epsilon_for_delta(**kwargs) -> float:
    """Return log10 epsilon for contour plotting."""
    kwargs["return_details"] = False
    epsilon = float(epsilon_for_delta(**kwargs))
    return math.log10(max(epsilon, np.finfo(float).tiny))


__all__ = [
    "ACCOUNTANT_VERSION",
    "alpha_crit",
    "delta_n_exp_1d",
    "delta_n_generic",
    "delta_n_rkhs",
    "delta_n_unit_diagonal_scalar",
    "epsilon_for_delta",
    "generic_sensitivity_components",
    "improved_rdp_to_dp",
    "log10_epsilon_for_delta",
    "phi_from_v",
    "phi_n",
    "psi_alpha_tight",
    "rdp_bound_components",
    "split_mean_coefficient",
    "rdp_bound_tight",
    "tau_star",
    "tau_tilde",
    "v_n",
]
