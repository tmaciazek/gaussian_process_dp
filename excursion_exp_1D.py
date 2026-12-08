#!/usr/bin/env python3
"""Tune the 1D GP by posterior predictive NLL and evaluate excursion sets.

The coarse-to-refined search uses one pool of independent (D, f_*) pairs.
The default generator combines an exponential-kernel GP and independent
Gaussian noise with unit total marginal variance before clipping. Training
responses are clipped to [-1, 1]. Score the unclipped noisy test responses
using the GP's marginal predictive Gaussians, with variance
sigma**2 * (k_D(x, x) + r**2). The score averages pointwise NLL over the grid.
Excursion labels and IoU still use the latent signal.

Within each branch, retain candidates tied at the best NLL rounded to three
decimal places. Rank the unconstrained group by increasing epsilon and the
epsilon-feasible group by decreasing epsilon.

The cutoff C for the unconstrained analytic probability map is selected on a
separate validation sample. By default a one-path release is thresholded at
c=t. Optionally, a path-value threshold c is selected on that separate
validation sample. After selection, the script draws a held-out pool of
(D, f_*) pairs and reports medians and interquartile ranges on that pool.
Private one-path utility is estimated using repeated posterior draws per pair.

Privacy is calculated through dp_utils.py with the unit-diagonal and
1D-exponential mean refinements.
"""

from __future__ import annotations

import argparse
import json
import math
from functools import lru_cache
from scipy.optimize import brentq
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

# NumPy 2.0 added ``trapezoid``; ``trapz`` is numerically equivalent and keeps
# the experiment runnable with older NumPy releases.
_trapezoid = getattr(np, "trapezoid", None)
if _trapezoid is None:  # pragma: no cover - exercised with NumPy < 2.0
    _trapezoid = np.trapz

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - fallback when tqdm is unavailable
    tqdm = None

try:
    from scipy.linalg import cho_factor as _cho_factor, cho_solve as _cho_solve
except Exception:  # pragma: no cover - fallback for minimal environments
    _cho_factor = None
    _cho_solve = None

try:
    from scipy.special import ndtr as _normal_cdf
except Exception:  # pragma: no cover - fallback for minimal environments
    from math import erf, sqrt

    def _normal_cdf(z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        flat = z.ravel()
        vals = np.array([0.5 * (1.0 + erf(float(v) / sqrt(2.0))) for v in flat], dtype=float)
        return vals.reshape(z.shape)


_REQUIRED_DP_ACCOUNTANT_VERSION = "tight-rdp-2026-11-spectral"
_TRAIN_RESPONSE_BOUND = 1.0
_NLL_TIE_DECIMALS = 3

try:
    import dp_utils as _dp_utils
except ImportError as exc:  # pragma: no cover - fail only if accounting is used
    _dp_utils = None
    _DP_UTILS_IMPORT_ERROR = exc
else:
    _loaded_accountant_version = getattr(_dp_utils, "ACCOUNTANT_VERSION", None)
    if (
        _loaded_accountant_version != _REQUIRED_DP_ACCOUNTANT_VERSION
        or not callable(getattr(_dp_utils, "rdp_bound_components", None))
    ):
        _DP_UTILS_IMPORT_ERROR = ImportError(
            "This script requires dp_utils.py with the unit-diagonal and "
            "1D-exponential mean refinements."
        )
        _dp_utils = None
    else:
        _DP_UTILS_IMPORT_ERROR = None


def _require_tight_dp_utils():
    """Return the tightened accountant module or raise a targeted error."""
    if _dp_utils is None:
        raise ImportError(
            "Place the updated dp_utils.py with the unit-diagonal mean "
            "refinements beside this script (or on PYTHONPATH)."
        ) from _DP_UTILS_IMPORT_ERROR
    return _dp_utils


# Private centering: public calibration is performed before any pair is drawn.
_NORM = {"enabled": True, "aux_bound": 1.0, "epsilon_1": None,
         "max_increase": 0.5, "reference": None}


def _laplace_rdp(alpha: float, shift: float) -> float:
    t = alpha - 1.0
    return float(shift + np.log1p(t / (2.0 * alpha - 1.0) *
                                   np.expm1(-(2.0 * alpha - 1.0) * shift)) / t)


@lru_cache(maxsize=None)
def _joint_epsilon(ell: float, r: float, sigma: float, n: int,
                   delta: float, L: int, M_Y: float, epsilon_1: float) -> tuple[float, float]:
    """Optimise the Renyi order for sampling plus ONE Laplace mean release."""
    dp = _require_tight_dp_utils()
    details = dp.epsilon_for_delta(n=n, r=r, kappa=math.exp(-1.0 / ell),
        sigma=sigma, eta=0.0, L=L, delta=delta, model="exp_1d",
        M_Y=M_Y, return_details=True)
    baseline = float(details["Epsilon"])
    if epsilon_1 == 0.0 or not math.isfinite(baseline):
        return baseline, baseline
    tau = float(details["Tau"])
    if not math.isfinite(tau) or tau <= 0:
        return baseline, float("inf")
    def objective(beta):
        alpha = 1.0 + beta / tau
        path_rdp = dp.rdp_bound_tight(alpha=alpha, v=details["Vn"],
            r=r, sigma=sigma, sensitivity=details["DeltaN"], eta=0.0,
            tau=tau, n=n, kappa=math.exp(-1.0 / ell), model="exp_1d", M_Y=M_Y,
            pointwise_sensitivity=2.0 * M_Y)
        return dp.improved_rdp_to_dp(alpha=alpha,
            rdp_epsilon=L * path_rdp + _laplace_rdp(alpha, epsilon_1),
            L=1, delta=delta)
    total, _ = dp._minimize_over_beta(objective, beta_safety=1e-8,
                                      grid_size=81, xatol=1e-9)
    total = min(float(total), float(objective(details["OptimalBeta"])))
    return baseline, max(baseline, total)


def _calibrate_private_mean(candidates, n, delta, L, M_Y, epsilon_threshold):
    """Fix the budget using only public candidate grids, never sampled responses."""
    if not _NORM["enabled"]:
        return
    reference = None
    for ell, r, sigma in candidates:
        if sigma <= 0:
            continue
        baseline, _ = _joint_epsilon(ell, r, sigma, n, delta, L, M_Y, 0.0)
        if math.isfinite(baseline) and baseline + _NORM["max_increase"] < epsilon_threshold:
            if reference is None or baseline > reference[0]:
                reference = (baseline, ell, r, sigma)
    if reference is None:
        raise ValueError("No public coarse candidate leaves room for private centering; expand the candidate grid.")
    baseline, ell, r, sigma = reference
    _NORM["reference"] = {"ell": ell, "r": r, "sigma": sigma,
                           "sampling_epsilon": baseline}
    if _NORM["epsilon_1"] is None:
        cap = _NORM["max_increase"]
        def excess(eps):
            return _joint_epsilon(ell, r, sigma, n, delta, L, M_Y, eps)[1] - baseline - cap
        upper = 1.0
        while excess(upper) <= 0:
            upper *= 2
            if not math.isfinite(upper):
                raise ValueError("Could not bracket a finite private mean budget")
        # Round towards zero to avoid crossing the cap due to floating-point error.
        budget = brentq(excess, 0.0, upper, xtol=1e-12)
        _NORM["epsilon_1"] = math.floor(budget * 1e8) / 1e8 if budget >= 1 else float(f"{budget:.8g}") * (1 - 1e-8)
    _, total = _joint_epsilon(ell, r, sigma, n, delta, L, M_Y, _NORM["epsilon_1"])
    if _NORM["epsilon_1"] <= 0 or total - baseline > _NORM["max_increase"] + 1e-9:
        raise ValueError("Private mean budget exceeds --norm-max-increase at public reference")
    _NORM["reference"].update(combined_epsilon=total,
        epsilon_1=_NORM["epsilon_1"],
        laplace_scale=2 * _NORM["aux_bound"] / (n * _NORM["epsilon_1"]))
    print("Private mean calibration:", _NORM["reference"], flush=True)


def _center_pairs(pairs):
    if not _NORM["enabled"]:
        return
    for pair in pairs:
        raw = pair["y_train"]
        n = len(raw)
        rng = np.random.default_rng(np.random.SeedSequence(pair["seed"], spawn_key=(9,)))
        mean = float(np.mean(np.clip(raw, -_NORM["aux_bound"], _NORM["aux_bound"]))
                     + rng.laplace(scale=2 * _NORM["aux_bound"] /
                                   (n * _NORM["epsilon_1"])))
        pair["private_mean"] = mean
        pair["y_train_raw"] = raw
        pair["y_train"] = np.clip(raw - mean, -_TRAIN_RESPONSE_BOUND,
                                   _TRAIN_RESPONSE_BOUND)


def _restore_mean(pair, values):
    return values + pair.get("private_mean", 0.0)


# ----------------------------
# Kernel and linear algebra
# ----------------------------

def exp_kernel(x: np.ndarray, z: np.ndarray, ell: float) -> np.ndarray:
    x = np.asarray(x, dtype=float).reshape(-1, 1)
    z = np.asarray(z, dtype=float).reshape(1, -1)
    return np.exp(-np.abs(x - z) / ell)


def symmetrize(a: np.ndarray) -> np.ndarray:
    return 0.5 * (a + a.T)


def solve_spd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve a x = b for SPD a using Cholesky when available."""
    if _cho_factor is not None and _cho_solve is not None:
        c_and_lower = _cho_factor(a, lower=True, check_finite=False, overwrite_a=False)
        return _cho_solve(c_and_lower, b, check_finite=False)

    # NumPy fallback.
    L = np.linalg.cholesky(a)
    return np.linalg.solve(L.T, np.linalg.solve(L, b))


def effective_dimension_from_kernel(k_xx: np.ndarray, r: float) -> float:
    """Effective dimension d_eff = tr[K(K+r^2 I)^(-1)]."""
    if r <= 0:
        raise ValueError("r must be positive")
    eigvals = np.linalg.eigvalsh(symmetrize(k_xx))
    eigvals = np.maximum(eigvals, 0.0)
    return float(np.sum(eigvals / (eigvals + r ** 2)))


# ----------------------------
# Synthetic signal and observations
# ----------------------------


def generating_scales(nsr: float) -> tuple[float, float]:
    """Return signal and noise standard deviations for unit total variance."""
    if not np.isfinite(nsr) or nsr < 0.0:
        raise ValueError("nsr must be finite and non-negative")
    normalizer = float(np.hypot(1.0, nsr))
    return 1.0 / normalizer, nsr / normalizer


def sample_stationary_ou_values(
    points: np.ndarray,
    ell: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample the stationary unit-variance OU GP at arbitrary 1D points.

    For the exponential kernel k(s,t)=exp(-|s-t|/ell), sorted finite-dimensional
    samples can be generated exactly by the Markov recursion

        f(z_i) = rho_i f(z_{i-1}) + sqrt(1-rho_i^2) eps_i,
        rho_i = exp(-(z_i-z_{i-1})/ell).

    The returned array is aligned with the input point order. Repeated points
    receive exactly the same sampled value because dx=0 gives rho=1.
    """
    if ell <= 0:
        raise ValueError("ell must be positive")
    points = np.asarray(points, dtype=float)
    if points.ndim != 1:
        raise ValueError("points must be one-dimensional")
    if points.size == 0:
        return np.empty(0, dtype=float)

    order = np.argsort(points, kind="mergesort")
    sorted_points = points[order]
    vals_sorted = np.empty(points.size, dtype=float)
    vals_sorted[0] = rng.standard_normal()
    for i in range(1, points.size):
        dx = max(float(sorted_points[i] - sorted_points[i - 1]), 0.0)
        rho = np.exp(-dx / ell)
        innov_sd = np.sqrt(max(1.0 - rho * rho, 0.0))
        vals_sorted[i] = rho * vals_sorted[i - 1] + innov_sd * rng.standard_normal()

    vals = np.empty_like(vals_sorted)
    vals[order] = vals_sorted
    return vals


def build_trials_from_clean_values(
    x_trains: list[np.ndarray],
    y_clean_trains: list[np.ndarray],
    f_target: np.ndarray,
    sigma_xi: float,
    rng: np.random.Generator,
) -> list[dict]:
    """Add independent Gaussian noise and clip the training observations."""
    trials: list[dict] = []
    for x_train, y_clean in zip(x_trains, y_clean_trains):
        noise = rng.normal(0.0, sigma_xi, size=y_clean.shape)
        y_train = np.clip(y_clean + noise, -_TRAIN_RESPONSE_BOUND, _TRAIN_RESPONSE_BOUND)
        y_test = f_target + rng.normal(0.0, sigma_xi, size=f_target.shape)
        trials.append({
            "x_train": x_train,
            "y_train": y_train,
            "y_clean": y_clean,
            "noise": noise,
            "y_test": y_test,
        })
    return trials


def sample_fixed_target_and_trials_joint_ou(
    x_target: np.ndarray,
    ell_true: float,
    nsr: float,
    n_trials: int,
    n_train: int,
    seed: int,
    threshold: float,
    weights: np.ndarray,
    target_reject: bool = False,
    volume_min: float = 0.1,
    volume_max: float = 0.9,
    max_components: int | None = None,
    min_component_width: float = 0.0,
    min_mean_component_width: float = 0.0,
    max_attempts: int = 10000,
) -> tuple[np.ndarray, dict, list[dict]]:
    """Sample one fixed target and all repeated datasets from one OU path.

    Workflow:
      1. sample all training designs X_train^(j) once;
      2. sample the stationary OU path jointly on the target grid and all
         training points;
      3. compute acceptance diagnostics using only the target-grid path;
      4. if accepted, add independent Gaussian noise at the training and test
         points, then clip only the training responses to [-1, 1].

    Before optional target rejection, the latent path has covariance
    sigma_gen**2 * k_gen with a deterministic sigma_gen. The test responses are
    noisy draws, and the latent target-grid values define the excursion truth.
    """
    sigma_gen, sigma_xi = generating_scales(nsr)
    if ell_true <= 0:
        raise ValueError("ell_true must be positive")
    if n_trials <= 0:
        raise ValueError("n_trials must be positive")
    if n_train <= 0:
        raise ValueError("n_train must be positive")
    if max_attempts <= 0:
        raise ValueError("max_attempts must be positive")

    x_target = np.asarray(x_target, dtype=float)
    weights = np.asarray(weights, dtype=float)
    domain_length = float(x_target[-1] - x_target[0])
    if volume_min < 0 or volume_max > domain_length or volume_min > volume_max:
        raise ValueError("invalid target rejection volume range")
    if max_components is not None and max_components < 0:
        raise ValueError("max_components must be non-negative or None")
    if min_component_width < 0:
        raise ValueError("min_component_width must be non-negative")
    if min_mean_component_width < 0:
        raise ValueError("min_mean_component_width must be non-negative")

    # Sample all random designs first, then hold them fixed across target
    # rejection attempts. This keeps the accepted target and all datasets tied
    # to a single fixed latent function while accepting/rejecting only on the
    # target-grid diagnostics.
    design_seed, path_seed, noise_seed = np.random.SeedSequence(seed).spawn(3)
    design_rng = np.random.default_rng(design_seed)
    x_trains = [np.sort(design_rng.uniform(0.0, 1.0, size=n_train)) for _ in range(n_trials)]
    all_points = np.concatenate([x_target] + x_trains)
    n_target = len(x_target)

    path_rng = np.random.default_rng(path_seed)
    last_diag: dict | None = None
    accepted: tuple[np.ndarray, list[np.ndarray], dict] | None = None
    attempts_to_use = max_attempts if target_reject else 1

    for attempt in range(1, attempts_to_use + 1):
        f_all = sigma_gen * sample_stationary_ou_values(all_points, ell_true, path_rng)
        f_target = f_all[:n_target]
        diag = excursion_diagnostics(f_target, weights, threshold)
        last_diag = diag
        if target_reject:
            volume_ok = volume_min <= diag["volume"] <= volume_max
            comp_ok = max_components is None or diag["n_components"] <= max_components
            min_width_ok = diag["component_width_min"] >= min_component_width
            mean_width_ok = diag["component_width_mean"] >= min_mean_component_width
            accept = volume_ok and comp_ok and min_width_ok and mean_width_ok
        else:
            accept = True

        if accept:
            y_clean_trains = list(f_all[n_target:].reshape(n_trials, n_train))
            target_diag = {k: v for k, v in diag.items() if k != "indicator"}
            target_diag.update({
                "target_sampling_method": "joint_ou_target_grid_and_training_points",
                "target_training_values": "joint_ou_no_interpolation",
                "target_designs_sampled_before_rejection": True,
                "target_rejection_sampling": bool(target_reject),
                "target_rejection_attempts": int(attempt),
                "target_rejection_volume_min": float(volume_min) if target_reject else None,
                "target_rejection_volume_max": float(volume_max) if target_reject else None,
                "target_rejection_max_components": None if (not target_reject or max_components is None) else int(max_components),
                "target_rejection_min_component_width": float(min_component_width) if target_reject else None,
                "target_rejection_min_mean_component_width": float(min_mean_component_width) if target_reject else None,
                "target_rejection_max_attempts": int(max_attempts) if target_reject else None,
            })
            accepted = (f_target, y_clean_trains, target_diag)
            break

    if accepted is None:
        last = last_diag or {"volume": None, "n_components": None, "component_width_min": None, "component_width_mean": None}
        raise RuntimeError(
            f"Failed to sample an accepted target after {max_attempts} attempts. "
            f"Last diagnostics: volume={last['volume']}, "
            f"n_components={last['n_components']}, "
            f"min_width={last['component_width_min']}, "
            f"mean_width={last['component_width_mean']}."
        )

    f_target, y_clean_trains, target_diag = accepted
    trials = build_trials_from_clean_values(
        x_trains=x_trains,
        y_clean_trains=y_clean_trains,
        f_target=f_target,
        sigma_xi=sigma_xi,
        rng=np.random.default_rng(noise_seed),
    )
    return f_target, target_diag, trials


# ----------------------------
# Posterior computation
# ----------------------------


def posterior_mean_and_cov_diag_from_kernels(
    k_xx: np.ndarray,
    k_tx: np.ndarray,
    y_train: np.ndarray,
    r: float,
    jitter: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fast posterior mean and covariance diagonal core using precomputed kernels.

    This avoids recomputing exp kernels for every ridge value when several r's
    share the same ell_model. It also avoids forming the dense K_tt matrix.
    """
    if r <= 0:
        raise ValueError("r must be positive")

    a = symmetrize(k_xx + (r ** 2 + jitter) * np.eye(k_xx.shape[0]))
    alpha = solve_spd(a, y_train)
    mu = k_tx @ alpha

    solved = solve_spd(a, k_tx.T)
    # For the normalised exponential kernel, k(x,x)=1 on the diagonal.
    cov_diag = 1.0 - np.einsum("ij,ji->i", k_tx, solved, optimize=True)
    cov_diag = np.maximum(cov_diag, 0.0)
    return mu, cov_diag


# ----------------------------
# Excursion-set / volume utilities
# ----------------------------

def trapezoid_weights(x_grid: np.ndarray) -> np.ndarray:
    """Weights w such that trapz(values, x_grid) == dot(w, values)."""
    x = np.asarray(x_grid, dtype=float)
    if x.ndim != 1 or len(x) < 2:
        raise ValueError("x_grid must be one-dimensional with at least two points")
    dx = np.diff(x)
    w = np.empty_like(x, dtype=float)
    w[0] = 0.5 * dx[0]
    w[-1] = 0.5 * dx[-1]
    if len(x) > 2:
        w[1:-1] = 0.5 * (x[2:] - x[:-2])
    return w


def true_excursion_indicator(values: np.ndarray, threshold: float) -> np.ndarray:
    return (np.asarray(values) >= threshold).astype(float)


def excursion_component_widths(indicator: np.ndarray, weights: np.ndarray) -> list[float]:
    """Approximate widths/measures of positive connected components on a 1D grid.

    The component widths are computed using the same quadrature weights as the
    excursion volume. Hence sum(widths) equals dot(weights, indicator).
    """
    s = np.asarray(indicator, dtype=bool)
    w = np.asarray(weights, dtype=float)
    if s.ndim != 1 or w.ndim != 1 or s.size != w.size:
        raise ValueError("indicator and weights must be one-dimensional arrays of the same length")
    widths: list[float] = []
    i = 0
    n = s.size
    while i < n:
        if not s[i]:
            i += 1
            continue
        j = i + 1
        while j < n and s[j]:
            j += 1
        widths.append(float(np.dot(w[i:j], s[i:j].astype(float))))
        i = j
    return widths


def excursion_diagnostics(values: np.ndarray, weights: np.ndarray, threshold: float) -> dict:
    """Grid-based diagnostics for the true excursion set {values >= threshold}."""
    indicator = true_excursion_indicator(values, threshold)
    widths = excursion_component_widths(indicator, weights)
    volume = float(np.dot(weights, indicator))
    if widths:
        min_width = float(np.min(widths))
        mean_width = float(np.mean(widths))
        median_width = float(np.median(widths))
    else:
        min_width = 0.0
        mean_width = 0.0
        median_width = 0.0
    return {
        "indicator": indicator,
        "volume": volume,
        "n_components": int(len(widths)),
        "component_width_min": min_width,
        "component_width_mean": mean_width,
        "component_width_median": median_width,
    }


def posterior_excursion_probability(
    mu: np.ndarray,
    cov_diag: np.ndarray,
    sigma: float,
    threshold: float,
) -> np.ndarray:
    """
    p_D(x) = P(F(x) >= threshold | D).

    In the sigma=0 or zero-variance limit, this becomes the hard posterior-mean
    excursion indicator 1{mu(x)>=threshold}.
    """
    if sigma < 0:
        raise ValueError("sigma must be non-negative")

    mu = np.asarray(mu, dtype=float)
    cov_diag = np.asarray(cov_diag, dtype=float)

    if sigma == 0.0:
        return (mu >= threshold).astype(float)

    sd = sigma * np.sqrt(np.maximum(cov_diag, 0.0))
    probs = np.empty_like(mu, dtype=float)
    mask = sd > 1e-14
    probs[mask] = _normal_cdf((mu[mask] - threshold) / sd[mask])
    probs[~mask] = (mu[~mask] >= threshold).astype(float)
    return probs


def integrated_predictive_nll(
    y_test: np.ndarray,
    mean: np.ndarray,
    cov_diag: np.ndarray,
    r: float,
    sigma: float,
    weights: np.ndarray,
) -> float:
    """Grid-averaged Gaussian NLL for noisy held-out responses."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        predictive_sd = sigma * np.hypot(r, np.sqrt(cov_diag))
        if np.any((predictive_sd <= 0.0) | ~np.isfinite(predictive_sd)):
            return float("inf")
        standardized = (y_test - mean) / predictive_sd
        loss = np.log(predictive_sd) + 0.5 * (np.log(2.0 * np.pi) + standardized ** 2)
    return float(np.average(loss, weights=weights))


def hard_set_iou(
    s_pred: np.ndarray,
    s_true: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Weighted IoU/Jaccard score for two hard excursion indicators."""
    pred = np.asarray(s_pred, dtype=bool)
    true = np.asarray(s_true, dtype=bool)
    inter = float(np.dot(weights, np.logical_and(pred, true).astype(float)))
    union = float(np.dot(weights, np.logical_or(pred, true).astype(float)))
    if union <= 1e-14:
        return 1.0
    return inter / union


def hard_set_error(
    s_pred: np.ndarray,
    s_true: np.ndarray,
    weights: np.ndarray,
) -> float:
    pred = np.asarray(s_pred, dtype=float)
    true = np.asarray(s_true, dtype=float)
    return float(np.dot(weights, np.abs(pred - true)))


def sample_exp_prior_target_and_train(
    x_target: np.ndarray,
    x_train: np.ndarray,
    ell: float,
    n_draws: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample an exponential-kernel GP prior jointly at target and train points.

    The exponential kernel on a line is the stationary Ornstein--Uhlenbeck
    covariance, so sorted one-dimensional samples can be generated exactly by
    the Markov recursion

        f(x_i) = rho_i f(x_{i-1}) + sqrt(1-rho_i^2) z_i,
        rho_i = exp(-(x_i-x_{i-1})/ell).

    This avoids an O(n_target^3) Cholesky factorization when estimating the
    utility of actual posterior sample-path releases.
    """
    if ell <= 0:
        raise ValueError("ell must be positive")
    if n_draws <= 0:
        raise ValueError("n_draws must be positive")

    x_target = np.asarray(x_target, dtype=float)
    x_train = np.asarray(x_train, dtype=float)
    n_target = x_target.size
    points = np.concatenate([x_target, x_train])
    order = np.argsort(points, kind="mergesort")
    sorted_points = points[order]

    vals_sorted = np.empty((points.size, n_draws), dtype=float)
    vals_sorted[0, :] = rng.standard_normal(n_draws)
    for i in range(1, points.size):
        dx = max(float(sorted_points[i] - sorted_points[i - 1]), 0.0)
        rho = np.exp(-dx / ell)
        innov_sd = np.sqrt(max(1.0 - rho * rho, 0.0))
        vals_sorted[i, :] = rho * vals_sorted[i - 1, :] + innov_sd * rng.standard_normal(n_draws)

    vals = np.empty_like(vals_sorted)
    vals[order, :] = vals_sorted
    return vals[:n_target, :], vals[n_target:, :]


def solve_spd_many(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve a X = B for SPD a and one or many right-hand sides."""
    if _cho_factor is not None and _cho_solve is not None:
        c_and_lower = _cho_factor(a, lower=True, check_finite=False, overwrite_a=False)
        return _cho_solve(c_and_lower, b, check_finite=False)
    L = np.linalg.cholesky(a)
    return np.linalg.solve(L.T, np.linalg.solve(L, b))


# ----------------------------
# Helpers
# ----------------------------

def parse_float_list(text_or_parts: str | list[str]) -> list[float]:
    """Parse comma-separated floats, accepting shell-split parts with spaces."""
    if isinstance(text_or_parts, list):
        text = ",".join(text_or_parts)
    else:
        text = text_or_parts
    vals = [float(x.strip()) for x in text.split(",") if x.strip()]
    if not vals:
        raise ValueError("Empty float list")
    return vals


def make_tagged_out_prefix(out_prefix: Path, seed: int, nsr: float, create_dir: bool = True) -> Path:
    """Return the output prefix tagged by seed and amplitude NSR."""
    outdir = Path("excursion_set_nll_iou_results")
    if create_dir:
        outdir.mkdir(parents=True, exist_ok=True)
    base_name = out_prefix.name
    tag = f"seed{seed}_nsr{nsr}"
    if tag not in base_name:
        base_name = f"{base_name}_{tag}"
    return outdir / base_name


def unique_sorted(values: Iterable[float], decimals: int = 12) -> list[float]:
    return sorted({round(float(v), decimals) for v in values if float(v) >= 0})


def make_distribution_candidates(
    ell_values: Iterable[float],
    r_values: Iterable[float],
    sigma_values: Iterable[float],
) -> list[tuple[float, float, float]]:
    return [(float(e), float(r), float(s)) for e in ell_values for r in r_values for s in sigma_values]


def local_refined_values(center: float, kind: str) -> list[float]:
    """Refined local grid around one coarse value."""
    if kind == "ell":
        factors = [0.7, 0.85, 1.0, 1.15, 1.3]
        return unique_sorted(center * f for f in factors if center * f > 0)
    if kind == "r":
        factors = [0.5, 0.7, 0.7, 0.85, 0.92, 1.0, 1.15, 1.3, 1.5]
        return unique_sorted(center * f for f in factors if center * f > 0)
    if kind == "sigma":
        if center == 0.0:
            return [0.0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75]
        factors = [0.55, 0.7, 0.85, 0.92, 1.0, 1.1, 1.2, 1.3, 1.5]
        vals = [center * f for f in factors if center * f > 0]
        return unique_sorted(vals)
    raise ValueError(f"unknown kind: {kind}")


def make_refined_distribution_candidates(top_rows: pd.DataFrame) -> list[tuple[float, float, float]]:
    candidates: set[tuple[float, float, float]] = set()
    for _, row in top_rows.iterrows():
        ell0 = float(row["ell_model"])
        r0 = float(row["r"])
        sigma0 = float(row["sigma"])
        for ell in local_refined_values(ell0, "ell"):
            for r in local_refined_values(r0, "r"):
                for sigma in local_refined_values(sigma0, "sigma"):
                    candidates.add((round(ell, 12), round(r, 12), round(sigma, 12)))
    return sorted(candidates)


def epsilon_for_distribution_candidate(
    ell: float,
    r: float,
    sigma: float,
    n: int,
    delta: float,
    L: int,
    M_Y: float = 1.0,
) -> float:
    """Compute epsilon with the unit-diagonal 1D exponential-kernel bound."""
    if sigma <= 0.0:
        return float("inf")
    dp = _require_tight_dp_utils()
    if _NORM["enabled"]:
        return _joint_epsilon(float(ell), float(r), float(sigma), n, delta, L,
                              M_Y, _NORM["epsilon_1"])[1]
    eps = dp.epsilon_for_delta(
        n=n,
        r=float(r),
        kappa=float(np.exp(-1.0 / float(ell))),
        sigma=float(sigma),
        eta=0.0,
        L=L,
        delta=delta,
        model="exp_1d",
        M_Y=M_Y,
        return_details=False,
    )
    return float(eps)


def add_epsilon_column(
    df: pd.DataFrame,
    n: int,
    delta: float,
    L: int,
    M_Y: float = 1.0,
) -> pd.DataFrame:
    """Return a copy with an epsilon column for posterior-distribution rows."""
    out = df.copy()
    if len(out) == 0:
        out["epsilon"] = []
        return out
    out["epsilon"] = [
        epsilon_for_distribution_candidate(
            ell=float(row.ell_model),
            r=float(row.r),
            sigma=float(row.sigma),
            n=n,
            delta=delta,
            L=L,
            M_Y=M_Y,
        )
        for row in out.itertuples(index=False)
    ]
    if _NORM["enabled"] and len(out):
        values = [_joint_epsilon(float(row.ell_model), float(row.r), float(row.sigma),
                                n, delta, L, M_Y, _NORM["epsilon_1"])
                  for row in out.itertuples(index=False)]
        out["epsilon_sampling_only"] = [v[0] for v in values]
        out["epsilon_normalisation_increase"] = [v[1] - v[0] for v in values]
    return out


def top_nll_ties_by_epsilon(
    df: pd.DataFrame, top_k: int, *, epsilon_ascending: bool
) -> pd.DataFrame:
    """Select top_k across rounded-NLL groups, using epsilon within each group."""
    if df.empty:
        return df.copy()
    valid = df.loc[np.isfinite(df["nll_post_mean"])].copy()
    if valid.empty:
        return valid
    valid["_rounded_nll"] = valid["nll_post_mean"].map(
        lambda score: float(f"{score:.{_NLL_TIE_DECIMALS}f}")
    )
    ranked = valid.sort_values(
        ["_rounded_nll", "epsilon", "nll_post_mean", "ell_model", "r", "sigma"],
        ascending=[True, epsilon_ascending, True, True, True, True],
    )
    return ranked.head(top_k).drop(columns="_rounded_nll").copy()


def top_private_nll_rows(
    df: pd.DataFrame,
    top_k: int,
    epsilon_threshold: float,
) -> pd.DataFrame:
    """Pick feasible candidates across NLL groups, prioritising epsilon within ties."""
    if "epsilon" not in df.columns:
        raise ValueError("top_private_nll_rows requires an epsilon column")
    feasible = df[np.isfinite(df["epsilon"]) & (df["epsilon"] < epsilon_threshold)].copy()
    if _NORM["enabled"]:
        feasible = feasible[feasible["epsilon_normalisation_increase"] <=
                            _NORM["max_increase"] + 1e-9].copy()
    return top_nll_ties_by_epsilon(feasible, top_k, epsilon_ascending=False)


def unique_distribution_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate rows by (ell_model, r, sigma), preserving first occurrence."""
    if len(rows) == 0:
        return rows.copy()
    out = rows.copy()
    for col in ["ell_model", "r", "sigma"]:
        out[f"_{col}_round"] = out[col].astype(float).round(12)
    out = out.drop_duplicates(subset=["_ell_model_round", "_r_round", "_sigma_round"])
    return out.drop(columns=["_ell_model_round", "_r_round", "_sigma_round"])


# ----------------------------
# Prior-average grid search over independent (f_*, D) pairs
# ----------------------------

def _summary_stats_array(values: list[float] | np.ndarray) -> dict:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "median": float("nan"),
            "q25": float("nan"),
            "q75": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(np.median(arr)),
        "q25": float(np.quantile(arr, 0.25)),
        "q75": float(np.quantile(arr, 0.75)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def summarize_pair_pool(pairs: list[dict]) -> dict:
    """Compact diagnostics for the sampled prior-average (f_*,D) pool."""
    return {
        "n_pairs": int(len(pairs)),
        "true_excursion_volume": _summary_stats_array([p["true_volume"] for p in pairs]),
        "true_excursion_components": _summary_stats_array([p["target_diag"]["n_components"] for p in pairs]),
        "true_excursion_component_width_min": _summary_stats_array([p["target_diag"]["component_width_min"] for p in pairs]),
        "true_excursion_component_width_median": _summary_stats_array([p["target_diag"]["component_width_median"] for p in pairs]),
        "true_excursion_component_width_mean": _summary_stats_array([p["target_diag"]["component_width_mean"] for p in pairs]),
        "target_rejection_attempts": _summary_stats_array([p["target_diag"].get("target_rejection_attempts", 1) for p in pairs]),
        "observed_response_max": _summary_stats_array([p["observed_response_max"] for p in pairs]),
    }


def sample_prior_average_pairs(
    n_pairs: int,
    n_train: int,
    x_target: np.ndarray,
    ell_true: float,
    nsr: float,
    threshold: float,
    seed: int | np.random.SeedSequence,
    M_Y: float = 1.0,
    target_reject: bool = False,
    target_reject_volume_min: float = 0.1,
    target_reject_volume_max: float = 0.9,
    target_reject_max_components: int | None = None,
    target_reject_min_component_width: float = 0.0,
    target_reject_min_mean_component_width: float = 0.0,
    target_reject_max_attempts: int = 10000,
) -> tuple[list[dict], dict]:
    """Sample and store independent accepted (f_*, D) pairs in RAM.

    Each pair contains its own accepted latent target f_* on the common target
    grid and one noisy training dataset D sampled from that target. The target
    rejection rule is the same resolvability rule used in the per-target script:
    acceptance is based only on the target-grid excursion diagnostics.
    """
    if n_pairs <= 0:
        raise ValueError("n_pairs must be positive")
    if not np.isfinite(M_Y) or M_Y < _TRAIN_RESPONSE_BOUND:
        raise ValueError("M_Y must be finite and at least 1 for training responses clipped to [-1, 1]")
    weights = trapezoid_weights(x_target)
    pairs: list[dict] = []

    seed_sequence = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    iterator = seed_sequence.spawn(n_pairs)
    if tqdm is not None:
        iterator = tqdm(iterator, desc="sample_pairs", unit="pair", dynamic_ncols=True)

    for pair_idx, pair_sequence in enumerate(iterator):
        pair_seed = int(pair_sequence.generate_state(1, dtype=np.uint64)[0])
        f_target, target_diag, trials = sample_fixed_target_and_trials_joint_ou(
            x_target=x_target,
            ell_true=ell_true,
            nsr=nsr,
            n_trials=1,
            n_train=n_train,
            seed=pair_seed,
            threshold=threshold,
            weights=weights,
            target_reject=target_reject,
            volume_min=target_reject_volume_min,
            volume_max=target_reject_volume_max,
            max_components=target_reject_max_components,
            min_component_width=target_reject_min_component_width,
            min_mean_component_width=target_reject_min_mean_component_width,
            max_attempts=target_reject_max_attempts,
        )
        trial = trials[0]
        observed_max = float(np.max(np.abs(trial["y_train"])))
        s_true = true_excursion_indicator(f_target, threshold).astype(float)
        true_volume = float(np.dot(weights, s_true))
        pairs.append(
            {
                "pair_index": int(pair_idx),
                "seed": pair_seed,
                "f_target": f_target,
                "s_true": s_true,
                "true_volume": true_volume,
                "target_diag": target_diag,
                "x_train": trial["x_train"],
                "y_train": trial["y_train"],
                "y_clean": trial["y_clean"],
                "noise": trial["noise"],
                "y_test": trial["y_test"],
                "observed_response_max": observed_max,
            }
        )

    return pairs, summarize_pair_pool(pairs)


def evaluate_distribution_candidates_prior_average(
    candidates: list[tuple[float, float, float]],
    pairs: list[dict],
    x_target: np.ndarray,
    n_train: int,
    n_target_grid: int,
    ell_true: float,
    nsr: float,
    threshold: float,
    stage: str,
    hard_set_cutoff: float = 0.5,
    progress_epsilon_threshold: float | None = None,
    progress_delta: float | None = None,
    progress_L: int = 1,
    progress_M_Y: float = 1.0,
) -> pd.DataFrame:
    """Average predictive NLL and excursion diagnostics over stored pairs."""
    if not pairs:
        raise ValueError("pairs must be non-empty")
    if not (0.0 <= hard_set_cutoff <= 1.0):
        raise ValueError("hard_set_cutoff must lie in [0, 1]")

    sigmas_by_ell_r: dict[float, dict[float, list[float]]] = {}
    for ell_model, r, sigma in candidates:
        ell_key = float(ell_model)
        r_key = float(r)
        sigmas_by_ell_r.setdefault(ell_key, {}).setdefault(r_key, []).append(float(sigma))
    sigmas_by_ell_r = {
        ell: {r: unique_sorted(sigmas) for r, sigmas in r_map.items()}
        for ell, r_map in sigmas_by_ell_r.items()
    }

    weights = trapezoid_weights(x_target)
    true_volumes = np.asarray([p["true_volume"] for p in pairs], dtype=float)

    rows: list[dict] = []
    global_best_nll = float("inf")
    global_private_best_nll = float("inf")
    total_ell = len(sigmas_by_ell_r)
    progress = tqdm(total=total_ell, desc=stage, unit="ell", dynamic_ncols=True) if tqdm is not None else None

    for ell_idx, (ell_model, r_to_sigmas) in enumerate(sorted(sigmas_by_ell_r.items()), start=1):
        # Per-ell accumulators. We compute K for each pair once for this ell and
        # reuse it across all r and sigma values under this ell.
        acc: dict[tuple[float, float], dict[str, list[float]]] = {}
        deff_vals: dict[float, list[float]] = {}
        for r, sigma_values in sorted(r_to_sigmas.items()):
            deff_vals[float(r)] = []
            for sigma in sigma_values:
                acc[(float(r), float(sigma))] = {
                    "nll": [],
                    "hard_iou": [],
                    "hard_error": [],
                    "hard_volume": [],
                    "est_volume": [],
                    "volume_abs_err": [],
                    "volume_sq_err": [],
                    "uncertainty_integral": [],
                }

        for pair in pairs:
            x_train = pair["x_train"]
            y_train = pair["y_train"]
            y_test = pair["y_test"]
            s_true = pair["s_true"]
            true_volume = float(pair["true_volume"])

            k_xx = exp_kernel(x_train, x_train, ell_model)
            k_tx = exp_kernel(x_target, x_train, ell_model)

            for r, sigma_values in sorted(r_to_sigmas.items()):
                r = float(r)
                deff_vals[r].append(effective_dimension_from_kernel(k_xx, r))
                mu, cov_diag = posterior_mean_and_cov_diag_from_kernels(
                    k_xx=k_xx,
                    k_tx=k_tx,
                    y_train=y_train,
                    r=r,
                )
                mu = _restore_mean(pair, mu)
                for sigma in sigma_values:
                    sigma = float(sigma)
                    p_exc = posterior_excursion_probability(
                        mu=mu,
                        cov_diag=cov_diag,
                        sigma=sigma,
                        threshold=threshold,
                    )
                    nll = integrated_predictive_nll(y_test, mu, cov_diag, r, sigma, weights)
                    s_hard = (p_exc >= hard_set_cutoff).astype(float)
                    hard_iou = hard_set_iou(s_hard, s_true, weights)
                    hard_error = hard_set_error(s_hard, s_true, weights)
                    hard_volume = float(np.dot(weights, s_hard))
                    est_volume = float(np.dot(weights, p_exc))
                    uncertainty_integral = float(np.dot(weights, p_exc * (1.0 - p_exc)))
                    a = acc[(r, sigma)]
                    a["nll"].append(nll)
                    a["hard_iou"].append(hard_iou)
                    a["hard_error"].append(hard_error)
                    a["hard_volume"].append(hard_volume)
                    a["est_volume"].append(est_volume)
                    a["volume_abs_err"].append(abs(est_volume - true_volume))
                    a["volume_sq_err"].append((est_volume - true_volume) ** 2)
                    a["uncertainty_integral"].append(uncertainty_integral)

        best_nll_this_ell = float("inf")
        for r, sigma_values in sorted(r_to_sigmas.items()):
            r = float(r)
            deff_arr = np.asarray(deff_vals[r], dtype=float)
            for sigma in sigma_values:
                sigma = float(sigma)
                a = acc[(r, sigma)]
                nll_arr = np.asarray(a["nll"], dtype=float)
                hard_iou_arr = np.asarray(a["hard_iou"], dtype=float)
                hard_error_arr = np.asarray(a["hard_error"], dtype=float)
                hard_volume_arr = np.asarray(a["hard_volume"], dtype=float)
                est_volume_arr = np.asarray(a["est_volume"], dtype=float)
                volume_abs_err_arr = np.asarray(a["volume_abs_err"], dtype=float)
                volume_sq_err_arr = np.asarray(a["volume_sq_err"], dtype=float)
                uncertainty_arr = np.asarray(a["uncertainty_integral"], dtype=float)
                best_nll_this_ell = min(best_nll_this_ell, float(np.mean(nll_arr)))

                rows.append({
                    "stage": stage,
                    "search_type": "prior_average_posterior_predictive_nll",
                    "estimator": "analytic_marginal_gaussian_predictive_nll",
                    "n_train": n_train,
                    "n_target_grid": n_target_grid,
                    "ell_true": ell_true,
                    "ell_model": ell_model,
                    "nsr": nsr,
                    "threshold": threshold,
                    "r": r,
                    "sigma": sigma,
                    "n_pairs": len(pairs),
                    # Keep n_trials for compatibility with existing analysis scripts.
                    "n_trials": len(pairs),
                    "hard_set_cutoff": hard_set_cutoff,
                    "true_excursion_volume_mean": float(np.mean(true_volumes)),
                    "true_excursion_volume_std": float(np.std(true_volumes)),
                    "nll_post_mean": float(np.mean(nll_arr)),
                    "nll_post_std": float(np.std(nll_arr)),
                    "posterior_hard_iou_mean": float(np.mean(hard_iou_arr)),
                    "posterior_hard_iou_std": float(np.std(hard_iou_arr)),
                    "posterior_hard_error_mean": float(np.mean(hard_error_arr)),
                    "posterior_hard_error_std": float(np.std(hard_error_arr)),
                    "posterior_hard_volume_mean": float(np.mean(hard_volume_arr)),
                    "posterior_hard_volume_std": float(np.std(hard_volume_arr)),
                    "est_ET_mean": float(np.mean(est_volume_arr)),
                    "est_ET_std_across_pairs": float(np.std(est_volume_arr)),
                    "volume_abs_err_mean": float(np.mean(volume_abs_err_arr)),
                    "volume_abs_err_std": float(np.std(volume_abs_err_arr)),
                    "volume_rmse": float(np.sqrt(np.mean(volume_sq_err_arr))),
                    "uncertainty_integral_mean": float(np.mean(uncertainty_arr)),
                    "uncertainty_integral_std": float(np.std(uncertainty_arr)),
                    "effective_dim_mean": float(np.mean(deff_arr)),
                    "effective_dim_std": float(np.std(deff_arr)),
                    "effective_dim_min": float(np.min(deff_arr)),
                    "effective_dim_max": float(np.max(deff_arr)),
                })

        global_best_nll = min(global_best_nll, best_nll_this_ell)
        postfix = dict(ell=f"{ell_model:g}",
                       ell_best_nll=f"{best_nll_this_ell:.4f}",
                       global_best_nll=f"{global_best_nll:.4f}")
        if progress_epsilon_threshold is not None:
            if progress_delta is None:
                raise ValueError("progress_delta is required for privacy-feasible progress")
            current_ell_rows = pd.DataFrame([
                row for row in rows if row["ell_model"] == ell_model
            ])
            accounted = add_epsilon_column(
                current_ell_rows, n=n_train, delta=progress_delta,
                L=progress_L, M_Y=progress_M_Y,
            )
            feasible = (np.isfinite(accounted["epsilon"])
                        & (accounted["epsilon"] < progress_epsilon_threshold))
            if _NORM["enabled"]:
                feasible &= (accounted["epsilon_normalisation_increase"]
                             <= _NORM["max_increase"] + 1e-9)
            if feasible.any():
                global_private_best_nll = min(
                    global_private_best_nll,
                    float(accounted.loc[feasible, "nll_post_mean"].min()),
                )
            postfix["global_private_best_nll"] = (
                f"{global_private_best_nll:.4f}"
                if np.isfinite(global_private_best_nll) else "none"
            )
        if progress is not None:
            progress.set_postfix(**postfix, refresh=False)
            progress.update(1)
        elif ell_idx == 1 or ell_idx == total_ell:
            print(f"[{stage} {ell_idx}/{total_ell}] " + ", ".join(f"{k}={v}" for k, v in postfix.items()))

    if progress is not None:
        progress.close()

    return pd.DataFrame(rows)


def estimate_single_path_iou_for_distribution_rows_pairs(
    rows: pd.DataFrame,
    pairs: list[dict],
    x_target: np.ndarray,
    threshold: float,
    n_draws_per_pair: int,
    seed: int,
    n_release_paths: int = 1,
    release_fraction_cutoff: float = 0.5,
    jitter: float = 1e-10,
) -> pd.DataFrame:
    """Estimate IoU of an L-path posterior-sample release over stored (f_*,D) pairs.

    Here n_release_paths is the actual number L of posterior sample paths that
    are released. For L=1, each draw is thresholded directly at ``threshold``.
    For L>1, the released hard set is

        {x : L^{-1} sum_{l=1}^L 1{F_D^{(l)}(x) >= threshold}
             >= release_fraction_cutoff}.

    The argument n_draws_per_pair is the number of independent repetitions of
    this L-path release used to estimate expected IoU. The
    ``release_fraction_cutoff`` argument is ignored when L=1.
    """
    if n_release_paths <= 0:
        raise ValueError("n_release_paths must be positive")
    if not (0.0 <= release_fraction_cutoff <= 1.0):
        raise ValueError("release_fraction_cutoff must lie in [0,1]")

    out = rows.copy()
    metric_cols = [
        "single_path_iou_mean",
        "single_path_iou_std",
        "single_path_iou_stderr",
        "single_path_iou_n",
        "single_path_iou_draws_per_dataset",
        "single_path_iou_total_std",
        "single_path_iou_total_stderr",
        "single_path_iou_conditional_std_mean",
        "single_path_iou_conditional_std_std",
        "single_path_iou_conditional_std_stderr",
        "single_path_iou_dataset_mean_std",
        "single_path_sign_error_mean",
        "single_path_volume_mean",
        "single_path_volume_abs_err_mean",
        "release_iou_mean",
        "release_iou_std",
        "release_L",
        "release_fraction_cutoff",
        "release_repetitions_per_pair",
    ]
    if len(out) == 0:
        for col in metric_cols:
            out[col] = []
        return out
    if n_draws_per_pair <= 0:
        for col in metric_cols:
            out[col] = np.nan
        out["single_path_iou_n"] = 0
        out["single_path_iou_draws_per_dataset"] = 0
        out["release_L"] = int(n_release_paths)
        out["release_fraction_cutoff"] = (
            np.nan if n_release_paths == 1 else float(release_fraction_cutoff)
        )
        out["release_repetitions_per_pair"] = 0
        return out

    weights = trapezoid_weights(x_target)

    unique_rows = out.copy()
    for col in ["ell_model", "r", "sigma"]:
        unique_rows[f"_{col}_round"] = unique_rows[col].astype(float).round(12)
    unique_rows = unique_rows.drop_duplicates(subset=["_ell_model_round", "_r_round", "_sigma_round"])

    estimates: dict[tuple[float, float, float], dict] = {}
    iterator = unique_rows.itertuples(index=False)
    if tqdm is not None:
        iterator = tqdm(list(iterator), desc="L_path_release_iou_selected", unit="candidate", dynamic_ncols=True)

    n_total_draws = int(n_draws_per_pair) * int(n_release_paths)

    for row in iterator:
        ell = float(row.ell_model)
        r = float(row.r)
        sigma = float(row.sigma)
        key = (round(ell, 12), round(r, 12), round(sigma, 12))
        if key in estimates:
            continue

        # Restart the stream for each candidate. This supplies common random
        # numbers across the top-three comparison and makes results invariant
        # to candidate row order.
        rng = np.random.default_rng(seed)

        iou_vals: list[float] = []
        sign_error_vals: list[float] = []
        volume_vals: list[float] = []
        volume_abs_err_vals: list[float] = []
        per_pair_iou_means: list[float] = []
        per_pair_iou_stds: list[float] = []

        for pair in pairs:
            x_train = pair["x_train"]
            y_train = pair["y_train"]
            s_true = pair["s_true"].astype(bool)
            true_volume = float(pair["true_volume"])
            k_xx = exp_kernel(x_train, x_train, ell)
            k_tx = exp_kernel(x_target, x_train, ell)
            a = symmetrize(k_xx + (r ** 2 + jitter) * np.eye(k_xx.shape[0]))

            alpha = solve_spd_many(a, y_train)
            mu = k_tx @ alpha

            if sigma > 0.0:
                f0_target, f0_train = sample_exp_prior_target_and_train(
                    x_target=x_target,
                    x_train=x_train,
                    ell=ell,
                    n_draws=n_total_draws,
                    rng=rng,
                )
                obs_noise0 = r * rng.standard_normal((len(x_train), n_total_draws))
                residual = y_train.reshape(-1, 1) - (f0_train + obs_noise0)
                beta = solve_spd_many(a, residual)
                core_draws = f0_target + k_tx @ beta
                f_draws = mu.reshape(-1, 1) + sigma * (core_draws - mu.reshape(-1, 1))
            else:
                f_draws = np.repeat(mu.reshape(-1, 1), n_total_draws, axis=1)

            f_draws = _restore_mean(pair, f_draws)
            if n_release_paths == 1:
                # A one-path release is simply the excursion set of that path;
                # no second vote-fraction cutoff is needed.
                s_releases = f_draws.reshape(
                    len(x_target), int(n_draws_per_pair)
                ) >= threshold
            else:
                # General L-path compatibility path.
                f_draws = f_draws.reshape(
                    len(x_target), int(n_release_paths), int(n_draws_per_pair)
                )
                release_fraction = np.mean(f_draws >= threshold, axis=1)
                s_releases = release_fraction >= release_fraction_cutoff

            inter = weights @ np.logical_and(s_releases, s_true.reshape(-1, 1)).astype(float)
            union = weights @ np.logical_or(s_releases, s_true.reshape(-1, 1)).astype(float)
            ious_arr = np.ones_like(union, dtype=float)
            np.divide(inter, union, out=ious_arr, where=union > 1e-14)
            per_pair_iou_means.append(float(np.mean(ious_arr)))
            per_pair_iou_stds.append(float(np.std(ious_arr)))

            sign_errors = weights @ np.logical_xor(s_releases, s_true.reshape(-1, 1)).astype(float)
            volumes = weights @ s_releases.astype(float)

            iou_vals.extend(np.asarray(ious_arr, dtype=float).tolist())
            sign_error_vals.extend(np.asarray(sign_errors, dtype=float).tolist())
            volume_vals.extend(np.asarray(volumes, dtype=float).tolist())
            volume_abs_err_vals.extend(np.abs(np.asarray(volumes, dtype=float) - true_volume).tolist())

        iou_arr = np.asarray(iou_vals, dtype=float)
        per_pair_mean_arr = np.asarray(per_pair_iou_means, dtype=float)
        per_pair_std_arr = np.asarray(per_pair_iou_stds, dtype=float)
        n = int(iou_arr.size)
        n_pairs = int(per_pair_mean_arr.size)
        total_std = float(np.std(iou_arr)) if n else float("nan")
        cond_std_mean = float(np.mean(per_pair_std_arr)) if n_pairs else float("nan")
        cond_std_std = float(np.std(per_pair_std_arr)) if n_pairs else float("nan")
        pair_mean_std = float(np.std(per_pair_mean_arr)) if n_pairs else float("nan")
        estimates[key] = {
            # Backward-compatible column names; for L>1 these are L-path release metrics.
            "single_path_iou_mean": float(np.mean(iou_arr)) if n else float("nan"),
            "single_path_iou_std": cond_std_mean,
            "single_path_iou_stderr": float(np.std(per_pair_mean_arr) / np.sqrt(n_pairs)) if n_pairs else float("nan"),
            "single_path_iou_n": n,
            "single_path_iou_draws_per_dataset": int(n_draws_per_pair),
            "single_path_iou_total_std": total_std,
            "single_path_iou_total_stderr": float(total_std / np.sqrt(n)) if n else float("nan"),
            "single_path_iou_conditional_std_mean": cond_std_mean,
            "single_path_iou_conditional_std_std": cond_std_std,
            "single_path_iou_conditional_std_stderr": float(cond_std_std / np.sqrt(n_pairs)) if n_pairs else float("nan"),
            "single_path_iou_dataset_mean_std": pair_mean_std,
            "single_path_sign_error_mean": float(np.mean(sign_error_vals)) if n else float("nan"),
            "single_path_volume_mean": float(np.mean(volume_vals)) if n else float("nan"),
            "single_path_volume_abs_err_mean": float(np.mean(volume_abs_err_vals)) if n else float("nan"),
            "release_iou_mean": float(np.mean(iou_arr)) if n else float("nan"),
            "release_iou_std": cond_std_mean,
            "release_L": int(n_release_paths),
            "release_fraction_cutoff": (
                np.nan if n_release_paths == 1 else float(release_fraction_cutoff)
            ),
            "release_repetitions_per_pair": int(n_draws_per_pair),
        }

    for col in metric_cols:
        out[col] = np.nan
    out["single_path_iou_n"] = 0
    out["single_path_iou_draws_per_dataset"] = 0
    out["release_L"] = int(n_release_paths)
    out["release_fraction_cutoff"] = (
        np.nan if n_release_paths == 1 else float(release_fraction_cutoff)
    )
    out["release_repetitions_per_pair"] = int(n_draws_per_pair)
    for idx, row in out.iterrows():
        key = (round(float(row["ell_model"]), 12), round(float(row["r"]), 12), round(float(row["sigma"]), 12))
        est = estimates.get(key, {})
        for col, value in est.items():
            out.at[idx, col] = value
    return out


def _copy_single_path_estimates(target_df: pd.DataFrame, source_df: pd.DataFrame) -> pd.DataFrame:
    """Copy selected one-path diagnostics from deduplicated source rows."""
    if len(target_df) == 0 or len(source_df) == 0:
        return target_df
    out = target_df.copy()
    cols = [
        "single_path_iou_mean",
        "single_path_iou_std",
        "single_path_iou_stderr",
        "single_path_iou_n",
        "single_path_iou_draws_per_dataset",
        "single_path_iou_total_std",
        "single_path_iou_total_stderr",
        "single_path_iou_conditional_std_mean",
        "single_path_iou_conditional_std_std",
        "single_path_iou_conditional_std_stderr",
        "single_path_iou_dataset_mean_std",
        "single_path_sign_error_mean",
        "single_path_volume_mean",
        "single_path_volume_abs_err_mean",
        "release_iou_mean",
        "release_iou_std",
        "release_L",
        "release_fraction_cutoff",
        "release_repetitions_per_pair",
    ]
    for col in cols:
        if col not in out.columns:
            out[col] = np.nan
    for idx, row in out.iterrows():
        mask = (
            np.isclose(source_df["ell_model"].astype(float), float(row["ell_model"]))
            & np.isclose(source_df["r"].astype(float), float(row["r"]))
            & np.isclose(source_df["sigma"].astype(float), float(row["sigma"]))
        )
        if np.any(mask):
            src = source_df.loc[mask].iloc[0]
            for col in cols:
                if col in source_df.columns:
                    out.at[idx, col] = src[col]
    return out


def _finite_np(values: list[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


def median_iqr_summary(values: list[float] | np.ndarray) -> dict:
    """Return n, median, q25, q75, min, max for finite values."""
    arr = _finite_np(values)
    if arr.size == 0:
        return {
            "n": 0,
            "median": float("nan"),
            "q25": float("nan"),
            "q75": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }
    return {
        "n": int(arr.size),
        "median": float(np.median(arr)),
        "q25": float(np.quantile(arr, 0.25)),
        "q75": float(np.quantile(arr, 0.75)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _fmt_float(x: float, digits: int = 3) -> str:
    if not np.isfinite(float(x)):
        return "NA"
    return f"{float(x):.{digits}f}"


def _fmt_pct(x: float, digits: int = 1) -> str:
    if not np.isfinite(float(x)):
        return "NA"
    value = 100.0 * float(x)
    if abs(value) < 0.5 * 10.0 ** (-digits):
        value = 0.0
    return f"{value:.{digits}f}\\%"


def _fmt_median_iqr(summary: dict, kind: str = "num") -> str:
    if kind == "pct":
        digits = 0 if abs(100.0 * float(summary["median"])) >= 100.0 else 1
        return (
            f"{_fmt_pct(summary['median'], digits)}\\,["
            f"{_fmt_pct(summary['q25'], digits)},{_fmt_pct(summary['q75'], digits)}]"
        )
    if kind == "deff":
        magnitude = abs(float(summary["median"]))
        digits = 1 if magnitude >= 10.0 else (2 if magnitude >= 1.0 else 3)
        return (
            f"{_fmt_float(summary['median'], digits)}\\,["
            f"{_fmt_float(summary['q25'], digits)},{_fmt_float(summary['q75'], digits)}]"
        )
    if kind == "epsilon":
        return f"{_fmt_float(summary['median'], 2)}\\,[{_fmt_float(summary['q25'], 2)},{_fmt_float(summary['q75'], 2)}]"
    if kind == "small":
        return f"{_fmt_float(summary['median'], 4)}\\,[{_fmt_float(summary['q25'], 4)},{_fmt_float(summary['q75'], 4)}]"
    return f"{_fmt_float(summary['median'], 3)}\\,[{_fmt_float(summary['q25'], 3)},{_fmt_float(summary['q75'], 3)}]"


def _fmt_scalar(x: float, kind: str = "num") -> str:
    if kind == "pct":
        return _fmt_pct(x)
    if kind == "epsilon":
        if not np.isfinite(float(x)):
            return "NA"
        value = float(x)
        if abs(value) >= 1.0e4:
            exponent = int(np.floor(np.log10(abs(value))))
            coefficient = value / (10.0 ** exponent)
            return f"{coefficient:.3g}\\cdotp 10^{{{exponent}}}"
        if abs(value) >= 100.0:
            return f"{value:.0f}"
        if abs(value) >= 10.0:
            return f"{value:.1f}"
        return f"{value:.2f}"
    if kind == "small":
        return _fmt_float(x, 4)
    return _fmt_float(x, 3)


def select_main_text_reference_rows(
    top3_unconstrained: pd.DataFrame,
    top3_private: pd.DataFrame,
) -> tuple[pd.Series | None, pd.Series | None]:
    """Select the first row of each ranked shortlist for the paper table."""
    return (
        None if top3_unconstrained.empty else top3_unconstrained.iloc[0],
        None if top3_private.empty else top3_private.iloc[0],
    )


def evaluate_candidate_pairwise_for_main_table(
    row: pd.Series,
    pairs: list[dict],
    x_target: np.ndarray,
    threshold: float,
    hard_set_cutoff: float,
    n_draws_per_pair: int,
    seed: int,
    hard_map_cutoff_override: float | None = None,
    path_threshold_override: float | None = None,
    release_fraction_cutoff_override: float | None = None,
    n_release_paths: int = 1,
    jitter: float = 1e-10,
) -> dict:
    """Compute pair-level diagnostics for one selected candidate.

    For L=1, the released set is the excursion set of the sampled path,
    ``{x : F_D^(1)(x) >= threshold}``. For L>1, it is

        {x : L^{-1} sum_l 1{F_D^{(l)}(x) >= threshold}
             >= release_fraction_cutoff}.

    n_draws_per_pair is the number of independent repetitions of this L-path
    release used to estimate expected utility. The release-fraction cutoff is
    ignored when L=1.
    """
    if n_release_paths <= 0:
        raise ValueError("n_release_paths must be positive")

    ell = float(row["ell_model"])
    r = float(row["r"])
    sigma = float(row["sigma"])
    epsilon = float(row.get("epsilon", np.nan))

    weights = trapezoid_weights(x_target)
    rng = np.random.default_rng(seed)
    hard_map_cutoff_to_use = (
        float(hard_set_cutoff)
        if hard_map_cutoff_override is None
        else float(hard_map_cutoff_override)
    )
    # Kept for backward compatibility; by default this is the scientific threshold.
    path_threshold_to_use = (
        float(threshold)
        if path_threshold_override is None
        else float(path_threshold_override)
    )
    release_fraction_cutoff_to_use = (
        0.5
        if release_fraction_cutoff_override is None
        else float(release_fraction_cutoff_override)
    )
    if not (0.0 <= release_fraction_cutoff_to_use <= 1.0):
        raise ValueError("release_fraction_cutoff_override must lie in [0,1]")

    raw: dict[str, list[float]] = {
        "nll": [],
        "hard_map_iou": [],
        "hard_map_error": [],
        "hard_map_volume": [],
        "posterior_expected_volume": [],
        "volume_abs_err": [],
        "effective_dim": [],
        # Backward-compatible names; for L>1 these are L-path vote release metrics.
        "one_path_iou_mean": [],
        "one_path_iou_std": [],
        "one_path_volume_abs_err_mean": [],
        "one_path_sign_error_mean": [],
        "release_iou_mean": [],
        "release_iou_std": [],
    }

    n_total_draws = int(n_draws_per_pair) * int(n_release_paths)

    for pair in pairs:
        x_train = pair["x_train"]
        y_train = pair["y_train"]
        s_true = pair["s_true"].astype(bool)
        s_true_float = s_true.astype(float)
        true_volume = float(pair["true_volume"])

        k_xx = exp_kernel(x_train, x_train, ell)
        k_tx = exp_kernel(x_target, x_train, ell)
        raw["effective_dim"].append(effective_dimension_from_kernel(k_xx, r))

        mu, cov_diag = posterior_mean_and_cov_diag_from_kernels(
            k_xx=k_xx,
            k_tx=k_tx,
            y_train=y_train,
            r=r,
        )
        mu = _restore_mean(pair, mu)
        p_exc = posterior_excursion_probability(
            mu=mu,
            cov_diag=cov_diag,
            sigma=sigma,
            threshold=threshold,
        )
        raw["nll"].append(integrated_predictive_nll(pair["y_test"], mu, cov_diag, r, sigma, weights))

        s_hard = (p_exc >= hard_map_cutoff_to_use).astype(float)
        raw["hard_map_iou"].append(hard_set_iou(s_hard, s_true_float, weights))
        raw["hard_map_error"].append(hard_set_error(s_hard, s_true_float, weights))
        hard_volume = float(np.dot(weights, s_hard))
        raw["hard_map_volume"].append(hard_volume)
        est_volume = float(np.dot(weights, p_exc))
        raw["posterior_expected_volume"].append(est_volume)
        raw["volume_abs_err"].append(abs(est_volume - true_volume))

        if n_draws_per_pair > 0:
            a = symmetrize(k_xx + (r ** 2 + jitter) * np.eye(k_xx.shape[0]))
            if sigma > 0.0:
                f0_target, f0_train = sample_exp_prior_target_and_train(
                    x_target=x_target,
                    x_train=x_train,
                    ell=ell,
                    n_draws=n_total_draws,
                    rng=rng,
                )
                obs_noise0 = r * rng.standard_normal((len(x_train), n_total_draws))
                residual = y_train.reshape(-1, 1) - (f0_train + obs_noise0)
                beta = solve_spd_many(a, residual)
                core_draws = f0_target + k_tx @ beta
                centered_mu = mu - pair.get("private_mean", 0.0)
                f_draws = mu.reshape(-1, 1) + sigma * (core_draws - centered_mu.reshape(-1, 1))
            else:
                f_draws = np.repeat(mu.reshape(-1, 1), n_total_draws, axis=1)

            if n_release_paths == 1:
                # Directly threshold each posterior path at the scientific
                # excursion level.  For L=1 this is equivalent to every vote
                # cutoff c in (0,1].
                s_releases = f_draws.reshape(
                    len(x_target), int(n_draws_per_pair)
                ) >= path_threshold_to_use
            else:
                f_draws = f_draws.reshape(
                    len(x_target), int(n_release_paths), int(n_draws_per_pair)
                )
                release_fraction = np.mean(
                    f_draws >= path_threshold_to_use, axis=1
                )
                s_releases = release_fraction >= release_fraction_cutoff_to_use

            inter = weights @ np.logical_and(s_releases, s_true.reshape(-1, 1)).astype(float)
            union = weights @ np.logical_or(s_releases, s_true.reshape(-1, 1)).astype(float)
            ious = np.ones_like(union, dtype=float)
            np.divide(inter, union, out=ious, where=union > 1e-14)
            volumes = weights @ s_releases.astype(float)
            sign_errors = weights @ np.logical_xor(s_releases, s_true.reshape(-1, 1)).astype(float)

            raw["one_path_iou_mean"].append(float(np.mean(ious)))
            raw["one_path_iou_std"].append(float(np.std(ious)))
            raw["one_path_volume_abs_err_mean"].append(float(np.mean(np.abs(volumes - true_volume))))
            raw["one_path_sign_error_mean"].append(float(np.mean(sign_errors)))
            raw["release_iou_mean"].append(float(np.mean(ious)))
            raw["release_iou_std"].append(float(np.std(ious)))
        else:
            for key in [
                "one_path_iou_mean",
                "one_path_iou_std",
                "one_path_volume_abs_err_mean",
                "one_path_sign_error_mean",
                "release_iou_mean",
                "release_iou_std",
            ]:
                raw[key].append(float("nan"))

    summaries = {name: median_iqr_summary(vals) for name, vals in raw.items()}
    return {
        "hyperparameters": {
            "ell_model": ell,
            "r": r,
            "sigma": sigma,
            "epsilon": epsilon,
            "nll_post_mean": float(row.get("nll_post_mean", np.nan)),
            "posterior_hard_iou_mean": float(row.get("posterior_hard_iou_mean", np.nan)),
            "single_path_iou_mean": float(row.get("single_path_iou_mean", np.nan)),
            "release_iou_mean": float(row.get("release_iou_mean", row.get("single_path_iou_mean", np.nan))),
            "hard_map_cutoff": hard_map_cutoff_to_use,
            "path_threshold": path_threshold_to_use,
            "release_fraction_cutoff": (
                None if n_release_paths == 1 else release_fraction_cutoff_to_use
            ),
            "release_rule": (
                "direct_path_threshold" if n_release_paths == 1 else "path_vote_fraction"
            ),
            "release_L": int(n_release_paths),
            "release_repetitions_per_pair": int(n_draws_per_pair),
        },
        "raw": raw,
        "summary": summaries,
    }


def _iou_curve_for_threshold_grid(
    scores: np.ndarray,
    pred_weights: np.ndarray,
    inter_weights: np.ndarray,
    true_volume: float,
    threshold_grid: np.ndarray,
) -> np.ndarray:
    """Weighted IoU({score >= t}, true_set) for all t in threshold_grid.

    This uses sorting/cumulative sums, avoiding an O(n_grid * n_points)
    thresholding loop.  Ties match the script's final-table convention
    score >= threshold.
    """
    scores = np.asarray(scores, dtype=float).reshape(-1)
    pred_weights = np.asarray(pred_weights, dtype=float).reshape(-1)
    inter_weights = np.asarray(inter_weights, dtype=float).reshape(-1)
    threshold_grid = np.asarray(threshold_grid, dtype=float).reshape(-1)

    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    wp = pred_weights[order]
    wi = inter_weights[order]

    cwp = np.concatenate(([0.0], np.cumsum(wp)))
    cwi = np.concatenate(([0.0], np.cumsum(wi)))
    # side="left" gives score >= threshold.
    idx = np.searchsorted(s, threshold_grid, side="left")

    pred_vol = cwp[-1] - cwp[idx]
    inter = cwi[-1] - cwi[idx]
    union = true_volume + pred_vol - inter
    out = np.ones_like(union, dtype=float)
    np.divide(inter, union, out=out, where=union > 1e-14)
    return out


def _choose_best_threshold(
    threshold_grid: np.ndarray,
    mean_iou_curve: np.ndarray,
    default_value: float,
) -> tuple[float, float]:
    """Choose best threshold, breaking ties by closeness to default_value."""
    threshold_grid = np.asarray(threshold_grid, dtype=float)
    mean_iou_curve = np.asarray(mean_iou_curve, dtype=float)
    if threshold_grid.size == 0 or mean_iou_curve.size == 0:
        return float("nan"), float("nan")
    best = float(np.nanmax(mean_iou_curve))
    tol = 1e-12
    candidates = np.where(np.isfinite(mean_iou_curve) & (mean_iou_curve >= best - tol))[0]
    if candidates.size == 0:
        idx = int(np.nanargmax(mean_iou_curve))
    else:
        idx = int(candidates[np.argmin(np.abs(threshold_grid[candidates] - default_value))])
    return float(threshold_grid[idx]), float(mean_iou_curve[idx])


def tune_one_path_value_threshold_for_candidate(
    row: pd.Series,
    pairs: list[dict],
    x_target: np.ndarray,
    true_excursion_threshold: float,
    n_draws_per_pair: int,
    seed: int,
    path_value_threshold_grid: np.ndarray,
    jitter: float = 1e-10,
) -> dict:
    """Select a sampled-path value threshold c on validation pairs.

    For every validation pair and posterior draw, this evaluates

        IoU({x: F_D^(1)(x) >= c}, {x: f_*(x) >= t})

    on ``path_value_threshold_grid`` and maximises the mean IoU over both pairs
    and draws. Ties are broken in favour of the value closest to the scientific
    excursion threshold t. The validation draws are utility Monte Carlo only;
    they are not additional releases and therefore do not compose privacy.
    """
    if not pairs:
        raise ValueError("pairs must be non-empty")
    if n_draws_per_pair <= 0:
        raise ValueError("n_draws_per_pair must be positive")

    grid = np.asarray(path_value_threshold_grid, dtype=float).reshape(-1)
    if grid.size < 2 or not np.all(np.isfinite(grid)):
        raise ValueError("path_value_threshold_grid must contain at least two finite values")
    if np.any(np.diff(grid) <= 0):
        raise ValueError("path_value_threshold_grid must be strictly increasing")

    ell = float(row["ell_model"])
    r = float(row["r"])
    sigma = float(row["sigma"])
    weights = trapezoid_weights(x_target)
    rng = np.random.default_rng(seed)
    iou_sum = np.zeros(grid.size, dtype=float)
    n_iou = 0

    for pair in pairs:
        x_train = pair["x_train"]
        y_train = pair["y_train"]
        s_true = pair["s_true"].astype(bool)
        true_volume = float(pair["true_volume"])
        inter_weights = weights * s_true.astype(float)

        k_xx = exp_kernel(x_train, x_train, ell)
        k_tx = exp_kernel(x_target, x_train, ell)
        a = symmetrize(k_xx + (r ** 2 + jitter) * np.eye(k_xx.shape[0]))
        alpha = solve_spd_many(a, y_train)
        mu = k_tx @ alpha

        if sigma > 0.0:
            f0_target, f0_train = sample_exp_prior_target_and_train(
                x_target=x_target,
                x_train=x_train,
                ell=ell,
                n_draws=n_draws_per_pair,
                rng=rng,
            )
            obs_noise0 = r * rng.standard_normal((len(x_train), n_draws_per_pair))
            residual = y_train.reshape(-1, 1) - (f0_train + obs_noise0)
            beta = solve_spd_many(a, residual)
            core_draws = f0_target + k_tx @ beta
            f_draws = mu.reshape(-1, 1) + sigma * (
                core_draws - mu.reshape(-1, 1)
            )
        else:
            f_draws = np.repeat(mu.reshape(-1, 1), n_draws_per_pair, axis=1)

        f_draws = _restore_mean(pair, f_draws)
        for draw_idx in range(n_draws_per_pair):
            iou_sum += _iou_curve_for_threshold_grid(
                scores=f_draws[:, draw_idx],
                pred_weights=weights,
                inter_weights=inter_weights,
                true_volume=true_volume,
                threshold_grid=grid,
            )
            n_iou += 1

    mean_iou_curve = iou_sum / float(n_iou)
    selected_c, selected_mean_iou = _choose_best_threshold(
        threshold_grid=grid,
        mean_iou_curve=mean_iou_curve,
        default_value=true_excursion_threshold,
    )
    default_idx = int(np.argmin(np.abs(grid - true_excursion_threshold)))
    selected_idx = int(np.argmin(np.abs(grid - selected_c)))
    return {
        "ell_model": ell,
        "r": r,
        "sigma": sigma,
        "path_value_threshold_c": selected_c,
        "path_value_mean_iou": selected_mean_iou,
        "scientific_threshold_t": float(true_excursion_threshold),
        "scientific_threshold_grid_mean_iou": float(mean_iou_curve[default_idx]),
        "path_value_threshold_grid": grid.tolist(),
        "path_value_iou_curve": mean_iou_curve.tolist(),
        "selected_at_grid_boundary": bool(
            selected_idx == 0 or selected_idx == grid.size - 1
        ),
        "n_validation_pairs": int(len(pairs)),
        "n_draws_per_validation_pair": int(n_draws_per_pair),
        "common_random_seed": int(seed),
    }


def tune_thresholds_for_selected_candidate(
    row: pd.Series,
    pairs: list[dict],
    x_target: np.ndarray,
    threshold: float,
    hard_set_cutoff: float,
    n_draws_per_pair: int,
    seed: int,
    map_threshold_grid: np.ndarray,
    path_threshold_grid: np.ndarray,
    n_release_paths: int = 1,
    jitter: float = 1e-10,
) -> dict:
    """Tune final hard-map cutoff and L-path vote-fraction cutoff.

    This is called only after the final candidates have been selected.  It does
    not affect grid search, NLL selection, epsilon computation, or candidate
    ranking.  The released set is

        {x : L^{-1} sum_l 1{F_D^{(l)}(x) >= threshold} >= q}.

    The argument path_threshold_grid is retained for backward compatibility but
    is now interpreted as the grid of vote-fraction cutoffs q in [0,1].
    """
    if n_release_paths <= 0:
        raise ValueError("n_release_paths must be positive")

    ell = float(row["ell_model"])
    r = float(row["r"])
    sigma = float(row["sigma"])

    weights = trapezoid_weights(x_target)
    rng = np.random.default_rng(seed)

    map_threshold_grid = np.asarray(map_threshold_grid, dtype=float)
    fraction_cutoff_grid = np.asarray(path_threshold_grid, dtype=float)

    map_iou_sum = np.zeros(map_threshold_grid.size, dtype=float)
    map_count = 0

    release_iou_sum = np.zeros(fraction_cutoff_grid.size, dtype=float)
    release_count = 0

    n_total_draws = int(n_draws_per_pair) * int(n_release_paths)

    for pair in pairs:
        x_train = pair["x_train"]
        y_train = pair["y_train"]
        s_true = pair["s_true"].astype(bool)
        true_volume = float(pair["true_volume"])
        pred_weights = weights
        inter_weights = weights * s_true.astype(float)

        k_xx = exp_kernel(x_train, x_train, ell)
        k_tx = exp_kernel(x_target, x_train, ell)
        mu, cov_diag = posterior_mean_and_cov_diag_from_kernels(
            k_xx=k_xx,
            k_tx=k_tx,
            y_train=y_train,
            r=r,
        )
        mu = _restore_mean(pair, mu)
        p_exc = posterior_excursion_probability(
            mu=mu,
            cov_diag=cov_diag,
            sigma=sigma,
            threshold=threshold,
        )
        map_iou_sum += _iou_curve_for_threshold_grid(
            scores=p_exc,
            pred_weights=pred_weights,
            inter_weights=inter_weights,
            true_volume=true_volume,
            threshold_grid=map_threshold_grid,
        )
        map_count += 1

        if n_draws_per_pair > 0 and fraction_cutoff_grid.size > 0:
            a = symmetrize(k_xx + (r ** 2 + jitter) * np.eye(k_xx.shape[0]))
            if sigma > 0.0:
                f0_target, f0_train = sample_exp_prior_target_and_train(
                    x_target=x_target,
                    x_train=x_train,
                    ell=ell,
                    n_draws=n_total_draws,
                    rng=rng,
                )
                obs_noise0 = r * rng.standard_normal((len(x_train), n_total_draws))
                residual = y_train.reshape(-1, 1) - (f0_train + obs_noise0)
                beta = solve_spd_many(a, residual)
                core_draws = f0_target + k_tx @ beta
                centered_mu = mu - pair.get("private_mean", 0.0)
                f_draws = mu.reshape(-1, 1) + sigma * (core_draws - centered_mu.reshape(-1, 1))
            else:
                f_draws = np.repeat(mu.reshape(-1, 1), n_total_draws, axis=1)

            f_draws = f_draws.reshape(len(x_target), int(n_release_paths), int(n_draws_per_pair))
            release_fraction = np.mean(f_draws >= threshold, axis=1)

            pair_curve = np.zeros(fraction_cutoff_grid.size, dtype=float)
            for j in range(release_fraction.shape[1]):
                pair_curve += _iou_curve_for_threshold_grid(
                    scores=release_fraction[:, j],
                    pred_weights=pred_weights,
                    inter_weights=inter_weights,
                    true_volume=true_volume,
                    threshold_grid=fraction_cutoff_grid,
                )
            release_iou_sum += pair_curve / float(release_fraction.shape[1])
            release_count += 1

    map_curve = map_iou_sum / max(map_count, 1)
    hard_map_threshold, hard_map_mean_iou = _choose_best_threshold(
        map_threshold_grid,
        map_curve,
        default_value=hard_set_cutoff,
    )

    if release_count > 0:
        release_curve = release_iou_sum / float(release_count)
        release_fraction_cutoff, release_mean_iou = _choose_best_threshold(
            fraction_cutoff_grid,
            release_curve,
            default_value=0.5,
        )
    else:
        release_curve = np.full(fraction_cutoff_grid.shape, np.nan, dtype=float)
        release_fraction_cutoff, release_mean_iou = 0.5, float("nan")

    map_default_idx = int(np.argmin(np.abs(map_threshold_grid - hard_set_cutoff))) if map_threshold_grid.size else 0
    release_default_idx = int(np.argmin(np.abs(fraction_cutoff_grid - 0.5))) if fraction_cutoff_grid.size else 0

    return {
        "ell_model": ell,
        "r": r,
        "sigma": sigma,
        "hard_map_threshold": hard_map_threshold,
        "hard_map_mean_iou": hard_map_mean_iou,
        "hard_map_default_threshold": float(hard_set_cutoff),
        "hard_map_default_grid_mean_iou": float(map_curve[map_default_idx]) if map_threshold_grid.size else float("nan"),
        "hard_map_threshold_grid": map_threshold_grid.tolist(),
        "hard_map_iou_curve": map_curve.tolist(),
        # Backward-compatible names for JSON/printing.
        "path_threshold": float(threshold),
        "path_mean_iou": release_mean_iou,
        "path_default_threshold": float(threshold),
        "path_default_grid_mean_iou": float(release_curve[release_default_idx]) if fraction_cutoff_grid.size else float("nan"),
        "path_threshold_grid": fraction_cutoff_grid.tolist(),
        "path_iou_curve": release_curve.tolist(),
        # Explicit L-path release names.
        "release_L": int(n_release_paths),
        "release_fraction_cutoff": release_fraction_cutoff,
        "release_fraction_mean_iou": release_mean_iou,
        "release_fraction_default_cutoff": 0.5,
        "release_fraction_default_grid_mean_iou": float(release_curve[release_default_idx]) if fraction_cutoff_grid.size else float("nan"),
        "release_fraction_cutoff_grid": fraction_cutoff_grid.tolist(),
        "release_fraction_iou_curve": release_curve.tolist(),
    }


def build_main_text_median_iqr_table(
    uncon_row: pd.Series | None,
    priv_row: pd.Series | None,
    uncon_diag: dict | None,
    priv_diag: dict | None,
    nsr: float,
    epsilon_threshold: float = 10.0,
    one_path_threshold_c: float | None = None,
    one_path_threshold_tuned: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Build one amplitude-NSR column of the paper table."""
    if uncon_row is None or priv_row is None or uncon_diag is None or priv_diag is None:
        empty = pd.DataFrame(columns=["metric", "value"])
        return empty, {}

    uncon_raw = {k: _finite_np(v) for k, v in uncon_diag["raw"].items()}
    priv_raw = {k: _finite_np(v) for k, v in priv_diag["raw"].items()}

    # Continuous NLL may be negative, so compare paired differences in nats.
    nll_uncon = np.asarray(uncon_diag["raw"]["nll"], dtype=float)
    nll_priv = np.asarray(priv_diag["raw"]["nll"], dtype=float)
    nll_difference = nll_priv - nll_uncon

    hard_den = np.asarray(uncon_diag["raw"]["hard_map_iou"], dtype=float)
    one_path_priv = np.asarray(priv_diag["raw"]["one_path_iou_mean"], dtype=float)
    rel_iou_vs_hard_map = np.full_like(hard_den, np.nan, dtype=float)
    hard_mask = np.isfinite(hard_den) & np.isfinite(one_path_priv) & (hard_den > 0)
    rel_iou_vs_hard_map[hard_mask] = 1.0 - one_path_priv[hard_mask] / hard_den[hard_mask]

    summaries = {
        "nsr": {"scalar": float(nsr)},
        "epsilon_unconstrained": {"scalar": float(uncon_row.get("epsilon", np.nan))},
        "deff_unconstrained": median_iqr_summary(uncon_raw["effective_dim"]),
        "deff_private": median_iqr_summary(priv_raw["effective_dim"]),
        "nll_unconstrained": median_iqr_summary(nll_uncon),
        "nll_private": median_iqr_summary(nll_priv),
        "nll_difference": median_iqr_summary(nll_difference),
        "analytic_iou_unconstrained": median_iqr_summary(uncon_raw["hard_map_iou"]),
        "one_path_iou_matched": median_iqr_summary(uncon_raw["one_path_iou_mean"]),
        "one_path_iou_private": median_iqr_summary(priv_raw["one_path_iou_mean"]),
        "relative_iou_gap": median_iqr_summary(rel_iou_vs_hard_map),
        "one_path_threshold_c": {
            "scalar": (
                float(one_path_threshold_c)
                if one_path_threshold_c is not None
                else float(priv_diag["hyperparameters"]["path_threshold"])
            )
        },
        "one_path_threshold_tuned": bool(one_path_threshold_tuned),
    }

    epsilon_label = f"{epsilon_threshold:g}"
    rows = [
        ("NSR", f"{nsr:g}"),
        (r"$\varepsilon$, matched GP", _fmt_scalar(summaries["epsilon_unconstrained"]["scalar"], "epsilon")),
        (r"$d_{\rm eff}$, unconstrained", _fmt_median_iqr(summaries["deff_unconstrained"], "deff")),
        (rf"$d_{{\rm eff}}$, $\varepsilon<{epsilon_label}$", _fmt_median_iqr(summaries["deff_private"], "deff")),
        ("Predictive NLL, unconstrained", _fmt_median_iqr(summaries["nll_unconstrained"], "small")),
        (rf"Predictive NLL, $\varepsilon<{epsilon_label}$", _fmt_median_iqr(summaries["nll_private"], "small")),
        ("Paired NLL difference (constrained - unconstrained)", _fmt_median_iqr(summaries["nll_difference"], "small")),
        ("IoU, unconstrained", _fmt_median_iqr(summaries["analytic_iou_unconstrained"], "num")),
        ("1-path IoU mean, matched GP", _fmt_median_iqr(summaries["one_path_iou_matched"], "num")),
        (rf"$1$-path IoU mean, $\varepsilon<{epsilon_label}$", _fmt_median_iqr(summaries["one_path_iou_private"], "num")),
        ("relative IoU gap", _fmt_median_iqr(summaries["relative_iou_gap"], "pct")),
    ]
    table = pd.DataFrame(rows, columns=["metric", "value"])

    return table, summaries


def build_paper_pairwise_frame(
    pairs: list[dict],
    uncon_diag: dict,
    priv_diag: dict,
) -> pd.DataFrame:
    """Return the pair-level quantities from which the table column is formed."""
    nll_uncon = np.asarray(uncon_diag["raw"]["nll"], dtype=float)
    nll_priv = np.asarray(priv_diag["raw"]["nll"], dtype=float)
    iou_uncon = np.asarray(uncon_diag["raw"]["hard_map_iou"], dtype=float)
    iou_matched_path = np.asarray(uncon_diag["raw"]["one_path_iou_mean"], dtype=float)
    iou_priv = np.asarray(priv_diag["raw"]["one_path_iou_mean"], dtype=float)
    n = len(pairs)
    for name, arr in [
        ("nll_unconstrained", nll_uncon),
        ("nll_private", nll_priv),
        ("analytic_iou_unconstrained", iou_uncon),
        ("one_path_iou_matched", iou_matched_path),
        ("one_path_iou_private", iou_priv),
    ]:
        if arr.size != n:
            raise ValueError(f"{name} has {arr.size} values for {n} pairs")

    relative_iou = np.full(n, np.nan, dtype=float)
    iou_mask = np.isfinite(iou_uncon) & np.isfinite(iou_priv) & (iou_uncon > 0)
    relative_iou[iou_mask] = 1.0 - iou_priv[iou_mask] / iou_uncon[iou_mask]

    return pd.DataFrame({
        "pair_index": [int(p["pair_index"]) for p in pairs],
        "pair_seed": [int(p["seed"]) for p in pairs],
        "true_excursion_volume": [float(p["true_volume"]) for p in pairs],
        "nll_unconstrained": nll_uncon,
        "nll_private": nll_priv,
        "nll_difference": nll_priv - nll_uncon,
        "effective_dim_unconstrained": np.asarray(
            uncon_diag["raw"]["effective_dim"], dtype=float
        ),
        "effective_dim_private": np.asarray(
            priv_diag["raw"]["effective_dim"], dtype=float
        ),
        "analytic_iou_unconstrained": iou_uncon,
        "one_path_iou_matched": iou_matched_path,
        "one_path_iou_private": iou_priv,
        "relative_iou_gap": relative_iou,
    })



def run_prior_average_grid_search(
    n_pairs: int,
    n_train: int,
    n_target_grid: int,
    ell_true: float,
    ell_values: list[float],
    r_values: list[float],
    sigma_values: list[float],
    nsr: float,
    threshold: float,
    seed: int,
    out_prefix: Path,
    top_k: int,
    hard_set_cutoff: float = 0.5,
    epsilon_threshold: float = 10.0,
    epsilon_delta: float = 0.005,
    epsilon_L: int = 1,
    M_Y: float = 1.0,
    private_refine_rounds: int = 3,
    target_reject: bool = False,
    target_reject_volume_min: float = 0.1,
    target_reject_volume_max: float = 0.9,
    target_reject_max_components: int | None = None,
    target_reject_min_component_width: float = 0.0,
    target_reject_min_mean_component_width: float = 0.0,
    target_reject_max_attempts: int = 10000,
    n_single_path_iou_draws: int = 1,
    single_path_iou_seed_offset: int = 100000,
    n_validation_pairs: int | None = None,
    validation_seed_offset: int = 10000000,
    tune_final_thresholds: bool = True,
    final_map_threshold_grid_size: int = 101,
    tune_one_path_threshold: bool = False,
    one_path_threshold_radius: float = 0.5,
    one_path_threshold_grid_size: int = 101,
    n_eval_pairs: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, list[dict]]:
    n_eval = n_pairs if n_eval_pairs is None else n_eval_pairs
    if n_eval <= 0:
        raise ValueError("n_eval_pairs must be positive")
    if any(not np.isfinite(sigma) or sigma < 0.0 for sigma in sigma_values):
        raise ValueError("sigma values must be finite and non-negative")
    positive_sigmas = [sigma for sigma in sigma_values if sigma > 0.0]
    if not positive_sigmas:
        raise ValueError("predictive NLL requires at least one positive sigma value")
    if len(positive_sigmas) < len(sigma_values):
        print("Skipping sigma=0 because Gaussian predictive NLL requires positive variance.")
    sigma_gen, sigma_xi = generating_scales(nsr)
    response_generation = {
        "nsr": float(nsr),
        "sigma_gen": sigma_gen,
        "sigma_xi": sigma_xi,
        "training_response_clip": [-_TRAIN_RESPONSE_BOUND, _TRAIN_RESPONSE_BOUND],
    }
    x_target = np.linspace(0.0, 1.0, n_target_grid)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"Sampling {n_pairs} independent (f_*, D) pairs for hyperparameter search "
        f"with n_train={n_train}, ell_true={ell_true:g}, NSR={nsr:g}, "
        f"sigma_gen={sigma_gen:.6g}, sigma_xi={sigma_xi:.6g}."
    )
    pair_sampling_args = dict(
        n_train=n_train,
        x_target=x_target,
        ell_true=ell_true,
        nsr=nsr,
        threshold=threshold,
        M_Y=M_Y,
        target_reject=target_reject,
        target_reject_volume_min=target_reject_volume_min,
        target_reject_volume_max=target_reject_volume_max,
        target_reject_max_components=target_reject_max_components,
        target_reject_min_component_width=target_reject_min_component_width,
        target_reject_min_mean_component_width=target_reject_min_mean_component_width,
        target_reject_max_attempts=target_reject_max_attempts,
    )
    _calibrate_private_mean(make_distribution_candidates(ell_values, r_values, positive_sigmas), n_train, epsilon_delta,
                            epsilon_L, M_Y, epsilon_threshold)
    # Separate seed namespaces for search, cutoff validation, and evaluation.
    tuning_pairs, pair_summary = sample_prior_average_pairs(
        n_pairs=n_pairs,
        seed=np.random.SeedSequence(seed, spawn_key=(0,)),
        **pair_sampling_args,
    )
    _center_pairs(tuning_pairs)
    print(
        "Hyperparameter search pool summary: "
        f"volume median={pair_summary['true_excursion_volume']['median']:.4f}, "
        f"components median={pair_summary['true_excursion_components']['median']:.1f}, "
        f"mean width median={pair_summary['true_excursion_component_width_mean']['median']:.4f}."
    )

    coarse_distribution_candidates = make_distribution_candidates(ell_values, r_values, positive_sigmas)
    print(f"\n=== Coarse prior-average predictive NLL search: {len(coarse_distribution_candidates)} candidates ===")
    coarse_distribution_df = evaluate_distribution_candidates_prior_average(
        candidates=coarse_distribution_candidates,
        pairs=tuning_pairs,
        x_target=x_target,
        n_train=n_train,
        n_target_grid=n_target_grid,
        ell_true=ell_true,
        nsr=nsr,
        threshold=threshold,
        stage="coarse_prior_average_predictive_nll",
        hard_set_cutoff=hard_set_cutoff,
        progress_epsilon_threshold=epsilon_threshold,
        progress_delta=epsilon_delta,
        progress_L=epsilon_L,
        progress_M_Y=M_Y,
    )
    coarse_distribution_df = add_epsilon_column(
        coarse_distribution_df,
        n=n_train,
        delta=epsilon_delta,
        L=epsilon_L,
        M_Y=M_Y,
    )

    # Only privacy-feasible candidates seed refinement.
    top_coarse_distribution_private = top_private_nll_rows(
        coarse_distribution_df, top_k=top_k, epsilon_threshold=epsilon_threshold,
    )
    round1_anchors = unique_distribution_rows(top_coarse_distribution_private.copy())

    refined_distribution_dfs: list[pd.DataFrame] = []
    refined_distribution_df = pd.DataFrame()

    if len(round1_anchors) > 0:
        refined_distribution_candidates = make_refined_distribution_candidates(round1_anchors)
        print(
            f"\n=== Refined prior-average NLL search round 1 "
            f"around {len(round1_anchors)} anchors: {len(refined_distribution_candidates)} candidates ==="
        )
        refined_round_df = evaluate_distribution_candidates_prior_average(
            candidates=refined_distribution_candidates,
            pairs=tuning_pairs,
            x_target=x_target,
            n_train=n_train,
            n_target_grid=n_target_grid,
            ell_true=ell_true,
            nsr=nsr,
            threshold=threshold,
            stage="refined_prior_average_predictive_nll_round1",
            hard_set_cutoff=hard_set_cutoff,
            progress_epsilon_threshold=epsilon_threshold,
            progress_delta=epsilon_delta,
            progress_L=epsilon_L,
            progress_M_Y=M_Y,
        )
        refined_round_df = add_epsilon_column(
            refined_round_df,
            n=n_train,
            delta=epsilon_delta,
            L=epsilon_L,
            M_Y=M_Y,
        )
        refined_distribution_dfs.append(refined_round_df)
        refined_distribution_df = pd.concat(refined_distribution_dfs, ignore_index=True)

    for refine_round in range(2, private_refine_rounds + 1):
        candidate_pool = refined_distribution_df if len(refined_distribution_df) else coarse_distribution_df
        private_anchors = top_private_nll_rows(candidate_pool, top_k=top_k, epsilon_threshold=epsilon_threshold)
        if len(private_anchors) == 0:
            print(
                f"No epsilon<{epsilon_threshold:g} candidates found for private refinement "
                f"round {refine_round}; stopping."
            )
            break
        private_refined_candidates = make_refined_distribution_candidates(private_anchors)
        print(
            f"\n=== Private refined prior-average NLL search round {refine_round} "
            f"around top {len(private_anchors)} epsilon<{epsilon_threshold:g} anchors: "
            f"{len(private_refined_candidates)} candidates ==="
        )
        private_round_df = evaluate_distribution_candidates_prior_average(
            candidates=private_refined_candidates,
            pairs=tuning_pairs,
            x_target=x_target,
            n_train=n_train,
            n_target_grid=n_target_grid,
            ell_true=ell_true,
            nsr=nsr,
            threshold=threshold,
            stage=f"private_refined_prior_average_predictive_nll_round{refine_round}",
            hard_set_cutoff=hard_set_cutoff,
            progress_epsilon_threshold=epsilon_threshold,
            progress_delta=epsilon_delta,
            progress_L=epsilon_L,
            progress_M_Y=M_Y,
        )
        private_round_df = add_epsilon_column(
            private_round_df,
            n=n_train,
            delta=epsilon_delta,
            L=epsilon_L,
            M_Y=M_Y,
        )
        refined_distribution_dfs.append(private_round_df)
        refined_distribution_df = pd.concat(refined_distribution_dfs, ignore_index=True)
        refined_distribution_df = unique_distribution_rows(refined_distribution_df)

    if len(refined_distribution_df) == 0:
        refined_distribution_df = coarse_distribution_df.copy()

    evaluated_candidates = unique_distribution_rows(
        pd.concat([refined_distribution_df, coarse_distribution_df], ignore_index=True)
    )
    # Matched GP: fixed generating hyperparameters, same private preprocessing.
    matched_r = float(nsr)
    matched_sigma = float(sigma_gen)
    matched_ell = float(ell_true)
    print(f"\nMatched GP benchmark (privately centred and clipped): ell={matched_ell:g}, "
          f"r={matched_r:g}, sigma={matched_sigma:g}; no unconstrained search.")
    top3_distribution_df = evaluate_distribution_candidates_prior_average(
        candidates=[(matched_ell, matched_r, matched_sigma)],
        pairs=tuning_pairs,
        x_target=x_target, n_train=n_train, n_target_grid=n_target_grid,
        ell_true=ell_true, nsr=nsr, threshold=threshold,
        stage="matched_oracle_benchmark", hard_set_cutoff=hard_set_cutoff,
    )
    # The matched GP has fixed generating hyperparameters, but uses the same
    # privately centred/clipped responses and the same composed DP accountant.
    top3_distribution_df = add_epsilon_column(
        top3_distribution_df, n=n_train, delta=epsilon_delta, L=epsilon_L, M_Y=M_Y,
    )

    top3_distribution_private_df = top_private_nll_rows(
        evaluated_candidates,
        top_k=3,
        epsilon_threshold=epsilon_threshold,
    )

    # Explicit per-candidate certificate for the composed Laplace-mean and
    # one-posterior-path mechanisms. The underlying accounting is implemented
    # by _joint_epsilon, which composes RDP before converting to (eps,delta).
    certificate_rows = []
    for rank, (_, candidate) in enumerate(top3_distribution_private_df.iterrows(), 1):
        ell, ridge, scale = (float(candidate[key]) for key in ("ell_model", "r", "sigma"))
        baseline, combined = _joint_epsilon(
            ell, ridge, scale, n_train, epsilon_delta, epsilon_L,
            M_Y, float(_NORM["epsilon_1"]) if _NORM["enabled"] else 0.0)
        increase = combined - baseline
        feasible = (math.isfinite(combined) and combined < epsilon_threshold
                    and (not _NORM["enabled"] or increase <= _NORM["max_increase"] + 1e-9))
        if not feasible:
            raise RuntimeError(f"Selected candidate {rank} fails combined DP certification")
        certificate_rows.append(dict(
            rank=rank, ell_model=ell, r=ridge, sigma=scale,
            sampling_epsilon=baseline, combined_epsilon=combined,
            normalisation_epsilon_increase=increase,
            laplace_mean_epsilon=(float(_NORM["epsilon_1"]) if _NORM["enabled"] else 0.0),
            laplace_mean_scale=(2 * _NORM["aux_bound"] / (n_train * _NORM["epsilon_1"])
                                if _NORM["enabled"] else 0.0),
            delta=epsilon_delta, release_paths=epsilon_L, n_train=n_train,
            epsilon_budget=epsilon_threshold, certified=feasible))
    certificate_path = out_prefix.with_name(out_prefix.name + "_combined_dp_certificates.csv")
    pd.DataFrame(certificate_rows).to_csv(certificate_path, index=False)
    print(f"Saved combined privacy certificates to: {certificate_path}", flush=True)
    if len(certificate_rows) < 3:
        print(f"WARNING: only {len(certificate_rows)} feasible candidates available for top-3.", flush=True)

    matched_baseline, matched_combined = _joint_epsilon(
        matched_ell, matched_r, matched_sigma, n_train, epsilon_delta,
        epsilon_L, M_Y, float(_NORM["epsilon_1"]) if _NORM["enabled"] else 0.0,
    )
    matched_certificate = pd.DataFrame([{
        "ell_model": matched_ell, "r": matched_r, "sigma": matched_sigma,
        "epsilon_sampling_only": matched_baseline,
        "epsilon_combined": matched_combined,
        "epsilon_normalisation_increase": matched_combined - matched_baseline,
        "epsilon_1": float(_NORM["epsilon_1"]) if _NORM["enabled"] else 0.0,
        "delta": epsilon_delta, "n_train": n_train, "release_L": epsilon_L,
        "M_Y": M_Y, "below_epsilon_budget": matched_combined < epsilon_threshold,
    }])
    matched_certificate.to_csv(out_prefix.with_name(
        out_prefix.name + "_matched_dp_certificate.csv"), index=False)
    print(f"Matched GP composed privacy epsilon={matched_combined:.6g}, "
          f"delta={epsilon_delta:g} (budget={epsilon_threshold:g}).", flush=True)

    # Estimate sampled-path utility for the epsilon-feasible shortlist.
    selected_for_single_path = unique_distribution_rows(
        top3_distribution_private_df.copy()
    )
    selected_for_single_path = estimate_single_path_iou_for_distribution_rows_pairs(
        rows=selected_for_single_path,
        pairs=tuning_pairs,
        x_target=x_target,
        threshold=threshold,
        n_draws_per_pair=(0 if tune_one_path_threshold else n_single_path_iou_draws),
        seed=seed + single_path_iou_seed_offset,
        n_release_paths=epsilon_L,
    )
    top3_distribution_df = _copy_single_path_estimates(top3_distribution_df, selected_for_single_path)
    top3_distribution_private_df = _copy_single_path_estimates(top3_distribution_private_df, selected_for_single_path)

    main_text_uncon_row, main_text_priv_row = select_main_text_reference_rows(
        top3_distribution_df,
        top3_distribution_private_df,
    )
    main_text_uncon_diag = None
    main_text_priv_diag = None
    main_text_table_df = pd.DataFrame(columns=["metric", "value"])
    main_text_pairwise_df = pd.DataFrame()
    main_text_table_summaries: dict = {}
    validation_pair_summary = None
    evaluation_pair_summary = None
    main_text_threshold_tuning: dict = {
        "enabled": bool(tune_final_thresholds or tune_one_path_threshold),
        "analytic_probability_cutoff_enabled": bool(tune_final_thresholds),
        "one_path_value_threshold_enabled": bool(tune_one_path_threshold),
        "release_L": int(epsilon_L),
        "validation_seed": None,
        "n_validation_pairs": 0,
        "unconstrained_reference": None,
        "private_candidates": [],
        "private_reference": None,
        "one_path_postprocessing": (
            "validation-selected path-value threshold c"
            if tune_one_path_threshold
            else "directly threshold each posterior path at t"
        ),
    }
    if main_text_uncon_row is not None and main_text_priv_row is not None:
        uncon_hard_map_cutoff = float(hard_set_cutoff)
        priv_hard_map_cutoff = float(hard_set_cutoff)
        priv_path_threshold = float(threshold)
        validation_pairs: list[dict] | None = None

        if tune_final_thresholds or tune_one_path_threshold:
            n_validation = n_pairs if n_validation_pairs is None else int(n_validation_pairs)
            if n_validation <= 0:
                raise ValueError("n_validation_pairs must be positive")
            validation_seed = int(seed + validation_seed_offset)
            print(
                f"\nSampling a separate validation set of {n_validation} "
                "independent (D,f_*) pairs for post-processing selection..."
            )
            validation_pairs, validation_pair_summary = sample_prior_average_pairs(
                n_pairs=n_validation,
                seed=np.random.SeedSequence(validation_seed, spawn_key=(1,)),
                **pair_sampling_args,
            )
            _center_pairs(validation_pairs)
            main_text_threshold_tuning["validation_seed"] = validation_seed
            main_text_threshold_tuning["n_validation_pairs"] = n_validation

        if tune_final_thresholds:
            if validation_pairs is None:
                raise RuntimeError("internal error: missing validation pairs")
            if final_map_threshold_grid_size < 2:
                raise ValueError("final_map_threshold_grid_size must be at least 2")
            map_threshold_grid = np.linspace(0.0, 1.0, final_map_threshold_grid_size)
            print("\nTuning the matched-GP analytic-probability cutoff C...")
            main_text_threshold_tuning["unconstrained_reference"] = tune_thresholds_for_selected_candidate(
                row=main_text_uncon_row,
                pairs=validation_pairs,
                x_target=x_target,
                threshold=threshold,
                hard_set_cutoff=hard_set_cutoff,
                n_draws_per_pair=0,
                seed=validation_seed + 300001,
                map_threshold_grid=map_threshold_grid,
                path_threshold_grid=np.empty(0, dtype=float),
                n_release_paths=1,
            )
            uncon_hard_map_cutoff = float(main_text_threshold_tuning["unconstrained_reference"]["hard_map_threshold"])
            print(f"  Selected C={uncon_hard_map_cutoff:.4g}.")

        if tune_one_path_threshold:
            if validation_pairs is None:
                raise RuntimeError("internal error: missing validation pairs")
            if one_path_threshold_grid_size < 2:
                raise ValueError("one_path_threshold_grid_size must be at least 2")
            if one_path_threshold_radius <= 0.0:
                raise ValueError("one_path_threshold_radius must be positive")
            path_value_grid = np.linspace(
                threshold - one_path_threshold_radius,
                threshold + one_path_threshold_radius,
                one_path_threshold_grid_size,
            )
            print(
                "\nTuning a sample-path value threshold c for each "
                "candidate in the constrained shortlist..."
            )
            top3_distribution_private_df = top3_distribution_private_df.copy()
            top3_distribution_private_df["validation_one_path_threshold_c"] = np.nan
            top3_distribution_private_df["validation_one_path_iou_mean"] = np.nan
            top3_distribution_private_df["validation_path_threshold_at_boundary"] = False
            candidate_tunings: list[dict] = []
            search_pair_path_evaluations: list[pd.DataFrame] = []
            # Use common random numbers to reduce noise in paired IoU estimates.
            path_validation_seed = int(validation_seed + 500001)
            for idx, candidate_row in top3_distribution_private_df.iterrows():
                tuning = tune_one_path_value_threshold_for_candidate(
                    row=candidate_row,
                    pairs=validation_pairs,
                    x_target=x_target,
                    true_excursion_threshold=threshold,
                    n_draws_per_pair=n_single_path_iou_draws,
                    seed=path_validation_seed,
                    path_value_threshold_grid=path_value_grid,
                )
                candidate_tunings.append(tuning)
                top3_distribution_private_df.at[
                    idx, "validation_one_path_threshold_c"
                ] = float(tuning["path_value_threshold_c"])
                top3_distribution_private_df.at[
                    idx, "validation_one_path_iou_mean"
                ] = float(tuning["path_value_mean_iou"])
                top3_distribution_private_df.at[
                    idx, "validation_path_threshold_at_boundary"
                ] = bool(tuning["selected_at_grid_boundary"])
                search_eval = estimate_single_path_iou_for_distribution_rows_pairs(
                    rows=pd.DataFrame([candidate_row]),
                    pairs=tuning_pairs,
                    x_target=x_target,
                    threshold=float(tuning["path_value_threshold_c"]),
                    n_draws_per_pair=n_single_path_iou_draws,
                    seed=seed + single_path_iou_seed_offset,
                    n_release_paths=1,
                )
                search_pair_path_evaluations.append(search_eval)

            search_path_source = pd.concat(
                search_pair_path_evaluations, ignore_index=True
            )
            top3_distribution_private_df = _copy_single_path_estimates(
                top3_distribution_private_df, search_path_source
            )
            for tuning in candidate_tunings:
                mask = (
                    np.isclose(
                        top3_distribution_private_df["ell_model"].astype(float),
                        float(tuning["ell_model"]),
                    )
                    & np.isclose(
                        top3_distribution_private_df["r"].astype(float),
                        float(tuning["r"]),
                    )
                    & np.isclose(
                        top3_distribution_private_df["sigma"].astype(float),
                        float(tuning["sigma"]),
                    )
                )
                if np.any(mask):
                    tuning["search_pair_one_path_iou_mean"] = float(
                        top3_distribution_private_df.loc[
                            mask, "single_path_iou_mean"
                        ].iloc[0]
                    )

            main_text_threshold_tuning["private_candidates"] = candidate_tunings
            main_text_threshold_tuning["path_validation_seed"] = path_validation_seed
            main_text_priv_row = top3_distribution_private_df.iloc[0]
            priv_path_threshold = float(
                main_text_priv_row["validation_one_path_threshold_c"]
            )
            selected_private_tuning = candidate_tunings[0]
            main_text_threshold_tuning["private_reference"] = selected_private_tuning
            print(
                f"  Constrained reference epsilon={float(main_text_priv_row['epsilon']):.4g} "
                f"with validation-tuned c={priv_path_threshold:.4g}. "
                f"Search mean IoU={float(main_text_priv_row['single_path_iou_mean']):.4f}, "
                f"validation mean IoU="
                f"{float(main_text_priv_row['validation_one_path_iou_mean']):.4f}."
            )
            if bool(selected_private_tuning["selected_at_grid_boundary"]):
                print(
                    "  WARNING: selected c lies on the search-grid boundary; "
                    "increase --one-path-threshold-radius and rerun."
                )
        else:
            main_text_threshold_tuning["private_reference"] = {
                "path_value_threshold_c": float(threshold),
                "scientific_threshold_t": float(threshold),
                "selection": "fixed_c_equals_t",
            }

        print(f"\nSampling {n_eval} held-out (f_*, D) pairs for final evaluation...")
        evaluation_pairs, evaluation_pair_summary = sample_prior_average_pairs(
            n_pairs=n_eval,
            seed=np.random.SeedSequence(seed, spawn_key=(2,)),
            **pair_sampling_args,
        )
        _center_pairs(evaluation_pairs)
        print("Computing pair-level median[IQR] diagnostics on the held-out pairs...")
        main_text_uncon_diag = evaluate_candidate_pairwise_for_main_table(
            row=main_text_uncon_row,
            pairs=evaluation_pairs,
            x_target=x_target,
            threshold=threshold,
            hard_set_cutoff=hard_set_cutoff,
            n_draws_per_pair=n_single_path_iou_draws,
            seed=seed + single_path_iou_seed_offset + 700001,
            hard_map_cutoff_override=uncon_hard_map_cutoff,
            path_threshold_override=threshold,
            n_release_paths=epsilon_L,
        )
        main_text_priv_diag = evaluate_candidate_pairwise_for_main_table(
            row=main_text_priv_row,
            pairs=evaluation_pairs,
            x_target=x_target,
            threshold=threshold,
            hard_set_cutoff=hard_set_cutoff,
            n_draws_per_pair=n_single_path_iou_draws,
            seed=seed + single_path_iou_seed_offset + 900001,
            hard_map_cutoff_override=priv_hard_map_cutoff,
            path_threshold_override=priv_path_threshold,
            n_release_paths=epsilon_L,
        )
        main_text_table_df, main_text_table_summaries = build_main_text_median_iqr_table(
            main_text_uncon_row,
            main_text_priv_row,
            main_text_uncon_diag,
            main_text_priv_diag,
            nsr=nsr,
            epsilon_threshold=epsilon_threshold,
            one_path_threshold_c=priv_path_threshold,
            one_path_threshold_tuned=tune_one_path_threshold,
        )
        main_text_pairwise_df = build_paper_pairwise_frame(
            pairs=evaluation_pairs,
            uncon_diag=main_text_uncon_diag,
            priv_diag=main_text_priv_diag,
        )

        table_csv_path = out_prefix.with_name(out_prefix.name + "_paper_table_column.csv")
        pairwise_csv_path = out_prefix.with_name(out_prefix.name + "_paper_table_pairwise.csv")
        search_csv_path = out_prefix.with_name(out_prefix.name + "_search_candidates.csv")
        main_text_table_df.to_csv(table_csv_path, index=False)
        main_text_pairwise_df.to_csv(pairwise_csv_path, index=False)
        evaluated_candidates.to_csv(search_csv_path, index=False)
        print(f"Saved paper table column to: {table_csv_path}")
        print(f"Saved pair-level table inputs to: {pairwise_csv_path}")
        print(f"Saved scored candidate summaries to: {search_csv_path}")

    distribution_objective = "expected_grid_average_marginal_gaussian_predictive_nll_over_pairs"
    selection_protocol = (
        "Matched GP benchmark uses generating hyperparameters and the same privately centred, clipped responses as the constrained GP. "
        f"The private branch selects three candidates across mean-NLL groups rounded to {_NLL_TIE_DECIMALS} decimal places. "
        "For the constrained branch, first filter to epsilon strictly below "
        "the budget, then rank within each NLL group by decreasing epsilon. "
        "Use the first finalist from each branch for the table."
    )
    best_path = out_prefix.with_name(out_prefix.name + "_best.json")
    with open(best_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "experiment_type": "prior_average_over_independent_fstar_D_pairs_private_centering",
                "distribution_objective": distribution_objective,
                "predictive_nll_target": "unclipped_noisy_test_responses",
                "predictive_variance": "sigma^2 * (k_D(x,x) + r^2)",
                "selection_protocol": selection_protocol,
                "pair_pool_summary": pair_summary,
                "validation_pair_pool_summary": validation_pair_summary,
                "evaluation_pair_pool_summary": evaluation_pair_summary,
                "response_generation": response_generation,
                "private_centering": dict(_NORM),
                "target_sampling_method": "joint_ou_target_grid_and_training_points_per_pair",
                "target_training_values": "joint_ou_no_interpolation",
                "target_rejection_sampling": bool(target_reject),
                "target_rejection_volume_min": target_reject_volume_min if target_reject else None,
                "target_rejection_volume_max": target_reject_volume_max if target_reject else None,
                "target_rejection_max_components": target_reject_max_components if target_reject else None,
                "target_rejection_min_component_width": target_reject_min_component_width if target_reject else None,
                "target_rejection_min_mean_component_width": target_reject_min_mean_component_width if target_reject else None,
                "target_rejection_max_attempts": target_reject_max_attempts if target_reject else None,
                "epsilon_threshold": epsilon_threshold,
                "epsilon_delta": epsilon_delta,
                "epsilon_L": epsilon_L,
                "dp_model": "exp_1d",
                "dp_response_bound_M_Y": M_Y,
                "dp_accountant_version": _REQUIRED_DP_ACCOUNTANT_VERSION,
                "dp_unit_diagonal_mean_refinement": True,
                "private_refine_rounds": private_refine_rounds,
                "n_single_path_iou_draws": n_single_path_iou_draws,
                "release_L": int(epsilon_L),
                "release_repetitions_per_pair": int(n_single_path_iou_draws),
                "single_path_iou_seed_offset": single_path_iou_seed_offset,
                "main_text_selected_unconstrained_reference": (
                    None if main_text_uncon_row is None else main_text_uncon_row.to_dict()
                ),
                "main_text_selected_private_reference": (
                    None if main_text_priv_row is None else main_text_priv_row.to_dict()
                ),
                "main_text_median_iqr_table": main_text_table_df.to_dict(orient="records"),
                "main_text_median_iqr_summaries": main_text_table_summaries,
                "main_text_threshold_tuning": main_text_threshold_tuning,
                "main_text_pairwise_diagnostics": {
                    "unconstrained_reference": None if main_text_uncon_diag is None else {
                        "hyperparameters": main_text_uncon_diag["hyperparameters"],
                        "summary": main_text_uncon_diag["summary"],
                    },
                    "private_reference": None if main_text_priv_diag is None else {
                        "hyperparameters": main_text_priv_diag["hyperparameters"],
                        "summary": main_text_priv_diag["summary"],
                    },
                },
                "top_coarse_distribution_by_nll": top3_distribution_df.to_dict(orient="records"),
                "top_coarse_distribution_by_nll_eps_feasible": top_coarse_distribution_private.to_dict(orient="records"),
                "top3_refined_distribution_by_nll": top3_distribution_df.to_dict(orient="records"),
                "top3_refined_distribution_by_nll_eps_feasible": top3_distribution_private_df.to_dict(orient="records"),
            },
            f,
            indent=2,
        )
    print(f"Saved prior-average best settings to: {best_path}")

    top3_npy_path = out_prefix.with_name(out_prefix.name + "_top3_choices.npy")
    np.save(
        top3_npy_path,
        {
            "experiment_type": "prior_average_over_independent_fstar_D_pairs_private_centering",
            "distribution_objective": distribution_objective,
            "selection_protocol": selection_protocol,
            "response_generation": response_generation,
            "evaluation_pair_pool_summary": evaluation_pair_summary,
            "epsilon_threshold": epsilon_threshold,
            "epsilon_delta": epsilon_delta,
            "epsilon_L": epsilon_L,
            "dp_model": "exp_1d",
            "dp_response_bound_M_Y": M_Y,
            "dp_accountant_version": _REQUIRED_DP_ACCOUNTANT_VERSION,
            "dp_unit_diagonal_mean_refinement": True,
            "private_refine_rounds": private_refine_rounds,
            "n_single_path_iou_draws": n_single_path_iou_draws,
            "release_L": int(epsilon_L),
            "release_repetitions_per_pair": int(n_single_path_iou_draws),
            "single_path_iou_seed_offset": single_path_iou_seed_offset,
            "main_text_median_iqr_table": main_text_table_df.to_records(index=False),
            "main_text_median_iqr_summaries": main_text_table_summaries,
            "main_text_threshold_tuning": main_text_threshold_tuning,
            "top_coarse_distribution_by_nll": top3_distribution_df.to_records(index=False),
            "top_coarse_distribution_by_nll_eps_feasible": top_coarse_distribution_private.to_records(index=False),
            "top3_refined_distribution_by_nll": top3_distribution_df.to_records(index=False),
            "top3_refined_distribution_by_nll_eps_feasible": top3_distribution_private_df.to_records(index=False),
        },
        allow_pickle=True,
    )
    print(f"Saved prior-average top-3 choices to: {top3_npy_path}")

    print("\nFixed matched-GP benchmark (no unconstrained search):")
    for i, row in enumerate(top3_distribution_df.to_dict(orient="records"), start=1):
        print(
            f"  {i}. ell={row['ell_model']:g}, r={row['r']:g}, "
            f"d_eff={row['effective_dim_mean']:.2f}, sigma={row['sigma']:g}, "
            f"NLL={row['nll_post_mean']:.{_NLL_TIE_DECIMALS}f}, eps={row['epsilon']:.3g}, "
            f"hard_IoU={row['posterior_hard_iou_mean']:.4f}, "
            f"release_IoU={row.get('release_iou_mean', row.get('single_path_iou_mean', float('nan'))):.4f}, "
            f"volume_MAE={row['volume_abs_err_mean']:.4f}"
        )

    print(
        "\nConstrained shortlist by rounded NLL, then decreasing epsilon "
        f"(epsilon<{epsilon_threshold:g})"
    )
    for i, row in enumerate(top3_distribution_private_df.to_dict(orient="records"), start=1):
        print(
            f"  {i}. ell={row['ell_model']:g}, r={row['r']:g}, "
            f"d_eff={row['effective_dim_mean']:.2f}, sigma={row['sigma']:g}, "
            f"NLL={row['nll_post_mean']:.{_NLL_TIE_DECIMALS}f}, eps={row['epsilon']:.3g}, "
            f"hard_IoU={row['posterior_hard_iou_mean']:.4f}, "
            f"release_IoU={row.get('release_iou_mean', row.get('single_path_iou_mean', float('nan'))):.4f}, "
            f"volume_MAE={row['volume_abs_err_mean']:.4f}"
        )

    if main_text_uncon_row is not None and main_text_priv_row is not None:
        print("\nSelected rows for main-text median[IQR] table:")
        print(
            "  Matched GP reference: "
            f"ell={float(main_text_uncon_row['ell_model']):g}, "
            f"r={float(main_text_uncon_row['r']):g}, "
            f"sigma={float(main_text_uncon_row['sigma']):g}, "
            f"eps={float(main_text_uncon_row['epsilon']):.4g}"
        )
        print(
            "  Private reference: "
            f"ell={float(main_text_priv_row['ell_model']):g}, "
            f"r={float(main_text_priv_row['r']):g}, "
            f"sigma={float(main_text_priv_row['sigma']):g}, "
            f"eps={float(main_text_priv_row['epsilon']):.4g}"
        )
        if main_text_threshold_tuning.get("enabled"):
            info = main_text_threshold_tuning.get("unconstrained_reference")
            print("\nValidation-selected post-processing cutoffs:")
            if info is not None:
                print(
                    f"  analytic unconstrained cutoff C={info['hard_map_threshold']:.6g} "
                    f"(C=0.5 validation IoU={info['hard_map_default_grid_mean_iou']:.4f}, "
                    f"selected-C validation IoU={info['hard_map_mean_iou']:.4f})"
                )
            private_threshold_info = main_text_threshold_tuning.get("private_reference")
            if main_text_threshold_tuning.get("one_path_value_threshold_enabled"):
                print(
                    f"  one-path path-value cutoff c="
                    f"{float(private_threshold_info['path_value_threshold_c']):.6g} "
                    f"(true-set threshold t={threshold:g}, validation mean IoU="
                    f"{float(private_threshold_info['path_value_mean_iou']):.4f})"
                )
            else:
                print(f"  one-path release: fixed path-value cutoff c=t={threshold:g}")

        print("\nHeld-out evaluation median [IQR] table:")
        print(main_text_table_df.to_string(index=False))

    return coarse_distribution_df, refined_distribution_df, x_target, tuning_pairs


# ----------------------------
# CLI
# ----------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Prior-average coarse-to-refined posterior predictive NLL search "
            "over independent (f_*, D) pairs, followed by held-out evaluation "
            "of the selected settings."
        )
    )
    parser.add_argument("--n-train", type=int, default=100)
    parser.add_argument("--n-target-grid", type=int, default=800)
    parser.add_argument("--ell-true", type=float, default=1.0)
    #parser.add_argument("--ell-model", type=str, nargs="+", default=["0.1,0.15,0.2,0.25,0.35,0.5,0.7,0.8"])
    parser.add_argument("--ell-model", type=str, nargs="+", default=["0.35,0.5,0.7,0.8,1."])
    parser.add_argument("--r-values", type=str, nargs="+", default=["0.5,1,2,3,4,5"])
    parser.add_argument(
        "--sigma-values", type=str, nargs="+", default=["0.1,0.3,0.5,0.7,1"],
        help="positive posterior scales for predictive NLL. Zero values are skipped",
    )
    parser.add_argument(
        "--n-pairs",
        type=int,
        default=None,
        help="number of independent (f_*, D) pairs used for hyperparameter search",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=1000,
        help="backwards-compatible alias for --n-pairs when --n-pairs is not supplied",
    )
    parser.add_argument(
        "--n-eval-pairs",
        type=int,
        default=None,
        help="number of held-out evaluation pairs, defaulting to --n-pairs",
    )
    parser.add_argument(
        "--n-posterior-draws",
        type=int,
        default=None,
        help=(
            "backwards-compatible alias for --n-single-path-iou-draws when the "
            "latter is not supplied; finite-L grid-search metrics are not computed"
        ),
    )
    parser.add_argument(
        "--n-single-path-iou-draws",
        type=int,
        default=None,
        help=(
            "number of Monte Carlo repetitions per stored pair for estimating "
            "the final one-path release IoU. Defaults to --n-posterior-draws "
            "if supplied, else 50 as in the paper table"
        ),
    )
    parser.add_argument(
        "--single-path-iou-seed-offset",
        type=int,
        default=100000,
        help="seed offset for post-hoc one-path IoU Monte Carlo draws",
    )
    parser.add_argument(
        "--nsr",
        type=float,
        default=1.0,
        help="amplitude noise-to-signal ratio sigma_xi / sigma_gen (default 1)",
    )
    parser.add_argument(
        "--M-Y",
        type=float,
        default=1.0,
        help="privacy accountant response bound, which must be at least 1",
    )
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--top-k-coarse", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-prefix", type=str, default="exp_excursion_set_nll_iou_prioravg")
    parser.add_argument(
        "--hard-set-cutoff",
        type=float,
        default=0.5,
        help="cutoff for hard set diagnostics from posterior probabilities",
    )
    parser.add_argument(
        "--epsilon-threshold",
        type=float,
        default=10.0,
        help="privacy threshold used for epsilon-feasible NLL refinement",
    )
    parser.add_argument(
        "--epsilon-delta",
        type=float,
        default=0.001,
        help="delta used in the DP epsilon calculation",
    )
    parser.add_argument(
        "--epsilon-L",
        type=int,
        default=1,
        help=(
            "number of released posterior paths; this table requires L=1. "
            "The 50 Monte Carlo repetitions are utility estimation only"
        ),
    )
    parser.add_argument(
        "--private-refine-rounds",
        type=int,
        default=3,
        help="number of distribution-refinement rounds for the epsilon-feasible NLL branch",
    )
    parser.add_argument(
        "--target-reject",
        action="store_true",
        default = True,
        help="rejection-sample f_* until it satisfies resolvability constraints",
    )
    parser.add_argument(
        "--target-reject-volume-min",
        type=float,
        default=0.1,
        help="minimum accepted excursion volume when --target-reject is enabled",
    )
    parser.add_argument(
        "--target-reject-volume-max",
        type=float,
        default=0.9,
        help="maximum accepted excursion volume when --target-reject is enabled",
    )
    parser.add_argument(
        "--target-reject-max-components",
        type=int,
        default=13,
        help="maximum accepted number of excursion components when --target-reject is enabled",
    )
    parser.add_argument(
        "--target-reject-min-component-width",
        type=float,
        default=0.0,
        help="minimum accepted positive component width when --target-reject is enabled",
    )
    parser.add_argument(
        "--target-reject-min-mean-component-width",
        type=float,
        default=0.05,
        help="minimum accepted average positive component width when --target-reject is enabled",
    )
    parser.add_argument(
        "--target-reject-max-attempts",
        type=int,
        default=10000,
        help="maximum number of target rejection-sampling attempts",
    )
    parser.add_argument(
        "--tune-final-thresholds",
        dest="tune_final_thresholds",
        action="store_true",
        default=True,
        help=(
            "tune the analytic-probability cutoff C on a separate validation "
            "sample (enabled by default)"
        ),
    )
    parser.add_argument(
        "--no-tune-final-thresholds",
        dest="tune_final_thresholds",
        action="store_false",
        help="use --hard-set-cutoff directly instead of separate validation (not caption-exact)",
    )
    parser.add_argument(
        "--n-validation-pairs",
        type=int,
        default=None,
        help="size of the separate cutoff-validation sample; default is --n-pairs",
    )
    parser.add_argument(
        "--validation-seed-offset",
        type=int,
        default=10000000,
        help="seed offset for the independent cutoff-validation sample",
    )
    parser.add_argument(
        "--final-map-threshold-grid-size",
        type=int,
        default=101,
        help="number of grid points in [0,1] for tuning final hard-map probability cutoffs",
    )
    parser.add_argument(
        "--tune-one-path-threshold",
        action="store_true",
        help=(
            "on the separate validation sample, tune the path-value cutoff c "
            "in {x: f_D^(1)(x) >= c}; by default c equals --threshold"
        ),
    )
    parser.add_argument(
        "--one-path-threshold-radius",
        type=float,
        default=0.5,
        help=(
            "when --tune-one-path-threshold is used, search c over "
            "[t-radius,t+radius]"
        ),
    )
    parser.add_argument(
        "--one-path-threshold-grid-size",
        type=int,
        default=101,
        help="number of c values in the validation search grid",
    )
    parser.add_argument("--no-normalise", action="store_true", help="disable private centering")
    parser.add_argument("--norm-aux-bound", type=float, default=1.0,
                        help="public clipping bound for the auxiliary mean")
    parser.add_argument("--norm-max-increase", type=float, default=0.5,
                        help="maximum epsilon increase due to private centering")
    parser.add_argument("--norm-epsilon-1", type=float, default=None,
                        help="fixed Laplace mean epsilon; default optimised at public reference")
    args = parser.parse_args()
    if args.norm_aux_bound <= 0 or not np.isfinite(args.norm_aux_bound):
        parser.error("--norm-aux-bound must be positive and finite")
    if args.norm_max_increase <= 0 or not np.isfinite(args.norm_max_increase):
        parser.error("--norm-max-increase must be positive and finite")
    if args.norm_epsilon_1 is not None and (args.norm_epsilon_1 <= 0 or not np.isfinite(args.norm_epsilon_1)):
        parser.error("--norm-epsilon-1 must be positive and finite")
    _NORM.update(enabled=not args.no_normalise, aux_bound=args.norm_aux_bound,
                 max_increase=args.norm_max_increase, epsilon_1=args.norm_epsilon_1)

    n_pairs = args.n_pairs if args.n_pairs is not None else args.n_trials

    if args.n_single_path_iou_draws is None:
        n_single_path_iou_draws = args.n_posterior_draws if args.n_posterior_draws is not None else 50
    else:
        n_single_path_iou_draws = args.n_single_path_iou_draws

    ell_values = parse_float_list(args.ell_model)
    r_values = parse_float_list(args.r_values)
    sigma_values = parse_float_list(args.sigma_values)
    out_prefix = make_tagged_out_prefix(Path(args.out_prefix), args.seed, args.nsr, create_dir=False)
    print(f"Outputs will use prefix: {out_prefix}")

    if n_pairs <= 0:
        raise ValueError("n_pairs must be positive")
    if args.n_validation_pairs is not None and args.n_validation_pairs <= 0:
        raise ValueError("n_validation_pairs must be positive")
    if any(not np.isfinite(e) or e <= 0 for e in ell_values):
        raise ValueError("all ell_model values must be finite and positive")
    if any(not np.isfinite(r) or r <= 0 for r in r_values):
        raise ValueError("all r values must be finite and positive")
    if args.epsilon_threshold <= 0:
        raise ValueError("epsilon_threshold must be positive")
    if args.epsilon_delta <= 0 or args.epsilon_delta >= 1:
        raise ValueError("epsilon_delta must lie in (0, 1)")
    if args.epsilon_L != 1:
        raise ValueError(
            "This paper-table script reports a one-path release, so --epsilon-L "
            "must equal 1. The Monte Carlo value --n-posterior-draws does not "
            "compose privacy."
        )
    if args.private_refine_rounds < 1:
        raise ValueError("private_refine_rounds must be at least 1")
    if n_single_path_iou_draws <= 0:
        raise ValueError("n_single_path_iou_draws must be positive")
    if args.target_reject_volume_min < 0 or args.target_reject_volume_max > 1:
        raise ValueError("target reject volume bounds must lie in [0, 1]")
    if args.target_reject_volume_min > args.target_reject_volume_max:
        raise ValueError("target reject volume min must be <= volume max")
    if args.target_reject_max_components is not None and args.target_reject_max_components < 0:
        raise ValueError("target reject max components must be non-negative")
    if args.target_reject_min_component_width < 0:
        raise ValueError("target reject min component width must be non-negative")
    if args.target_reject_min_mean_component_width < 0:
        raise ValueError("target reject min mean component width must be non-negative")
    if args.target_reject_max_attempts <= 0:
        raise ValueError("target reject max attempts must be positive")
    if args.final_map_threshold_grid_size < 2:
        raise ValueError("final_map_threshold_grid_size must be at least 2")
    if args.one_path_threshold_grid_size < 2:
        raise ValueError("one_path_threshold_grid_size must be at least 2")
    if args.one_path_threshold_radius <= 0:
        raise ValueError("one_path_threshold_radius must be positive")
    _require_tight_dp_utils()

    if args.tune_one_path_threshold:
        print(
            "One-path post-processing: tune the sampled-function cutoff c on "
            "the separate validation pairs, then report on the held-out evaluation pairs."
        )
    else:
        print("One-path post-processing: fixed c=t (default).")

    run_prior_average_grid_search(
        n_pairs=n_pairs,
        n_train=args.n_train,
        n_target_grid=args.n_target_grid,
        ell_true=args.ell_true,
        ell_values=ell_values,
        r_values=r_values,
        sigma_values=sigma_values,
        nsr=args.nsr,
        threshold=args.threshold,
        seed=args.seed,
        out_prefix=out_prefix,
        top_k=args.top_k_coarse,
        hard_set_cutoff=args.hard_set_cutoff,
        epsilon_threshold=args.epsilon_threshold,
        epsilon_delta=args.epsilon_delta,
        epsilon_L=args.epsilon_L,
        M_Y=args.M_Y,
        private_refine_rounds=args.private_refine_rounds,
        target_reject=args.target_reject,
        target_reject_volume_min=args.target_reject_volume_min,
        target_reject_volume_max=args.target_reject_volume_max,
        target_reject_max_components=args.target_reject_max_components,
        target_reject_min_component_width=args.target_reject_min_component_width,
        target_reject_min_mean_component_width=args.target_reject_min_mean_component_width,
        target_reject_max_attempts=args.target_reject_max_attempts,
        n_single_path_iou_draws=n_single_path_iou_draws,
        single_path_iou_seed_offset=args.single_path_iou_seed_offset,
        n_validation_pairs=args.n_validation_pairs,
        validation_seed_offset=args.validation_seed_offset,
        tune_final_thresholds=args.tune_final_thresholds,
        final_map_threshold_grid_size=args.final_map_threshold_grid_size,
        tune_one_path_threshold=args.tune_one_path_threshold,
        one_path_threshold_radius=args.one_path_threshold_radius,
        one_path_threshold_grid_size=args.one_path_threshold_grid_size,
        n_eval_pairs=args.n_eval_pairs,
    )


if __name__ == "__main__":
    main()
