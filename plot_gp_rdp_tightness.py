#!/usr/bin/env python3
"""Compute and plot RDP and DP tightness for GP kernels.

Requires NumPy, SciPy, Matplotlib, and the updated dp_utils.py.

    python plot_gp_rdp_tightness.py --dimension 3
    python plot_gp_rdp_tightness.py --dimension 3 --kernel squared-exponential
    python plot_gp_rdp_tightness.py --dimension 2 --kernel squared-exponential --rkhs-norm 1
    python plot_gp_rdp_tightness.py --dimension 2 --kernel signed_example
    python plot_gp_rdp_tightness.py --dimension 2 --kernel squared-exponential-cosine
    python plot_gp_rdp_tightness.py --dimension 2 --kernel squared-exponential-cosine-nonstationary

The PDF contains both panels at a combined width of 3.25 inches by default.
The left panel uses r = sigma = 1 and searches over all coordinates of every
covariate on the unit cube. The right panel refines those witnesses for each
r and sigma. The cosine kernels use this same search. The stationary kernel
uses a period of one in the first coordinate, and the nonstationary kernel
uses a period of one in its square.

The signed_example kernel uses the analytic two-cluster construction on R^2
and its zero-spacing limit, which matches the leading mean leakage near the
order cutoff. Both panels compare a fixed collection of cluster spacings
at every order, including small spacings and the zero-spacing limit. The
default RDP orders for this kernel extend to beta=0.9999. For every kernel,
the DP denominator bounds the optimized RDP-to-DP conversion from below over
the same exact order range as the analytic upper bound.

Both panels use the shared accountant's minimum over the same-order and
across-order mean bounds, including the scalar sensitivity refinement for
general bounded responses and the specialised 1D exponential bound.
With --rkhs-norm, both upper and lower bounds use labels from a common
function in the RKHS ball of the specified radius. The default PDF and
CSV names reflect the kernel and the response model.
"""

import argparse
import csv
import itertools
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, NullLocator
from scipy.linalg import eigvalsh
from numpy.polynomial.legendre import leggauss
from scipy.optimize import approx_fprime, differential_evolution, minimize
from scipy.special import jv
from scipy.spatial.distance import cdist

import dp_utils
'''
REQUIRED_ACCOUNTANT_VERSION = "tight-rdp-2026-11-spectral"
if (
    getattr(dp_utils, "ACCOUNTANT_VERSION", None) != REQUIRED_ACCOUNTANT_VERSION
    or not hasattr(dp_utils, "rdp_bound_components")
    or not hasattr(dp_utils, "delta_n_unit_diagonal_scalar")
    or not hasattr(dp_utils, "unit_diagonal_mean_transfer_bound")
):
    raise ImportError(
        "Place the updated dp_utils.py with the across-order mean bound beside this script."
    )
'''
SIZE = 10
CORE_SIZE = SIZE - 1
DEFAULT_DIMENSION = 3
DEFAULT_KERNEL = "exponential"
COSINE_KERNEL = "squared-exponential-cosine"
NONSTATIONARY_COSINE_KERNEL = "squared-exponential-cosine-nonstationary"
COSINE_KERNELS = (COSINE_KERNEL, NONSTATIONARY_COSINE_KERNEL)
KERNELS = (DEFAULT_KERNEL, "squared-exponential", "signed_example", *COSINE_KERNELS)
# Gauss-Legendre quadrature for the stationary signed kernel.
_SIGNED_NODES, _SIGNED_WEIGHTS = leggauss(96)
_SIGNED_THETA = np.pi * _SIGNED_NODES
_SIGNED_WEIGHTS = _SIGNED_WEIGHTS / 2.0
RESPONSE_BOUND = 1.0
LOCATION_SEARCH_SEEDS = (881, 4821, 42, 4894, 277)
LOCATION_SEARCH_MAXITER = 190
LOCAL_SEARCH_MAXITER = 250
LENGTHSCALE = 0.25
RIDGE_SQUARED = 1
SCALE = 1
KERNEL_NAME = DEFAULT_KERNEL
RKHS_NORM = None
IDENTITY_TWO = np.eye(2)
IDENTITY_CORE = np.eye(CORE_SIZE)

DELTA = 1e-3
DEFAULT_BETAS = (0.10, 0.25, 0.40, 0.55, 0.70, 0.80, 0.90, 0.95, 0.99)
SIGNED_BETAS = tuple(sorted({*DEFAULT_BETAS, 0.96, 0.97, 0.98, 0.995, 0.999, 0.9999}))
DEFAULT_RIDGES = (1.0, 2.0, 4.0)
DEFAULT_SCALES = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
DEFAULT_FIGSIZE = (3.25, 2.55)
COLORS = ("#252525", "#0072B2", "#C44E00", "#007C5C", "#8750A0")
CSV_FIELDS = (
    "panel", "term", "r", "sigma", "beta", "alpha", "delta", "ratio",
    "upper_bound", "lower_bound", "alpha_max", "alpha_upper", "alpha_lower",
    "n", "lengthscale", "response_bound", "response_model", "rkhs_norm",
    "dimension", "kappa", "variance_bound", "sensitivity_bound", "sensitivity_source",
    "sensitivity_coupled", "sensitivity_operator", "sensitivity_spectral",
    "sensitivity_unit_diagonal_scalar",
    "accountant_version", "kernel",
)


def kernel(left, right):
    if KERNEL_NAME == "signed_example":
        # k(h) = (2*pi)^-1 integral_-pi^pi cos(h1*t + h2*sin(t)) dt.
        # Stationary, unit-diagonal, positive semidefinite; can change sign.
        left = np.atleast_2d(np.asarray(left, dtype=float))
        right = np.atleast_2d(np.asarray(right, dtype=float))
        if left.shape[1] != 2 or right.shape[1] != 2:
            raise ValueError("signed_example requires two-dimensional inputs")
        diff = left[:, None, :] - right[None, :, :]
        horizontal = diff[..., 0]
        # All horizontal differences in the analytic construction are integers.
        if np.all(horizontal == np.rint(horizontal)):
            return jv(-horizontal, diff[..., 1])
        phase = (horizontal[..., None] * _SIGNED_THETA
                 + diff[..., 1, None] * np.sin(_SIGNED_THETA))
        return np.cos(phase) @ _SIGNED_WEIGHTS
    if KERNEL_NAME in ("squared-exponential", *COSINE_KERNELS):
        squared_distances = cdist(left, right, metric="sqeuclidean")
        values = np.exp(-squared_distances / (2 * LENGTHSCALE**2))
        if KERNEL_NAME in COSINE_KERNELS:
            left_axis = np.asarray(left, dtype=float)[:, 0]
            right_axis = np.asarray(right, dtype=float)[:, 0]
            if KERNEL_NAME == NONSTATIONARY_COSINE_KERNEL:
                left_axis = left_axis**2
                right_axis = right_axis**2
            lags = np.subtract.outer(left_axis, right_axis)
            values *= np.cos(2 * np.pi * lags)
        return values
    return np.exp(-cdist(left, right, metric="euclidean") / LENGTHSCALE)


def common_core(locations):
    """Compute the whitened covariances and the factor for the mean difference.

    The first two locations are the ordered replacement inputs. The rest
    form the common core. Covariances here exclude the factor SCALE**2.
    """
    points = np.asarray(locations).reshape(SIZE + 1, -1)
    gram = kernel(points, points)
    cross = gram[:2, 2:]
    coefficients = np.linalg.solve(
        gram[2:, 2:] + RIDGE_SQUARED * IDENTITY_CORE, cross.T
    ).T
    covariance = gram[:2, :2] - coefficients @ cross.T
    covariance = 0.5 * (covariance + covariance.T)
    variances = np.diag(covariance)

    # Whiten using the common-core covariance. If the two inputs coincide,
    # the null coordinate is identical under both laws and cancels.
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    columns = np.sqrt(np.maximum(eigenvalues, 0))[:, None] * eigenvectors.T
    denominators = RIDGE_SQUARED + variances
    shifts = columns / denominators[None, :]
    left = IDENTITY_TWO - np.outer(shifts[:, 0], columns[:, 0])
    right = IDENTITY_TWO - np.outer(shifts[:, 1], columns[:, 1])

    # Whitened mean difference as a linear map of (y_core, y, y_prime).
    mean_map = np.column_stack((
        -np.outer(shifts[:, 0], coefficients[0])
        + np.outer(shifts[:, 1], coefficients[1]),
        shifts[:, 0],
        -shifts[:, 1],
    ))
    if RKHS_NORM is not None:
        # Labels from the unit RKHS ball form the image of the Euclidean
        # unit ball under a square root of the prior Gram matrix.
        gram_order = np.column_stack((mean_map[:, -2:], mean_map[:, :-2]))
        mean_gram = gram_order @ gram @ gram_order.T
        values, directions = np.linalg.eigh(0.5 * (mean_gram + mean_gram.T))
        mean_map = directions * np.sqrt(np.maximum(values, 0.0))
    return left, right, mean_map


def signed_example_pair(beta):
    """Return the signed witness locations and factors, with zero spacing at beta=1."""
    cluster_size = CORE_SIZE // 2
    if cluster_size == 0:
        raise ValueError("signed_example requires at least two shared observations")
    at_origin = CORE_SIZE - 2 * cluster_size
    s = RIDGE_SQUARED
    target_eigenvalue = (
        2 * math.sqrt(s * (1 + s) * (s * (1 - beta)) * (1 + s + beta * s))
        / (1 + 2 * s)
    )
    spacing = math.sqrt(target_eigenvalue / cluster_size)
    locations = np.array(
        [(-1.0, 0.0), (1.0, 0.0)]
        + [(0.0, spacing)] * cluster_size
        + [(0.0, -spacing)] * cluster_size
        + [(0.0, 0.0)] * at_origin
    )
    left, right, mean_map = common_core(locations)
    if RKHS_NORM is None:
        # The mean-map columns are ordered as the shared labels, y, y_prime.
        responses = np.array(
            [1.0] * cluster_size + [-1.0] * cluster_size
            + [0.0] * at_origin + [1.0, -1.0]
        )
        # One column represents the fixed mean shift up to its overall sign.
        mean_map = mean_map @ responses[:, None]
    return locations, (left, right, mean_map)


def signed_example_witnesses(betas):
    """Use a fixed set of spacings, including finer candidates near zero."""
    # These are spacing parameters. At 1 all common inputs are at the origin.
    witness_betas = sorted({*betas, *SIGNED_BETAS, 0.99999, 0.999999, 1.0})
    return [signed_example_pair(beta) for beta in witness_betas]


def squared_response_optimum(matrix):
    """Maximise the squared norm of matrix @ z over z in [-1, 1]^(n+1)."""
    nonzero = np.any(matrix != 0, axis=0)
    if not np.any(nonzero):
        return 0.0

    # Breaks occur when a direction is perpendicular to a column.
    # Opposite directions give the same norm, so one half circle suffices.
    columns = matrix[:, nonzero]
    angles = np.sort(np.mod(np.arctan2(columns[1], columns[0]) + np.pi / 2, np.pi))
    endpoints = np.r_[angles, angles[0] + np.pi]
    midpoints = 0.5 * (endpoints[1:] + endpoints[:-1])
    directions = np.column_stack((np.cos(midpoints), np.sin(midpoints)))
    label_signs = np.where(directions @ matrix >= 0, 1.0, -1.0)
    projected = label_signs @ matrix.T
    squared_norms = np.sum(projected**2, axis=1)
    return float(np.max(squared_norms))


def exact_covariance_term(left, right, alpha):
    """Compute the covariance contribution using relative eigenvalues."""
    relative = eigvalsh(left, right, check_finite=False)
    offset = alpha - 1
    # Factor right out of the mixed covariance before taking log-determinants.
    # This avoids subtracting nearly identical log-determinants near alpha=1.
    return float(-0.5 * np.sum(
        np.log(relative) + np.log1p(-offset * (relative - 1)) / offset
    ))


def exact_pair(locations, alpha, *, component="joint", details=False):
    """Evaluate exact two-point RDP, maximised over the selected response class."""
    return exact_rdp(common_core(locations), alpha, component=component, details=details)


def exact_rdp(pair, alpha, *, component="joint", details=False):
    """Evaluate a pair whose two-point Gaussian factors are already computed."""
    left, right, mean_map = pair
    if component == "covariance":
        return exact_covariance_term(left, right, alpha)

    mixed = right + (alpha - 1) * (right - left)
    chol = np.linalg.cholesky(mixed)
    matrix = np.linalg.solve(chol, mean_map)
    if RKHS_NORM is None:
        maximum = squared_response_optimum(matrix)
        response_scale = RESPONSE_BOUND
    else:
        maximum = float(eigvalsh(matrix @ matrix.T, check_finite=False)[-1])
        response_scale = RKHS_NORM
    mean_part = 0.5 * alpha * (response_scale / SCALE) ** 2 * maximum
    if component == "mean":
        return float(mean_part)

    covariance_part = exact_covariance_term(left, right, alpha)
    divergence = covariance_part + mean_part
    if details:
        return float(divergence), float(covariance_part), float(mean_part)
    return float(divergence)


def rdp_upper_components(alpha, r, sigma, bounds):
    """Evaluate the covariance bound and the minimum of the mean bounds."""
    model = bounds["response_model"]
    pointwise_sensitivity = (
        2 * RESPONSE_BOUND if model == "exp_1d" else None
    )
    return dp_utils.rdp_bound_components(
        alpha=alpha, v=bounds["variance_bound"], r=r, sigma=sigma,
        sensitivity=bounds["sensitivity_bound"],
        pointwise_sensitivity=pointwise_sensitivity,
        n=SIZE, kappa=bounds["kappa"], model=model,
        M_Y=RESPONSE_BOUND, rkhs_norm=bounds.get("rkhs_norm"),
    )


def rdp_upper_bound(alpha, r, sigma, bounds):
    return sum(rdp_upper_components(alpha, r, sigma, bounds))


def search(
    alpha, initial_designs, component="joint", *, local_only=False,
    search_seeds=LOCATION_SEARCH_SEEDS, search_maxiter=LOCATION_SEARCH_MAXITER,
    local_maxiter=LOCAL_SEARCH_MAXITER,
):
    """Search over the core and both ordered replacement covariates."""
    dimension = initial_designs.shape[-1]
    box = [(0.0, 1.0)] * ((SIZE + 1) * dimension)

    def score(locations):
        return exact_pair(locations, alpha, component=component)

    def objective(locations):
        return -score(np.clip(locations, 0.0, 1.0))

    def gradient(locations):
        # A line-search iterate can overshoot a face by roundoff. Start the
        # differences from a feasible point and take a step into the cube.
        points = np.clip(locations, 0.0, 1.0)
        step = 1e-8
        steps = np.where(points <= 1.0 - step, step, -step)
        return approx_fprime(points, objective, epsilon=steps)

    def refine(initial, options):
        result = minimize(
            objective, initial.ravel(), jac=gradient, method="L-BFGS-B",
            bounds=box, options=options,
        )
        points = np.clip(result.x, 0.0, 1.0)
        return score(points), points

    candidates = [(score(points), points.copy()) for points in initial_designs]
    seed_designs = (
        candidates.copy() if local_only else sorted(candidates, key=lambda pair: pair[0], reverse=True)[:4]
    )
    for seed in (() if local_only else search_seeds):
        result = differential_evolution(
            objective, box, seed=seed, popsize=9, maxiter=search_maxiter,
            atol=1e-8, tol=1e-7, polish=False,
        )
        candidates.append((score(result.x), result.x))
        candidates.append(
            refine(result.x, {"maxiter": local_maxiter, "ftol": 1e-13, "gtol": 1e-8})
        )

    options = {"maxiter": local_maxiter, "ftol": 1e-13}
    if local_only:
        options["gtol"] = 1e-8
    for _, initial in seed_designs:
        candidates.append(refine(initial, options))

    _, best = max(candidates, key=lambda pair: pair[0])
    best = best.reshape(SIZE + 1, dimension).copy()
    # Permuting core points preserves the divergence. Keep each point intact.
    core = best[2:]
    best[2:] = core[np.lexsort(core.T[::-1])]
    return best


def rdp_to_dp_penalty(alpha, delta):
    """Additive term in the manuscript's RDP-to-DP conversion."""
    offset = alpha - 1
    log_alpha = np.log1p(offset)
    return np.log(offset) - log_alpha - (np.log(delta) + log_alpha) / offset


def optimise_dp_conversion(rdp_bound, alpha_limit, delta, *, rdp_is_lower_bound=False):
    """Optimise the conversion over beta in (0, 1), including endpoint limits."""
    def order(beta):
        return 1 + beta * (alpha_limit - 1)

    def converted(beta):
        alpha = order(beta)
        if not 1 < alpha < alpha_limit:
            return np.inf
        return rdp_bound(alpha) + rdp_to_dp_penalty(alpha, delta)

    # For these RDP curves, multiplying the converted objective by
    # alpha - 1 gives a convex function. The objective is quasiconvex,
    # so ternary search brackets the minimum even if it is at a kink.
    left, right = 0.0, 1.0
    for _ in range(60):
        step = (right - left) / 3
        mid_left, mid_right = left + step, right - step
        if converted(mid_left) <= converted(mid_right):
            right = mid_right
        else:
            left = mid_left
    beta = (left + right) / 2
    epsilon = converted(beta)

    if rdp_is_lower_bound:
        # The RDP curve is nondecreasing, and the conversion penalty
        # is minimised at alpha = 1/delta. Bound each term from below
        # on the final bracket to obtain a lower bound on the minimum.
        low_order, high_order = order(left), order(right)
        rdp_lower = rdp_bound(low_order) if low_order > 1 else 0.0
        penalty_order = min(max(1 / delta, low_order), high_order)
        epsilon = rdp_lower + rdp_to_dp_penalty(penalty_order, delta)
    return max(0.0, epsilon), order(beta), beta


def refine_dp_lower(designs, alpha_limit, local_maxiter):
    """Search for stronger RDP witnesses at the current minimising order."""
    pairs = [common_core(design) for design in designs]

    def numerical_rdp(alpha):
        return max(exact_rdp(pair, alpha) for pair in pairs)

    def convert():
        return optimise_dp_conversion(
            numerical_rdp, alpha_limit, DELTA, rdp_is_lower_bound=True
        )

    # Seed with separated core points along the body diagonal. Local search
    # can move each coordinate independently after initialization.
    dimension = designs.shape[-1]
    origin = np.zeros(dimension)
    opposite = np.ones(dimension)
    scale = min(1.0, LENGTHSCALE / math.sqrt(dimension))
    positions = [
        np.linspace(lo * scale, hi * scale, CORE_SIZE)
        for lo, hi in ((0.02, 0.10), (0.025, 0.20), (0.05, 0.45))
    ]
    positions.append(np.linspace(0.0, 1.0, CORE_SIZE))
    starts = [
        np.vstack((left, right, t[:, None] * opposite))
        for left, right in ((origin, opposite), (opposite, origin))
        for t in positions
    ]

    result = convert()
    for _ in range(4):
        alpha = result[1]
        incumbent = max(designs, key=lambda design: exact_pair(design, alpha))
        refined = search(
            alpha, np.stack([incumbent, *starts]), local_only=True,
            local_maxiter=local_maxiter,
        )
        if exact_pair(refined, alpha) <= exact_pair(incumbent, alpha) + 1e-9:
            break

        # The reverse ordering gives another feasible witness.
        reverse = refined.copy()
        reverse[:2] = refined[[1, 0]]
        designs = np.concatenate((designs, np.stack((refined, reverse))), axis=0)
        pairs.extend((common_core(refined), common_core(reverse)))
        updated = convert()
        gain = updated[0] - result[0]
        result = max(result, updated, key=lambda item: item[0])
        if gain <= 1e-7:
            break
    return result


def set_parameters(r, sigma, dimension, *, kernel_name=DEFAULT_KERNEL, rkhs_norm=None):
    """Set the GP parameters and the response class used by both bounds."""
    global RIDGE_SQUARED, SCALE, KERNEL_NAME, RKHS_NORM
    RIDGE_SQUARED = r**2
    SCALE = sigma
    KERNEL_NAME = kernel_name
    RKHS_NORM = rkhs_norm
    # Both cosine kernels attain zero on the cube at a quarter-period
    # difference in their phases. signed_example has a zero at lag (2, 0).
    if kernel_name in ("signed_example", *COSINE_KERNELS):
        kappa = 0.0
    else:
        # Opposite corners attain the minimum for the other kernels.
        kappa = kernel(np.zeros((1, dimension)), np.ones((1, dimension))).item()
    variance = dp_utils.v_n(SIZE, r, kappa)
    bounds = {
        "dimension": dimension,
        "kernel": kernel_name,
        "kappa": kappa,
        "alpha_max": dp_utils.alpha_crit(SIZE, r, kappa),
        "variance_bound": variance,
    }
    if rkhs_norm is not None:
        return {
            **bounds,
            "response_model": "rkhs",
            "rkhs_norm": rkhs_norm,
            "sensitivity_bound": dp_utils.delta_n_rkhs(SIZE, r, kappa, rkhs_norm),
            "sensitivity_source": "rkhs",
        }
    if kernel_name == "exponential" and dimension == 1:
        return {
            **bounds,
            "response_model": "exp_1d",
            "sensitivity_bound": dp_utils.delta_n_exp_1d(SIZE, r, kappa, RESPONSE_BOUND),
            "sensitivity_source": "exp_1d",
        }

    sensitivity = dp_utils.generic_sensitivity_components(
        SIZE, r, kappa, RESPONSE_BOUND, unit_diagonal=True,
    )
    sources = (
        ("spectral", "unit_diagonal_scalar") if kernel_name == "squared-exponential"
        else ("coupled", "operator", "spectral", "unit_diagonal_scalar")
    )
    source = min(sources, key=sensitivity.__getitem__)
    return {
        **bounds,
        "response_model": "generic",
        "sensitivity_bound": sensitivity[source],
        "sensitivity_source": source,
        "sensitivity_coupled": sensitivity["coupled"],
        "sensitivity_operator": sensitivity["operator"],
        "sensitivity_spectral": sensitivity["spectral"],
        "sensitivity_unit_diagonal_scalar": sensitivity["unit_diagonal_scalar"],
    }


def corner_designs(core_size, dimension):
    """Seed the search with cube vertices up to coordinate symmetries."""
    origin = np.zeros(dimension)
    designs = []
    for distance in range(1, dimension + 1):
        end = np.zeros(dimension)
        end[:distance] = 1.0
        endpoints = (origin, end)
        for count in range(core_size + 1):
            core = np.repeat(endpoints, (count, core_size - count), axis=0)
            for left, right in itertools.product(endpoints, repeat=2):
                designs.append(np.vstack((left, right, core)))
        # Permutations within either block fix both endpoints. One core
        # corner per pair of counts covers all corners up to this symmetry.
        for shared in range(distance + 1):
            for other in range(dimension - distance + 1):
                vertex = np.zeros(dimension)
                vertex[:shared] = 1.0
                vertex[distance:distance + other] = 1.0
                core = np.repeat(vertex[None, :], core_size, axis=0)
                designs.extend(
                    np.vstack((left, right, core))
                    for left, right in (endpoints, endpoints[::-1])
                )
    return np.unique(designs, axis=0)


def search_rdp_panel(
    dimension, betas, search_seeds, search_maxiter, local_maxiter, *, kernel_name=DEFAULT_KERNEL,
    rkhs_norm=None,
):
    r, sigma = 1.0, 1.0
    bounds = set_parameters(r, sigma, dimension, kernel_name=kernel_name, rkhs_norm=rkhs_norm)
    orders = 1 + np.asarray(betas) * (bounds["alpha_max"] - 1)
    if kernel_name == "signed_example":
        examples = signed_example_witnesses(betas)
        designs = [locations for locations, _ in examples]
        pairs = [pair for _, pair in examples]
    else:
        designs = list(corner_designs(CORE_SIZE, dimension))
        if kernel_name in COSINE_KERNELS:
            # The second replacement is uncorrelated with the first and
            # with the shared core, attaining the exact Rényi order cutoff.
            orthogonal_design = np.zeros((SIZE + 1, dimension))
            orthogonal_design[:2] = 1.0
            orthogonal_design[1, 0] = 0.5 if kernel_name == NONSTATIONARY_COSINE_KERNEL else 0.25
            designs.append(orthogonal_design)
        pairs = [common_core(design) for design in designs]
        for index, (beta, alpha) in enumerate(zip(betas, orders), start=1):
            for term in ("covariance", "mean", "joint"):
                witness = search(
                    alpha, np.asarray(designs), component=term,
                    search_seeds=search_seeds, search_maxiter=search_maxiter,
                    local_maxiter=local_maxiter,
                )
                reverse = witness.copy()
                reverse[:2] = reverse[[1, 0]]
                designs.extend((witness, reverse))
                pairs.extend((common_core(witness), common_core(reverse)))

            upper = rdp_upper_bound(alpha, r, sigma, bounds)
            lower = max(exact_rdp(pair, alpha) for pair in pairs)
            ratio = f"{upper / lower:.4f}" if lower > 0 else "undefined"
            print(
                f"RDP search {index}/{len(betas)}, beta={beta:g}, alpha={alpha:.6g}, "
                f"upper={upper:.5g}, lower={lower:.5g}, ratio={ratio}",
                flush=True,
            )

    designs = np.unique(designs, axis=0)
    rows = []
    for beta, alpha in zip(betas, orders):
        # Maximise each column so that the joint divergence uses one pair.
        lower_joint, lower_cov, lower_mean = np.max([
            exact_rdp(pair, alpha, details=True) for pair in pairs
        ], axis=0)
        upper_cov, upper_mean = rdp_upper_components(alpha, r, sigma, bounds)
        upper_total = upper_cov + upper_mean
        comparisons = (
            ("total", upper_total, lower_joint),
            ("mean", upper_mean, lower_mean),
            ("covariance", upper_cov, lower_cov),
        )
        for term, upper, lower in comparisons:
            ratio = upper / lower if lower > 0 else float("nan")
            rows.append({
                "panel": "rdp", "term": term, "r": r, "sigma": sigma,
                "beta": beta, "alpha": float(alpha), **bounds,
                "upper_bound": upper, "lower_bound": float(lower), "ratio": float(ratio),
            })
    return rows, designs


def search_dp_panel(
    ridges, scales, designs, local_maxiter, *, kernel_name=DEFAULT_KERNEL, rkhs_norm=None,
    betas=DEFAULT_BETAS,
):
    rows = []
    total = len(ridges) * len(scales)
    for r, sigma in itertools.product(ridges, scales):
        bounds = set_parameters(
            r, sigma, designs.shape[-1], kernel_name=kernel_name, rkhs_norm=rkhs_norm,
        )
        alpha_max = bounds["alpha_max"]
        if kernel_name == "signed_example":
            # Keep the same candidates at every order of the DP minimization.
            pairs = [pair for _, pair in signed_example_witnesses(betas)]
            lower, alpha_lower, _ = optimise_dp_conversion(
                lambda alpha: max(exact_rdp(pair, alpha) for pair in pairs),
                alpha_max, DELTA, rdp_is_lower_bound=True,
            )
        else:
            lower, alpha_lower, _ = refine_dp_lower(designs, alpha_max, local_maxiter)
        upper_details = dp_utils.epsilon_for_delta(
            n=SIZE, r=r, kappa=bounds["kappa"], sigma=sigma, L=1, delta=DELTA,
            model=bounds["response_model"], M_Y=RESPONSE_BOUND, rkhs_norm=rkhs_norm,
            sensitivity_override=bounds["sensitivity_bound"], return_details=True,
        )
        upper = upper_details["Epsilon"]
        alpha_upper = upper_details["OptimalAlpha"]
        ratio = upper / lower if lower > 0 else float("nan")
        rows.append({
            "panel": "dp", "term": "total", "r": r, "sigma": sigma,
            "delta": DELTA, **bounds,
            "alpha_upper": alpha_upper, "alpha_lower": alpha_lower,
            "upper_bound": upper, "lower_bound": lower, "ratio": ratio,
        })
        ratio_text = f"{ratio:.4f}" if np.isfinite(ratio) else "undefined"
        print(
            f"DP conversion {len(rows)}/{total}, r={r:g}, sigma={sigma:g}, "
            f"upper={upper:.5g}, lower={lower:.5g}, ratio={ratio_text}",
            flush=True,
        )
    return rows


def save_data(path, rows):
    """Write the values used by both panels before attempting PDF rendering."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False)
    temp_path = Path(temp.name)
    try:
        with temp:
            writer = csv.DictWriter(temp, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(
                dict(
                    row, n=SIZE, lengthscale=LENGTHSCALE,
                    response_bound=row.get("rkhs_norm", RESPONSE_BOUND),
                    accountant_version=dp_utils.ACCOUNTANT_VERSION,
                )
                for row in rows
            )
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def save_figure(output, size, rows):
    rdp_rows = [row for row in rows if row["panel"] == "rdp"]
    dp_rows = [row for row in rows if row["panel"] == "dp"]
    signed_example = any(row.get("kernel") == "signed_example" for row in rdp_rows)
    ridges = sorted({row["r"] for row in dp_rows})
    scales = sorted({row["sigma"] for row in dp_rows})

    font_options = {
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
    }
    with rc_context(font_options):
        figure = Figure(figsize=size, layout="constrained")
        left, right = figure.subplots(ncols=2)
        for ax in (left, right):
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(length=3, pad=2)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.axhline(1, color="0.65", linewidth=0.8, linestyle=":", zorder=0)
            ax.margins(y=0.08)

        for term, label, color, marker in zip(
            ("total", "mean", "covariance"), ("Total", "Mean", "Cov."), COLORS, ("o", "s", "^"),
        ):
            series = sorted((row for row in rdp_rows if row["term"] == term), key=lambda row: row["beta"])
            left.plot(
                [row["beta"] for row in series], [row["ratio"] for row in series],
                label=label, color=color, marker=marker, markersize=3, linewidth=1.3,
                markevery=0.10 if signed_example else None,
            )
        left.set_title(r"(a) RDP, $r=\sigma=1$")
        left.set_xlabel(r"Order $\beta$")
        left.set_ylabel("Upper / lower bound")
        left.set_xlim(0, 1.03 if signed_example else 1)
        left.set_xticks((0, 0.5, 1), ("0", "0.5", "1"))
        if signed_example:
            left.yaxis.set_major_locator(
                MaxNLocator(nbins=4, steps=(1, 2, 2.5, 5, 10), min_n_ticks=3)
            )
        left.legend(
            loc="best" if signed_example else "upper left",
            handlelength=1.2, handletextpad=0.4, frameon=False,
        )

        styles = ("-", "--", "-.", ":")
        for i, r in enumerate(ridges):
            series = sorted((row for row in dp_rows if row["r"] == r), key=lambda row: row["sigma"])
            reference = r == 1
            right.plot(
                [row["sigma"] for row in series], [row["ratio"] for row in series],
                label=fr"$r={r:g}$",
                color=COLORS[i % len(COLORS)],
                linestyle=styles[i % len(styles)],
                linewidth=1.8 if reference else 1.2,
                marker="o" if reference else "s",
                markersize=3,
            )
        right.set_title(r"(b) DP, $\delta=10^{-3}$")
        right.set_xlabel(r"Scale $\sigma$")
        right.set_xscale("log")
        right.xaxis.set_minor_locator(NullLocator())
        tick_indices = sorted({0, len(scales) // 2, len(scales) - 1})
        ticks = [scales[i] for i in tick_indices]
        right.set_xticks(ticks, [f"{value:g}" for value in ticks])
        right.legend(loc="upper right", handlelength=1.2, handletextpad=0.4, frameon=False)

        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, format="pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-d", "--dimension", type=int, default=DEFAULT_DIMENSION,
                        help="dimension of the unit cube (default: %(default)s)")
    parser.add_argument("--kernel", choices=KERNELS, default=DEFAULT_KERNEL,
                        help="GP kernel (default: %(default)s)")
    parser.add_argument("--rkhs-norm", type=float,
                        help="use noiseless labels from the RKHS ball of this radius")
    parser.add_argument("--output", type=Path,
                        help="PDF path and base name for the CSV (default depends on dimension and kernel)")
    parser.add_argument("--betas", nargs="+", type=float,
                        help="left-panel orders beta=(alpha-1)/(alpha_max-1). "
                             "The signed_example default grid reaches 0.9999")
    parser.add_argument("--r-values", nargs="+", type=float, default=DEFAULT_RIDGES,
                        help="ridge parameters r, with regularisation r^2")
    parser.add_argument("--sigma-values", nargs="+", type=float, default=DEFAULT_SCALES,
                        help="prior scales sigma, with prior variance sigma^2")
    parser.add_argument("--figsize", nargs=2, type=float, default=DEFAULT_FIGSIZE,
                        metavar=("WIDTH", "HEIGHT"), help="combined figure size in inches")
    parser.add_argument("--search-seeds", nargs="+", type=int, default=LOCATION_SEARCH_SEEDS,
                        help="seeds for the global covariate search, one restart per seed")
    parser.add_argument("--search-maxiter", type=int, default=LOCATION_SEARCH_MAXITER,
                        help="maximum differential-evolution generations per restart")
    parser.add_argument("--local-maxiter", type=int, default=LOCAL_SEARCH_MAXITER,
                        help="maximum L-BFGS-B iterations per local refinement in either panel")
    args = parser.parse_args()
    if args.dimension < 1:
        parser.error("--dimension must be positive")
    if args.kernel == "signed_example" and args.dimension != 2:
        parser.error("--kernel signed_example requires --dimension 2")
    if args.rkhs_norm is not None and (args.rkhs_norm < 0 or not np.isfinite(args.rkhs_norm)):
        parser.error("--rkhs-norm must be finite and nonnegative")
    kernel_suffix = "" if args.kernel == DEFAULT_KERNEL else f"_{args.kernel}"
    if args.rkhs_norm is not None:
        kernel_suffix += "_rkhs"
    output = args.output or Path(f"gp_rdp_tightness_{args.dimension}D{kernel_suffix}.pdf")
    default_betas = SIGNED_BETAS if args.kernel == "signed_example" else DEFAULT_BETAS
    betas = sorted(set(args.betas if args.betas is not None else default_betas))
    if any(not 0 < beta < 1 for beta in betas):
        parser.error("--betas must be in (0, 1)")
    for name, values in (("--r-values", args.r_values), ("--sigma-values", args.sigma_values),
                         ("--figsize", args.figsize)):
        if any(value <= 0 or not np.isfinite(value) for value in values):
            parser.error(f"{name} must contain finite positive numbers")
    if output.suffix.lower() != ".pdf":
        parser.error("--output must be a .pdf path")
    if any(not 0 <= seed < 2**32 for seed in args.search_seeds):
        parser.error("--search-seeds must be integers in [0, 2**32)")
    if args.search_maxiter < 1:
        parser.error("--search-maxiter must be positive")
    if args.local_maxiter < 1:
        parser.error("--local-maxiter must be positive")

    ridges = sorted(set(args.r_values))
    scales = sorted(set(args.sigma_values))
    rdp_rows, designs = search_rdp_panel(
        args.dimension, betas, args.search_seeds, args.search_maxiter, args.local_maxiter,
        kernel_name=args.kernel, rkhs_norm=args.rkhs_norm,
    )
    dp_rows = search_dp_panel(
        ridges, scales, designs, args.local_maxiter,
        kernel_name=args.kernel, rkhs_norm=args.rkhs_norm,
        betas=betas,
    )
    rows = rdp_rows + dp_rows
    data_path = output.with_name(f"{output.stem}_data.csv")
    save_data(data_path, rows)
    print(f"Wrote {data_path}")
    save_figure(output, args.figsize, rows)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
