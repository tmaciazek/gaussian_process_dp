#!/usr/bin/env python3
"""One-dimensional excursion recovery with Honkela–Melkas DP-GP.

The synthetic design follows Section 4.2 and Appendix D.1: an exponential
GP truth, a uniform design on [0, 1], bounded uniform observation noise,
and rejection sampling by excursion volume and fragmentation. On public
pairs, tune (ell, r, sigma) by mean BCE and then C by mean set IoU. Use
--calibrate dp-svgp to include privacy noise at both tuning stages.
Each independent test pair gets one DP fit and a matched ordinary SVGP fit.
An independently tuned exact GP provides a second non-private BCE baseline
and cutoff IoU on the same test pairs. The exact GP uses the same public
pairs and hyperparameter grids as the sparse methods.
Choose the observation noise with --m-xi, the training size per pair with
--n-train, and the inducing grid size with --n-inducing.

Requires NumPy and SciPy. The seeded random draws are for simulation.
"""

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular
from scipy.special import log_ndtr, ndtr


RESPONSE_BOUND = 1.0
BCE_CLIP = 1e-6
RIDGE_FAILURE_PROBABILITY = 0.01  # Honkela–Melkas Eq. (13), separate from DP delta


@dataclass(frozen=True)
class Pair:
    x: np.ndarray
    y: np.ndarray
    truth: np.ndarray


@dataclass(frozen=True)
class Hyperparameters:
    ell: float
    r: float
    sigma: float

    @property
    def observation_variance(self) -> float:
        return (self.r * self.sigma) ** 2


@dataclass(frozen=True)
class GridProjection:
    inducing_kernel: np.ndarray
    weights: np.ndarray
    residual_variance: np.ndarray


@dataclass(frozen=True)
class InducingPosterior:
    mean: np.ndarray
    covariance: np.ndarray
    extra_ridge: float


def exp_kernel(x: np.ndarray, z: np.ndarray, ell: float) -> np.ndarray:
    return np.exp(-np.abs(x[:, None] - z[None, :]) / ell)


def trapezoid_weights(x: np.ndarray) -> np.ndarray:
    widths = np.diff(x) / 2.0
    weights = np.zeros(x.size)
    weights[:-1] += widths
    weights[1:] += widths
    return weights


def joint_exp_prior(
    x: np.ndarray, z: np.ndarray, ell: float, draws: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Unit-variance OU draws jointly at x and z, including shared knots."""
    knots, indices = np.unique(np.concatenate((x, z)), return_inverse=True)
    values = rng.standard_normal((knots.size, draws))
    gaps = np.diff(knots) / ell
    correlation = np.exp(-gaps)
    innovation_sd = np.sqrt(-np.expm1(-2.0 * gaps))
    for i in range(1, knots.size):
        values[i] = correlation[i - 1] * values[i - 1] + innovation_sd[i - 1] * values[i]
    return values[indices[: x.size]], values[indices[x.size :]]


def draw_pairs(
    count: int,
    n_train: int,
    m_xi: float,
    x_grid: np.ndarray,
    weights: np.ndarray,
    rng: np.random.Generator,
) -> list[Pair]:
    pairs = []
    for _ in range(1000 * count):
        x = rng.uniform(0.0, 1.0, n_train)
        truth, training_signal = joint_exp_prior(x_grid, x, 1.0, 1, rng)
        truth = truth[:, 0]
        training_signal = training_signal[:, 0]
        labels = truth >= 0.0
        volume = float(weights @ labels)
        components = int(labels[0]) + np.count_nonzero(labels[1:] & ~labels[:-1])
        if not 0.1 <= volume <= 0.9 or components > 13 or volume < 0.05 * components:
            continue

        # The norm includes both grids, as in Appendix D.1.
        scale = (1.0 - m_xi) / max(np.max(np.abs(truth)), np.max(np.abs(training_signal)))
        y = scale * training_signal + rng.uniform(-m_xi, m_xi, n_train)
        pairs.append(Pair(x, np.clip(y, -RESPONSE_BOUND, RESPONSE_BOUND), scale * truth))
        if len(pairs) == count:
            return pairs
    raise RuntimeError(f"Accepted only {len(pairs)} of {count} requested pairs")


def projection_on_grid(x_grid: np.ndarray, inducing_grid: np.ndarray, ell: float) -> GridProjection:
    kernel = exp_kernel(inducing_grid, inducing_grid, ell)
    cross = exp_kernel(inducing_grid, x_grid, ell)
    factor = cho_factor(kernel, lower=True)
    weights = cho_solve(factor, cross).T
    residual_variance = np.maximum(1.0 - np.sum(weights * cross.T, axis=1), 0.0)
    return GridProjection(kernel, weights, residual_variance)


def inducing_summaries(
    pair: Pair, inducing_grid: np.ndarray, ell: float, prior_variance: float
) -> tuple[np.ndarray, np.ndarray]:
    features = prior_variance * exp_kernel(inducing_grid, pair.x, ell)
    return features @ pair.y, features @ features.T


def gaussian_delta(epsilon: float, mu: float) -> float:
    """Analytic Gaussian privacy profile at mu = sensitivity / noise SD."""
    left = float(log_ndtr(0.5 * mu - epsilon / mu))
    right = epsilon + float(log_ndtr(-0.5 * mu - epsilon / mu))
    if not math.isfinite(left):
        return 0.0
    return math.exp(left) * -math.expm1(min(0.0, right - left))


def gaussian_mu(epsilon: float, delta: float) -> float:
    """Find a conservative root of the Balle–Wang calibration equation."""
    lower, upper = 0.0, 1.0
    while gaussian_delta(epsilon, upper) <= delta:
        lower, upper = upper, upper * 2.0
    for _ in range(80):
        midpoint = (lower + upper) / 2.0
        if gaussian_delta(epsilon, midpoint) <= delta:
            lower = midpoint
        else:
            upper = midpoint
    if lower <= 0.0:
        raise ValueError("The privacy target is too small for numerical calibration")
    return lower


def joint_sensitivity(inducing_kernel: np.ndarray) -> float:
    """Bound the replace-one sensitivity of (A, svec(B)) with equal noise scales."""
    # The squared feature norm is convex between inducing points and
    # decreases as x moves away from the grid on either side.
    radius_sq = float(np.max(np.sum(inducing_kernel**2, axis=0)))
    # Maximise the quadratic in |<k_Zx,k_Zx'>| from Eqs. (30)–(31)
    # on its valid range [0, radius_sq]. svec scales off-diagonals by sqrt(2).
    inner = min(radius_sq, RESPONSE_BOUND**2 / 2.0)
    bound_sq = 2.0 * (radius_sq**2 - inner**2 + RESPONSE_BOUND**2 * (radius_sq + inner))
    return math.sqrt(bound_sq)


def fit_inducing_posterior(
    kernel: np.ndarray,
    first_moment: np.ndarray,
    second_moment: np.ndarray,
    observation_variance: float,
    noise_sd: float = 0.0,
    rng: np.random.Generator | None = None,
) -> InducingPosterior:
    """Closed-form SVGP, with the §3.3 noise-aware updates for DP-GP."""
    size = kernel.shape[0]
    identity = np.eye(size)
    ridge = 0.0
    if noise_sd > 0.0:
        if rng is None:
            raise ValueError("A random generator is required for the private fit")
        first_moment = first_moment + rng.normal(0.0, noise_sd, size)
        entries = rng.standard_normal(kernel.shape)
        # Eq. (5) gives variance noise_sd^2 on the diagonal and half
        # that variance on each independent upper off-diagonal entry.
        second_moment = second_moment + (noise_sd / 2.0) * (entries + entries.T)
        ridge = (noise_sd / observation_variance) * math.sqrt(
            (size + 1) / 2.0 * math.log(2.0 * size**2 / RIDGE_FAILURE_PROBABILITY)
        )

    system = kernel + second_moment / observation_variance + ridge * identity
    extra_ridge = 0.0
    try:
        factor = cho_factor(system, lower=True)
    except np.linalg.LinAlgError:
        if noise_sd == 0.0:
            raise
        # Eq. (13) ensures positive definiteness with high probability.
        # Repair a failed factorisation using the perturbed system alone.
        eigenvalues = np.linalg.eigvalsh(system)
        scale = float(np.max(np.abs(eigenvalues)))
        extra_ridge = max(ridge, -float(eigenvalues[0]) + 1e-10 * scale)
        factor = cho_factor(system + extra_ridge * identity, lower=True)

    inverse = cho_solve(factor, identity)
    gain = kernel @ inverse
    mean = gain @ first_moment / observation_variance
    covariance = gain @ kernel
    if noise_sd > 0.0:
        # Eq. (14), then Eq. (17) as printed. The sum in (17) can be
        # contracted to diagonal weights, avoiding a loop over E_ij.
        covariance += (noise_sd / observation_variance) ** 2 * (gain @ gain.T)
        vector = inverse @ first_moment
        weights = vector @ vector + vector**2
        covariance += 0.5 * (noise_sd / observation_variance**2) ** 2 * (
            (gain * weights) @ gain.T
        )
    return InducingPosterior(mean, (covariance + covariance.T) / 2.0, extra_ridge)


def grid_moments(
    posterior: InducingPosterior, projection: GridProjection, prior_variance: float
) -> tuple[np.ndarray, np.ndarray]:
    weights = projection.weights
    mean = weights @ posterior.mean
    variance = prior_variance * projection.residual_variance
    variance += np.sum((weights @ posterior.covariance) * weights, axis=1)
    return mean, np.maximum(variance, np.finfo(float).tiny)


def exact_gp_kernels(pair: Pair, x_grid: np.ndarray, ell: float) -> tuple[np.ndarray, np.ndarray]:
    return exp_kernel(pair.x, pair.x, ell), exp_kernel(pair.x, x_grid, ell)


def exact_gp_unit_probits(
    train_kernel: np.ndarray, cross_kernel: np.ndarray, responses: np.ndarray, r: float
) -> np.ndarray:
    """Return the exact GP's latent mean divided by its unit-scale posterior SD."""
    lower = cholesky(train_kernel + r**2 * np.eye(responses.size), lower=True)
    white_cross = solve_triangular(lower, cross_kernel, lower=True)
    white_responses = solve_triangular(lower, responses, lower=True)
    mean = white_responses @ white_cross
    variance = 1.0 - np.einsum("ij,ij->j", white_cross, white_cross)
    return mean / np.sqrt(np.maximum(variance, np.finfo(float).tiny))


def integrated_bce(probability: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> np.ndarray:
    p = np.clip(probability, BCE_CLIP, 1.0 - BCE_CLIP)
    pointwise = np.where(labels, -np.log(p), -np.log1p(-p))
    return np.sum(pointwise * weights, axis=-1)


def iou(prediction: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> np.ndarray:
    intersection = np.sum((prediction & labels) * weights, axis=-1)
    union = np.sum((prediction | labels) * weights, axis=-1)
    return np.divide(intersection, union, out=np.ones_like(intersection), where=union > 0.0)


def select_cutoff(
    probabilities: np.ndarray, labels: np.ndarray, weights: np.ndarray, values: list[float]
) -> tuple[float, float]:
    cutoffs = sorted(values, key=lambda value: abs(value - 0.5))
    scores = [float(np.mean(iou(probabilities >= cutoff, labels, weights))) for cutoff in cutoffs]
    index = int(np.argmax(scores))
    return float(cutoffs[index]), scores[index]


def calibrate(
    pairs: list[Pair],
    x_grid: np.ndarray,
    inducing_grid: np.ndarray | None,
    weights: np.ndarray,
    args: argparse.Namespace,
) -> tuple[Hyperparameters, float, float, float]:
    """Tune ordinary SVGP, or the exact GP when inducing_grid is None."""
    labels = np.stack([pair.truth >= 0.0 for pair in pairs])
    scales = np.asarray(args.sigma_values)
    best_bce = math.inf
    for ell in args.ell_model:
        if inducing_grid is None:
            exact_kernels = [exact_gp_kernels(pair, x_grid, ell) for pair in pairs]
        else:
            projection = projection_on_grid(x_grid, inducing_grid, ell)
            summaries = [inducing_summaries(pair, inducing_grid, ell, 1.0) for pair in pairs]
        for r in args.r_values:
            if inducing_grid is None:
                unit_probits = [
                    exact_gp_unit_probits(train, cross, pair.y, r)
                    for pair, (train, cross) in zip(pairs, exact_kernels)
                ]
            else:
                unit_probits = []
                for first, second in summaries:
                    posterior = fit_inducing_posterior(projection.inducing_kernel, first, second, r**2)
                    mean, variance = grid_moments(posterior, projection, 1.0)
                    unit_probits.append(mean / np.sqrt(variance))

            # At fixed r, scaling sigma changes latent SDs by sigma and
            # leaves the posterior mean invariant for both non-private fits.
            probabilities = ndtr(np.stack(unit_probits)[None, :, :] / scales[:, None, None])
            average_bce = np.mean(integrated_bce(probabilities, labels, weights), axis=1)
            index = int(np.argmin(average_bce))
            if average_bce[index] < best_bce:
                best_bce = float(average_bce[index])
                best = Hyperparameters(ell, r, args.sigma_values[index])
                selected_probabilities = probabilities[index].copy()

    cutoff, cutoff_iou = select_cutoff(selected_probabilities, labels, weights, args.c_values)
    return best, cutoff, best_bce, cutoff_iou


def calibrate_private(
    pairs: list[Pair],
    x_grid: np.ndarray,
    inducing_grid: np.ndarray,
    weights: np.ndarray,
    args: argparse.Namespace,
    mu: float,
    noise_seed: np.random.SeedSequence,
) -> tuple[Hyperparameters, float, float, float]:
    labels = np.stack([pair.truth >= 0.0 for pair in pairs])[:, None, :]
    probabilities = np.empty((len(pairs), args.calibration_noise_draws, x_grid.size))
    best_bce = math.inf
    for ell in args.ell_model:
        projection = projection_on_grid(x_grid, inducing_grid, ell)
        unit_summaries = [inducing_summaries(pair, inducing_grid, ell, 1.0) for pair in pairs]
        for sigma in args.sigma_values:
            prior_variance = sigma**2
            kernel = prior_variance * projection.inducing_kernel
            noise_sd = joint_sensitivity(kernel) / mu
            summaries = [(prior_variance * a, prior_variance**2 * b) for a, b in unit_summaries]
            for r in args.r_values:
                parameters = Hyperparameters(ell, r, sigma)
                # Give all candidates the same standardized noise draws.
                rng = np.random.default_rng(noise_seed)
                for i, (first, second) in enumerate(summaries):
                    for j in range(args.calibration_noise_draws):
                        posterior = fit_inducing_posterior(
                            kernel, first, second, parameters.observation_variance, noise_sd, rng
                        )
                        mean, variance = grid_moments(posterior, projection, prior_variance)
                        probabilities[i, j] = ndtr(mean / np.sqrt(variance))

                average_bce = float(np.mean(integrated_bce(probabilities, labels, weights)))
                if average_bce < best_bce:
                    best_bce = average_bce
                    best = parameters
                    selected_probabilities = probabilities.copy()

    cutoff, cutoff_iou = select_cutoff(selected_probabilities, labels, weights, args.c_values)
    return best, cutoff, best_bce, cutoff_iou


def score_posterior(
    pair: Pair,
    posterior: InducingPosterior,
    projection: GridProjection,
    prior_variance: float,
    cutoff: float,
    weights: np.ndarray,
    prior_residual: np.ndarray,
    inducing_draws: np.ndarray,
) -> dict[str, float]:
    mean, variance = grid_moments(posterior, projection, prior_variance)
    probability = ndtr(mean / np.sqrt(variance))
    labels = pair.truth >= 0.0

    inducing_factor = cholesky(posterior.covariance, lower=True)
    u = posterior.mean[:, None] + inducing_factor @ inducing_draws
    paths = prior_residual + projection.weights @ u
    path_ious = iou(paths.T >= 0.0, labels, weights)
    squared_error = (mean - pair.truth) ** 2
    return {
        "bce": float(integrated_bce(probability, labels, weights)),
        "probability_iou": float(iou(probability >= cutoff, labels, weights)),
        "one_path_iou": float(np.mean(path_ious)),
        "one_path_iou_sd": float(np.std(path_ious, ddof=1)) if path_ious.size > 1 else 0.0,
        "posterior_mean_mse": float(weights @ squared_error),
        "posterior_path_mse": float(weights @ (squared_error + variance)),
    }


def evaluate(
    pairs: list[Pair],
    x_grid: np.ndarray,
    inducing_grid: np.ndarray,
    weights: np.ndarray,
    hyperparameters: Hyperparameters,
    cutoff: float,
    mu: float,
    mc_paths: int,
    rng_privacy: np.random.Generator,
    rng_paths: np.random.Generator,
) -> tuple[list[dict], dict]:
    ell = hyperparameters.ell
    sigma = hyperparameters.sigma
    prior_variance = sigma**2
    projection = projection_on_grid(x_grid, inducing_grid, ell)
    kernel = prior_variance * projection.inducing_kernel
    sensitivity = joint_sensitivity(kernel)
    noise_sd = sensitivity / mu
    rows = []
    for i, pair in enumerate(pairs, start=1):
        first, second = inducing_summaries(pair, inducing_grid, ell, prior_variance)
        ordinary = fit_inducing_posterior(kernel, first, second, hyperparameters.observation_variance)
        private = fit_inducing_posterior(
            kernel, first, second, hyperparameters.observation_variance, noise_sd, rng_privacy
        )

        # Matheron's rule provides draws from p(f_grid | u) using a fresh
        # joint prior draw. Reuse the underlying normals for paired scores.
        prior_grid, prior_u = joint_exp_prior(x_grid, inducing_grid, ell, mc_paths, rng_paths)
        residual = sigma * (prior_grid - projection.weights @ prior_u)
        inducing_draws = rng_paths.standard_normal((inducing_grid.size, mc_paths))
        row = {"index": i, "extra_private_ridge": private.extra_ridge}
        for name, posterior in (("svgp", ordinary), ("dp_svgp", private)):
            row[name] = score_posterior(
                pair, posterior, projection, prior_variance, cutoff, weights, residual, inducing_draws
            )
        row["relative_bce_increase"] = row["dp_svgp"]["bce"] / row["svgp"]["bce"] - 1.0
        row["one_path_iou_gap"] = row["svgp"]["one_path_iou"] - row["dp_svgp"]["one_path_iou"]
        rows.append(row)
    return rows, {
        "replace_one_sensitivity_bound": sensitivity,
        "gaussian_mu": mu,
        "moment_noise_sd": noise_sd,
        "extra_ridge_count": sum(row["extra_private_ridge"] > 0.0 for row in rows),
    }


def aggregate(values: list[float]) -> dict[str, float]:
    """Summarize the empirical distribution over the test pairs."""
    q1, median, q3 = np.quantile(values, (0.25, 0.5, 0.75))
    return {
        "mean": float(np.mean(values)),
        "sd": float(np.std(values)),
        "median": float(median),
        "q1": float(q1),
        "q3": float(q3),
    }


def run_condition(
    m_xi: float,
    seed: np.random.SeedSequence,
    x_grid: np.ndarray,
    inducing_grid: np.ndarray,
    weights: np.ndarray,
    mu: float,
    args: argparse.Namespace,
) -> dict:
    public_seed, test_seed, privacy_seed, path_seed, calibration_seed = seed.spawn(5)
    public_rng, test_rng, privacy_rng, path_rng = [
        np.random.default_rng(child) for child in (public_seed, test_seed, privacy_seed, path_seed)
    ]
    public_pairs = draw_pairs(args.n_public, args.n_train, m_xi, x_grid, weights, public_rng)
    if args.calibrate == "dp-svgp":
        calibration = calibrate_private(public_pairs, x_grid, inducing_grid, weights, args, mu, calibration_seed)
    else:
        calibration = calibrate(public_pairs, x_grid, inducing_grid, weights, args)
    parameters, cutoff, public_bce, public_iou = calibration
    exact_parameters, exact_cutoff, exact_public_bce, exact_public_iou = calibrate(
        public_pairs, x_grid, None, weights, args
    )
    test_pairs = draw_pairs(args.n_test, args.n_train, m_xi, x_grid, weights, test_rng)
    rows, privacy = evaluate(
        test_pairs, x_grid, inducing_grid, weights, parameters, cutoff, mu, args.mc_paths, privacy_rng, path_rng
    )
    for pair, row in zip(test_pairs, rows):
        train, cross = exact_gp_kernels(pair, x_grid, exact_parameters.ell)
        probits = exact_gp_unit_probits(train, cross, pair.y, exact_parameters.r)
        probability = ndtr(probits / exact_parameters.sigma)
        labels = pair.truth >= 0.0
        bce = float(integrated_bce(probability, labels, weights))
        row["exact_gp"] = {
            "bce": bce,
            "probability_iou": float(iou(probability >= exact_cutoff, labels, weights)),
        }
        row["relative_bce_increase_vs_exact_gp"] = row["dp_svgp"]["bce"] / bce - 1.0
    summaries = {
        method: {key: aggregate([row[method][key] for row in rows]) for key in rows[0][method]}
        for method in ("svgp", "dp_svgp", "exact_gp")
    }
    return {
        "m_xi": m_xi,
        "nsr": m_xi / (1.0 - m_xi),
        "hyperparameters": asdict(parameters),
        "observation_noise_sd": parameters.r * parameters.sigma,
        "cutoff": cutoff,
        "public_mean_bce": public_bce,
        "public_mean_probability_iou": public_iou,
        "exact_gp_calibration": {
            "hyperparameters": asdict(exact_parameters),
            "cutoff": exact_cutoff,
            "public_mean_bce": exact_public_bce,
            "public_mean_probability_iou": exact_public_iou,
        },
        "privacy": privacy,
        "test_summary": summaries,
        "paired_test_summary": {
            key: aggregate([row[key] for row in rows])
            for key in ("relative_bce_increase", "relative_bce_increase_vs_exact_gp", "one_path_iou_gap")
        },
        "test_pairs": rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m-xi", type=float, required=True, help="observation noise bound in (0, 1)")
    parser.add_argument(
        "--n-inducing", type=int, default=10, help="size of the uniform inducing grid (default: %(default)s)"
    )
    parser.add_argument(
        "--calibrate", choices=("svgp", "dp-svgp"), default="svgp", help="fit used for public tuning"
    )
    parser.add_argument(
        "--calibration-noise-draws", type=int, default=32, help="DP fits per public pair and candidate"
    )
    parser.add_argument("--n-public", type=int, default=10, help="public pairs used for both tuning stages")
    parser.add_argument("--n-test", type=int, default=100, help="independent evaluation pairs")
    parser.add_argument(
        "--n-train", type=int, default=100, help="training records per public and test pair (default: %(default)s)"
    )
    parser.add_argument("--n-target-grid", type=int, default=800)
    parser.add_argument("--mc-paths", type=int, default=50, help="Monte Carlo draws of the one-path release")
    parser.add_argument("--epsilon", type=float, default=9.0)
    parser.add_argument("--delta", type=float, default=1e-3)
    parser.add_argument(
        "--ell-model", type=float, nargs="+", default=[0.08, 0.13, 0.2, 0.25, 0.35, 0.5, 0.6, 0.75, 1.0]
    )
    parser.add_argument("--r-values", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0])
    parser.add_argument("--sigma-values", type=float, nargs="+", default=[0.1, 0.5, 1.0, 2.0, 5.0])
    parser.add_argument("--c-values", type=float, nargs="+", default=np.linspace(0.05, 0.95, 19).tolist())
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="optional JSON with per-pair and aggregate metrics")
    args = parser.parse_args()
    counts = (args.n_public, args.n_test, args.n_train, args.mc_paths, args.calibration_noise_draws)
    if min(counts) < 1 or args.n_target_grid < 3:
        parser.error("counts must be positive and --n-target-grid must be at least 3")
    if args.n_inducing < 1:
        parser.error("--n-inducing must be positive")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if not math.isfinite(args.epsilon) or args.epsilon <= 0.0 or not 0.0 < args.delta < 1.0:
        parser.error("require finite --epsilon > 0 and 0 < --delta < 1")
    if not 0.0 < args.m_xi < 1.0:
        parser.error("--m-xi must be in (0, 1)")
    if any(not 0.0 < value < 1.0 for value in args.c_values):
        parser.error("each --c-values value must be in (0, 1)")
    positive_grids = (("ell-model", args.ell_model), ("r-values", args.r_values), ("sigma-values", args.sigma_values))
    for name, values in positive_grids:
        if any(not math.isfinite(value) or value <= 0.0 for value in values):
            parser.error(f"each --{name} value must be finite and positive")
    return args


def main() -> None:
    args = parse_args()
    x_grid = np.linspace(0.0, 1.0, args.n_target_grid)
    inducing_grid = np.linspace(0.0, 1.0, args.n_inducing)
    weights = trapezoid_weights(x_grid)
    mu = gaussian_mu(args.epsilon, args.delta)
    seed = np.random.SeedSequence(args.seed).spawn(1)[0]
    print(f"Joint replace-one DP target: epsilon={args.epsilon:g}, delta={args.delta:g}")
    message = (
        f"M_xi={args.m_xi:g} | {args.n_train} training records per pair | {args.n_inducing} inducing points"
        f" | tuning {args.calibrate} on {args.n_public} public pairs"
    )
    if args.calibrate == "dp-svgp":
        message += f" with {args.calibration_noise_draws} noise draws each"
    print(message, flush=True)
    result = run_condition(args.m_xi, seed, x_grid, inducing_grid, weights, mu, args)
    h = result["hyperparameters"]
    print(
        f"  ell={h['ell']:g} r={h['r']:g} sigma={h['sigma']:g} C={result['cutoff']:g}"
        f" | public mean BCE={result['public_mean_bce']:.4f}"
        f" | public mean cutoff IoU={result['public_mean_probability_iou']:.4f}"
    )
    exact = result["exact_gp_calibration"]
    h = exact["hyperparameters"]
    print(
        f"  Exact GP ell={h['ell']:g} r={h['r']:g} sigma={h['sigma']:g} C={exact['cutoff']:g}"
        f" | public mean BCE={exact['public_mean_bce']:.4f}"
        f" | public mean cutoff IoU={exact['public_mean_probability_iou']:.4f}"
    )
    print(f"  Test scores over {args.n_test} pairs")
    test_summary = result["test_summary"]
    for method, label in (("svgp", "SVGP"), ("dp_svgp", "DP-SVGP"), ("exact_gp", "Exact GP")):
        scores = test_summary[method]
        print(f"    {label} median BCE {scores['bce']['median']:.4f}")
        for key, iou_label in (("probability_iou", "Cutoff IoU"), ("one_path_iou", "One-path IoU")):
            if key in scores:
                stats = scores[key]
                print(
                    f"      {iou_label} mean {stats['mean']:.4f} | SD {stats['sd']:.4f}"
                    f" | median {stats['median']:.4f} | IQR [{stats['q1']:.4f}, {stats['q3']:.4f}]"
                )
        if "one_path_iou_sd" in scores:
            print(
                f"      Median within-pair path IoU SD {scores['one_path_iou_sd']['median']:.4f}"
                f" | median path MSE {scores['posterior_path_mse']['median']:.4f}"
            )
    paired = result["paired_test_summary"]
    for key, baseline in (("relative_bce_increase_vs_exact_gp", "exact GP"), ("relative_bce_increase", "SVGP")):
        stats = paired[key]
        print(
            f"  DP-SVGP relative BCE increase vs {baseline} median {stats['median']:+.1%}"
            f" | IQR [{stats['q1']:+.1%}, {stats['q3']:+.1%}]"
        )
    print(f"  Paired median one-path IoU gap vs SVGP {paired['one_path_iou_gap']['median']:+.4f}")
    if result["privacy"]["extra_ridge_count"]:
        print(f"  Noisy-matrix repair used on {result['privacy']['extra_ridge_count']} test pairs")

    if args.out is not None:
        settings = {key: value for key, value in vars(args).items() if key != "out"}
        report = {"settings": settings, "inducing_grid": inducing_grid.tolist(), "results": [result]}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
