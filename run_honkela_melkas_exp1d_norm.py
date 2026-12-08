#!/usr/bin/env python3
"""One-dimensional excursion recovery with Honkela–Melkas DP-GP.

The synthetic design uses an exponential GP truth, a uniform design on
[0, 1], and rejection sampling by excursion volume and fragmentation.
Use --nsr to set the Gaussian noise-to-signal SD ratio with unit total marginal
variance under the prior. Training responses are clipped to [-1, 1]. The SVGP
hyperparameters minimise mean pointwise predictive NLL on unclipped public grid
responses with independent noise. Use --calibrate dp-svgp to include privacy
noise in calibration. The exact GP baseline uses the generating hyperparameters.
Public cutoff selection maximises mean IoU against the latent truth. Each test
pair gets one DP fit, an ordinary SVGP fit with the same hyperparameters, and
the matched exact GP fit. Test NLL uses shared noisy grid responses.
This script reuses the exact 1D experiment's validation and evaluation samplers,
matched GP scoring, and exact GP cutoff selection. Keep that experiment beside
this script as gridsearch_1Dexp_excursion_set_nll.py or point to it with
--exact-1d-script. Match --n-public to its validation count and --n-test to its
evaluation count to compare the same pairs.

Requires NumPy, SciPy and pandas. The seeded random draws are for simulation.
"""

import argparse
import importlib.util
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular
from scipy.special import log_ndtr, ndtr


RESPONSE_BOUND = 1.0
GENERATING_LENGTHSCALE = 1.0
RIDGE_FAILURE_PROBABILITY = 0.01  # Honkela–Melkas Eq. (13), separate from DP delta


@dataclass(frozen=True)
class Pair:
    x: np.ndarray
    y: np.ndarray
    truth: np.ndarray
    y_test: np.ndarray
    labels: np.ndarray
    seed: int
    private_mean: float = 0.0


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


def load_exact_1d_script(path: Path) -> ModuleType:
    if not path.is_file():
        raise SystemExit(f"Could not find {path}. Use --exact-1d-script to specify the 1D experiment file.")
    spec = importlib.util.spec_from_file_location("exact_1d_experiment", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Could not import {path} as a Python script.")
    reference = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = reference
    spec.loader.exec_module(reference)
    return reference


def draw_pairs(
    reference: ModuleType,
    count: int,
    x_grid: np.ndarray,
    seed: np.random.SeedSequence,
    args: argparse.Namespace,
) -> list[Pair]:
    records, _ = reference.sample_prior_average_pairs(
        n_pairs=count,
        n_train=args.n_train,
        x_target=x_grid,
        ell_true=args.ell_true,
        nsr=args.nsr,
        threshold=args.threshold,
        seed=seed,
        M_Y=RESPONSE_BOUND,
        target_reject=args.target_reject,
        target_reject_volume_min=args.target_reject_volume_min,
        target_reject_volume_max=args.target_reject_volume_max,
        target_reject_max_components=args.target_reject_max_components,
        target_reject_min_component_width=args.target_reject_min_component_width,
        target_reject_min_mean_component_width=args.target_reject_min_mean_component_width,
        target_reject_max_attempts=args.target_reject_max_attempts,
    )
    return [
        Pair(
            x=record["x_train"], y=record["y_train"], truth=record["f_target"],
            y_test=record["y_test"], labels=record["s_true"].astype(bool), seed=record["seed"],
        )
        for record in records
    ]


def private_center_pairs(pairs: list[Pair], epsilon1: float, bound: float,
                         seed: np.random.SeedSequence) -> list[Pair]:
    rng = np.random.default_rng(seed)
    centered = []
    for pair in pairs:
        n = pair.y.size
        mean = float(np.mean(np.clip(pair.y, -bound, bound)) +
                     rng.laplace(0.0, 2.0 * bound / (n * epsilon1)))
        centered.append(Pair(x=pair.x, y=np.clip(pair.y - mean, -RESPONSE_BOUND, RESPONSE_BOUND),
                             truth=pair.truth, y_test=pair.y_test, labels=pair.labels,
                             seed=pair.seed, private_mean=mean))
    return centered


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


def integrated_predictive_nll(
    y_test: np.ndarray, mean: np.ndarray, predictive_variance: np.ndarray, weights: np.ndarray,
) -> np.ndarray:
    """Integrate marginal Gaussian response NLL along the last (grid) axis."""
    pointwise = 0.5 * (
        math.log(2.0 * math.pi) + np.log(predictive_variance)
        + (y_test - mean)**2 / predictive_variance
    )
    return np.sum(pointwise * weights, axis=-1)


def exact_gp_prediction(
    reference: ModuleType,
    pair: Pair,
    x_grid: np.ndarray,
    weights: np.ndarray,
    parameters: Hyperparameters,
    threshold: float,
) -> tuple[np.ndarray, float]:
    """Return latent excursion probabilities and predictive NLL for the exact GP."""
    k_xx = reference.exp_kernel(pair.x, pair.x, parameters.ell)
    k_tx = reference.exp_kernel(x_grid, pair.x, parameters.ell)
    mean, covariance_diagonal = reference.posterior_mean_and_cov_diag_from_kernels(
        k_xx, k_tx, pair.y, parameters.r,
    )
    probability = reference.posterior_excursion_probability(
        mean, covariance_diagonal, parameters.sigma, threshold,
    )
    nll = reference.integrated_predictive_nll(
        pair.y_test, mean, covariance_diagonal, parameters.r, parameters.sigma, weights,
    )
    return probability, nll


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
    inducing_grid: np.ndarray,
    weights: np.ndarray,
    args: argparse.Namespace,
) -> tuple[Hyperparameters, float, float, float]:
    """Calibrate the ordinary SVGP by predictive NLL and cutoff IoU."""
    labels = np.stack([pair.labels for pair in pairs])
    y_test = np.stack([pair.y_test for pair in pairs])
    offsets = np.asarray([pair.private_mean for pair in pairs])[:, None]
    scales = np.asarray(args.sigma_values)
    best_nll = math.inf
    for ell in args.ell_model:
        projection = projection_on_grid(x_grid, inducing_grid, ell)
        summaries = [inducing_summaries(pair, inducing_grid, ell, 1.0) for pair in pairs]
        for r in args.r_values:
            moments = []
            for first, second in summaries:
                posterior = fit_inducing_posterior(projection.inducing_kernel, first, second, r**2)
                moments.append(grid_moments(posterior, projection, 1.0))

            means, variances = zip(*moments)
            mean, unit_latent_variance = np.stack(means) + offsets, np.stack(variances)
            # At fixed r the mean is independent of sigma, and both variance
            # terms (latent uncertainty and observation noise) scale by sigma**2.
            predictive_variance = scales[:, None, None]**2 * (unit_latent_variance + r**2)
            nlls = integrated_predictive_nll(y_test, mean, predictive_variance, weights)
            mean_nll = np.mean(nlls, axis=1)
            mean_nll = np.where(np.isfinite(mean_nll), mean_nll, np.inf)
            index = int(np.argmin(mean_nll))
            if mean_nll[index] < best_nll:
                best_nll = float(mean_nll[index])
                best = Hyperparameters(ell, r, args.sigma_values[index])
                selected_probabilities = ndtr((mean - args.threshold) / (best.sigma * np.sqrt(unit_latent_variance)))

    if not math.isfinite(best_nll):
        raise ValueError("No candidate produced finite predictive NLL during calibration")
    cutoff, cutoff_iou = select_cutoff(selected_probabilities, labels, weights, args.c_values)
    return best, cutoff, best_nll, cutoff_iou


def calibrate_private(
    pairs: list[Pair],
    x_grid: np.ndarray,
    inducing_grid: np.ndarray,
    weights: np.ndarray,
    args: argparse.Namespace,
    mu: float,
    noise_seed: np.random.SeedSequence,
) -> tuple[Hyperparameters, float, float, float]:
    labels = np.stack([pair.labels for pair in pairs])[:, None, :]
    probabilities = np.empty((len(pairs), args.calibration_noise_draws, x_grid.size))
    nlls = np.empty(probabilities.shape[:2])
    best_nll = math.inf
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
                for i, ((first, second), pair) in enumerate(zip(summaries, pairs)):
                    for j in range(args.calibration_noise_draws):
                        posterior = fit_inducing_posterior(
                            kernel, first, second, parameters.observation_variance, noise_sd, rng
                        )
                        mean, variance = grid_moments(posterior, projection, prior_variance)
                        mean = mean + pair.private_mean
                        probabilities[i, j] = ndtr((mean - args.threshold) / np.sqrt(variance))
                        nlls[i, j] = integrated_predictive_nll(
                            pair.y_test, mean, variance + parameters.observation_variance, weights,
                        )

                mean_nll = float(np.mean(nlls))
                if math.isfinite(mean_nll) and mean_nll < best_nll:
                    best_nll = mean_nll
                    best = parameters
                    selected_probabilities = probabilities.copy()

    if not math.isfinite(best_nll):
        raise ValueError("No candidate produced finite predictive NLL during private calibration")
    cutoff, cutoff_iou = select_cutoff(selected_probabilities, labels, weights, args.c_values)
    return best, cutoff, best_nll, cutoff_iou


def score_posterior(
    pair: Pair,
    posterior: InducingPosterior,
    projection: GridProjection,
    prior_variance: float,
    observation_variance: float,
    cutoff: float,
    threshold: float,
    weights: np.ndarray,
    prior_residual: np.ndarray,
    inducing_draws: np.ndarray,
) -> dict[str, float]:
    mean, variance = grid_moments(posterior, projection, prior_variance)
    mean = mean + pair.private_mean
    probability = ndtr((mean - threshold) / np.sqrt(variance))

    inducing_factor = cholesky(posterior.covariance, lower=True)
    u = posterior.mean[:, None] + inducing_factor @ inducing_draws
    paths = prior_residual + projection.weights @ u + pair.private_mean
    path_ious = iou(paths.T >= threshold, pair.labels, weights)
    squared_error = (mean - pair.truth) ** 2
    return {
        "predictive_nll": float(integrated_predictive_nll(
            pair.y_test, mean, variance + observation_variance, weights,
        )),
        "probability_iou": float(iou(probability >= cutoff, pair.labels, weights)),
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
    threshold: float,
    mu: float,
    mc_paths: int,
    rng_privacy: np.random.Generator,
    rng_paths: np.random.Generator,
) -> tuple[list[dict], dict]:
    ell = hyperparameters.ell
    sigma = hyperparameters.sigma
    prior_variance = sigma**2
    observation_variance = hyperparameters.observation_variance
    projection = projection_on_grid(x_grid, inducing_grid, ell)
    kernel = prior_variance * projection.inducing_kernel
    sensitivity = joint_sensitivity(kernel)
    noise_sd = sensitivity / mu
    rows = []
    for i, pair in enumerate(pairs, start=1):
        first, second = inducing_summaries(pair, inducing_grid, ell, prior_variance)
        ordinary = fit_inducing_posterior(kernel, first, second, observation_variance)
        private = fit_inducing_posterior(kernel, first, second, observation_variance, noise_sd, rng_privacy)

        # Matheron's rule provides draws from p(f_grid | u) using a fresh
        # joint prior draw. Reuse the underlying normals for paired scores.
        prior_grid, prior_u = joint_exp_prior(x_grid, inducing_grid, ell, mc_paths, rng_paths)
        residual = sigma * (prior_grid - projection.weights @ prior_u)
        inducing_draws = rng_paths.standard_normal((inducing_grid.size, mc_paths))
        row = {"index": i, "pair_index": i - 1, "pair_seed": pair.seed, "extra_private_ridge": private.extra_ridge}
        for name, posterior in (("svgp", ordinary), ("dp_svgp", private)):
            row[name] = score_posterior(
                pair, posterior, projection, prior_variance, observation_variance,
                cutoff, threshold, weights, residual, inducing_draws,
            )
        row["predictive_nll_difference_vs_svgp"] = (
            row["dp_svgp"]["predictive_nll"] - row["svgp"]["predictive_nll"]
        )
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
    reference: ModuleType,
    x_grid: np.ndarray,
    inducing_grid: np.ndarray,
    weights: np.ndarray,
    mu: float,
    args: argparse.Namespace,
) -> dict:
    sigma_gen, sigma_xi = reference.generating_scales(args.nsr)
    exact_parameters = Hyperparameters(ell=args.ell_true, r=args.nsr, sigma=sigma_gen)

    # Match the seed namespaces of the 1D cutoff-validation and evaluation pools.
    public_seed = np.random.SeedSequence(args.seed + args.validation_seed_offset, spawn_key=(1,))
    test_seed = np.random.SeedSequence(args.seed, spawn_key=(2,))
    # Keep the original streams for sparse calibration noise, test privacy noise and paths.
    sparse_seed = np.random.SeedSequence(args.seed, spawn_key=(0,))
    _, _, privacy_seed, path_seed, calibration_seed = sparse_seed.spawn(5)
    privacy_rng = np.random.default_rng(privacy_seed)
    path_rng = np.random.default_rng(path_seed)

    public_pairs = draw_pairs(reference, args.n_public, x_grid, public_seed, args)
    centered_public = private_center_pairs(public_pairs, args.mean_epsilon, args.mean_bound,
                                           np.random.SeedSequence(args.seed, spawn_key=(71,)))
    if args.calibrate == "dp-svgp":
        calibration = calibrate_private(centered_public, x_grid, inducing_grid, weights, args, mu, calibration_seed)
    else:
        calibration = calibrate(centered_public, x_grid, inducing_grid, weights, args)
    parameters, cutoff, public_nll, public_iou = calibration

    exact_cutoff = float("nan")
    exact_public_iou = float("nan")
    exact_public_nlls = []
    if not args.skip_exact_baseline:
        exact_cutoff_grid = (
            np.linspace(0.0, 1.0, args.final_map_threshold_grid_size)
            if args.tune_final_thresholds
            else np.array([args.hard_set_cutoff])
        )
        exact_iou_sum = np.zeros_like(exact_cutoff_grid)
        exact_public_nlls = []
        for pair in public_pairs:
            probability, nll = exact_gp_prediction(reference, pair, x_grid, weights, exact_parameters, args.threshold)
            labels = pair.labels.astype(float)
            exact_iou_sum += reference._iou_curve_for_threshold_grid(
                scores=probability,
                pred_weights=weights,
                inter_weights=weights * labels,
                true_volume=float(np.dot(weights, labels)),
                threshold_grid=exact_cutoff_grid,
            )
            exact_public_nlls.append(nll)
        exact_cutoff, exact_public_iou = reference._choose_best_threshold(
            exact_cutoff_grid, exact_iou_sum / len(public_pairs), default_value=args.hard_set_cutoff,
        )

    test_pairs = draw_pairs(reference, args.n_test, x_grid, test_seed, args)
    centered_test = private_center_pairs(test_pairs, args.mean_epsilon, args.mean_bound,
                                         np.random.SeedSequence(args.seed, spawn_key=(72,)))
    rows, privacy = evaluate(
        centered_test, x_grid, inducing_grid, weights, parameters, cutoff, args.threshold,
        mu, args.mc_paths, privacy_rng, path_rng,
    )
    if not args.skip_exact_baseline:
        for pair, row in zip(test_pairs, rows):
            probability, predictive_nll = exact_gp_prediction(
                reference, pair, x_grid, weights, exact_parameters, args.threshold,
            )
            row["exact_gp"] = {
                "predictive_nll": predictive_nll,
                "probability_iou": reference.hard_set_iou(probability >= exact_cutoff, pair.labels, weights),
            }
            row["predictive_nll_difference_vs_exact_gp"] = row["dp_svgp"]["predictive_nll"] - predictive_nll
    privacy.update({"composition": "basic_adaptive_replace_one", "mean_epsilon": args.mean_epsilon,
                    "mean_delta": 0.0, "mean_clip_bound": args.mean_bound,
                    "mean_laplace_scale": 2 * args.mean_bound / (args.n_train * args.mean_epsilon),
                    "svgp_epsilon": args.epsilon - args.mean_epsilon, "svgp_delta": args.delta,
                    "combined_epsilon": args.epsilon, "combined_delta": args.delta})
    summaries = {
        method: {key: aggregate([row[method][key] for row in rows]) for key in rows[0][method]}
        for method in (("svgp", "dp_svgp") if args.skip_exact_baseline else ("svgp", "dp_svgp", "exact_gp"))
    }
    return {
        "response_model": "gaussian",
        "nsr": args.nsr,
        "sigma_gen": sigma_gen,
        "sigma_xi": sigma_xi,
        "training_response_clip": [-RESPONSE_BOUND, RESPONSE_BOUND],
        "private_response_centering": True,
        "selection_objective": "mean_pointwise_posterior_predictive_nll",
        "predictive_nll_target": "unclipped_noisy_heldout_responses",
        "hyperparameters": asdict(parameters),
        "observation_noise_sd": parameters.r * parameters.sigma,
        "cutoff": cutoff,
        "public_mean_predictive_nll": public_nll,
        "public_mean_probability_iou": public_iou,
        "exact_gp_calibration": None if args.skip_exact_baseline else {
            "hyperparameter_selection": "fixed_matched",
            "hyperparameters": asdict(exact_parameters),
            "cutoff": exact_cutoff,
            "public_mean_predictive_nll": float(np.mean(exact_public_nlls)),
            "public_mean_probability_iou": exact_public_iou,
        },
        "privacy": privacy,
        "test_summary": summaries,
        "paired_test_summary": {
            key: aggregate([row[key] for row in rows])
            for key in (("predictive_nll_difference_vs_svgp", "one_path_iou_gap") if args.skip_exact_baseline
                        else ("predictive_nll_difference_vs_svgp", "predictive_nll_difference_vs_exact_gp", "one_path_iou_gap"))
        },
        "test_pairs": rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exact-1d-script", type=Path,
        default=Path(__file__).with_name("gridsearch_1Dexp_excursion_set_nll.py"),
        help="exact 1D experiment file providing the shared pair sampler and matched GP scoring",
    )
    parser.add_argument(
        "--nsr", type=float, default=1.0,
        help="Gaussian noise-to-signal SD ratio sigma_xi / sigma_gen (default: %(default)s)",
    )
    parser.add_argument(
        "--n-inducing", type=int, default=10, help="size of the uniform inducing grid (default: %(default)s)"
    )
    parser.add_argument(
        "--calibrate", choices=("svgp", "dp-svgp"), default="svgp", help="fit used for public tuning"
    )
    parser.add_argument(
        "--calibration-noise-draws", type=int, default=32, help="DP fits per public pair and candidate"
    )
    parser.add_argument(
        "--n-public", type=int, default=10, help="public calibration pairs, corresponding to --n-validation-pairs in 1D",
    )
    parser.add_argument(
        "--n-test", type=int, default=100, help="held-out test pairs, corresponding to --n-eval-pairs in 1D",
    )
    parser.add_argument(
        "--n-train", type=int, default=100, help="training records per public and test pair (default: %(default)s)"
    )
    parser.add_argument("--n-target-grid", type=int, default=800)
    parser.add_argument("--ell-true", type=float, default=GENERATING_LENGTHSCALE)
    parser.add_argument("--threshold", type=float, default=0.0, help="latent excursion level")
    parser.add_argument("--target-reject", action="store_true", default=True, help="apply the 1D target rejection rule")
    parser.add_argument("--target-reject-volume-min", type=float, default=0.1)
    parser.add_argument("--target-reject-volume-max", type=float, default=0.9)
    parser.add_argument("--target-reject-max-components", type=int, default=13)
    parser.add_argument("--target-reject-min-component-width", type=float, default=0.0)
    parser.add_argument("--target-reject-min-mean-component-width", type=float, default=0.05)
    parser.add_argument("--target-reject-max-attempts", type=int, default=10000)
    parser.add_argument("--mc-paths", type=int, default=50, help="Monte Carlo draws of the one-path release")
    parser.add_argument("--epsilon", type=float, default=9.0)
    parser.add_argument("--delta", type=float, default=1e-3)
    parser.add_argument("--mean-epsilon", type=float, default=0.5)
    parser.add_argument("--mean-bound", type=float, default=1.0)
    parser.add_argument("--skip-exact-baseline", action="store_true",
                        help="skip expensive dense exact GP baseline; DP-SVGP results unaffected")
    '''
    parser.add_argument("--r-values", type=float, nargs="+", default=[0.1, 0.2, 0.5, 1.0, 1.5, 2.0, 2.5])
    parser.add_argument("--sigma-values", type=float, nargs="+", default=[0.1, 0.5, 0.75, 1.0])
    '''
    '''
    parser.add_argument(
        "--ell-model", type=float, nargs="+", default=[0.2, 0.25, 0.35, 0.5, 0.6, 0.75, 1.0]
    )
    '''
    #parser.add_argument("--ell-model", type=float, nargs="+", default=[0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.])
    parser.add_argument("--ell-model", type=float, nargs="+", default=[0.4,0.5,0.6,0.8,1.])
    parser.add_argument("--r-values", type=float, nargs="+", default=[0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.,1.1])
    parser.add_argument(
        "--sigma-values", type=float, nargs="+", default=[0.5,0.6,0.7,0.8,0.9,1,1.1],
        help="positive posterior scales for predictive NLL. Zero values are skipped",
    )
    
    parser.add_argument(
        "--c-values", type=float, nargs="+", default=np.linspace(0.05, 0.95, 19).tolist(),
        help="cutoff grid for SVGP and DP-SVGP",
    )
    parser.add_argument("--validation-seed-offset", type=int, default=10000000)
    parser.add_argument("--final-map-threshold-grid-size", type=int, default=101, help="exact GP cutoff grid size")
    parser.add_argument(
        "--tune-final-thresholds", action=argparse.BooleanOptionalAction, default=True,
        help="tune the matched exact GP probability cutoff",
    )
    parser.add_argument("--hard-set-cutoff", type=float, default=0.5, help="exact GP default and tie-break cutoff")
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
    if args.seed + args.validation_seed_offset < 0:
        parser.error("the sum of --seed and --validation-seed-offset must be nonnegative")
    if not math.isfinite(args.ell_true) or args.ell_true <= 0.0 or not math.isfinite(args.threshold):
        parser.error("require finite --ell-true > 0 and finite --threshold")
    if args.final_map_threshold_grid_size < 2 or not 0.0 <= args.hard_set_cutoff <= 1.0:
        parser.error("require --final-map-threshold-grid-size >= 2 and --hard-set-cutoff in [0, 1]")
    if not math.isfinite(args.epsilon) or args.epsilon <= 0.0 or not 0.0 < args.delta < 1.0:
        parser.error("require finite --epsilon > 0 and 0 < --delta < 1")
    if not (math.isfinite(args.mean_epsilon) and 0 < args.mean_epsilon < args.epsilon):
        parser.error("require 0 < --mean-epsilon < --epsilon")
    if not (math.isfinite(args.mean_bound) and args.mean_bound > 0):
        parser.error("require finite --mean-bound > 0")
    if not math.isfinite(args.nsr) or args.nsr < 0.0:
        parser.error("--nsr must be finite and nonnegative")
    if any(not 0.0 < value < 1.0 for value in args.c_values):
        parser.error("each --c-values value must be in (0, 1)")
    positive_grids = (("ell-model", args.ell_model), ("r-values", args.r_values), ("sigma-values", args.sigma_values))
    for name, values in positive_grids:
        if any(not math.isfinite(value) or value <= 0.0 for value in values):
            parser.error(f"each --{name} value must be finite and positive")
    return args


def main() -> None:
    args = parse_args()
    reference = load_exact_1d_script(args.exact_1d_script)
    x_grid = np.linspace(0.0, 1.0, args.n_target_grid)
    inducing_grid = np.linspace(0.0, 1.0, args.n_inducing)
    weights = reference.trapezoid_weights(x_grid)
    mu = gaussian_mu(args.epsilon - args.mean_epsilon, args.delta)
    print(f"Joint replace-one DP target: epsilon={args.epsilon:g}, delta={args.delta:g}")
    message = (
        f"NSR={args.nsr:g} | {args.n_train} training records per pair | {args.n_inducing} inducing points"
        f" | tuning {args.calibrate} by predictive NLL on {args.n_public} public pairs"
    )
    if args.calibrate == "dp-svgp":
        message += f" with {args.calibration_noise_draws} noise draws each"
    print(message, flush=True)
    result = run_condition(reference, x_grid, inducing_grid, weights, mu, args)
    h = result["hyperparameters"]
    print(
        f"  ell={h['ell']:g} r={h['r']:g} sigma={h['sigma']:g} C={result['cutoff']:g}"
        f" | public mean predictive NLL={result['public_mean_predictive_nll']:.4f}"
        f" | public mean cutoff IoU={result['public_mean_probability_iou']:.4f}"
    )
    exact = result["exact_gp_calibration"]
    if not args.skip_exact_baseline:
        h = exact["hyperparameters"]
        print(
        f"  Matched exact GP ell={h['ell']:g} r={h['r']:g} sigma={h['sigma']:g} C={exact['cutoff']:g}"
        f" | public mean predictive NLL={exact['public_mean_predictive_nll']:.4f}"
        f" | public mean cutoff IoU={exact['public_mean_probability_iou']:.4f}"
    )
    print(f"  Test scores over {args.n_test} pairs")
    test_summary = result["test_summary"]
    for method, label in ((("svgp", "SVGP"), ("dp_svgp", "DP-SVGP")) if args.skip_exact_baseline else (("svgp", "SVGP"), ("dp_svgp", "DP-SVGP"), ("exact_gp", "Exact GP"))):
        scores = test_summary[method]
        nll = scores["predictive_nll"]
        print(
            f"    {label} median predictive NLL {nll['median']:.4f}"
            f" | mean {nll['mean']:.4f} | SD {nll['sd']:.4f}"
            f" | IQR [{nll['q1']:.4f}, {nll['q3']:.4f}]"
        )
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
    print("  Paired predictive NLL differences in nats")
    for key, baseline in (
        ("predictive_nll_difference_vs_exact_gp", "matched exact GP"),
        ("predictive_nll_difference_vs_svgp", "SVGP"),
    ):
        if key not in paired:
            continue
        stats = paired[key]
        print(
            f"    DP-SVGP minus {baseline} | median {stats['median']:.4f}"
            f" | mean {stats['mean']:.4f} | SD {stats['sd']:.4f}"
            f" | IQR [{stats['q1']:.4f}, {stats['q3']:.4f}]"
        )
    print(f"  Paired median one-path IoU gap vs SVGP {paired['one_path_iou_gap']['median']:+.4f}")
    if result["privacy"]["extra_ridge_count"]:
        print(f"  Noisy-matrix repair used on {result['privacy']['extra_ridge_count']} test pairs")

    if args.out is not None:
        settings = {key: value for key, value in vars(args).items() if key != "out"}
        settings["exact_1d_script"] = str(args.exact_1d_script)
        report = {"settings": settings, "inducing_grid": inducing_grid.tolist(), "results": [result]}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
