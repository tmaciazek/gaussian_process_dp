#!/usr/bin/env python3
"""Honkela–Melkas DP-SVGP baseline for the 2D pollution-plume experiment.

Keep run_honkela_melkas_exp1d_paired.py and
run_2d_excursion_gp_private_sigmoid_smoothed_nll.py (with its original
dependencies) alongside this script, or supply their paths.

The runner looks up the grid-search summary matching the configuration in
excursion_2d_population_nll_results. Use --hyperparams-json PATH to choose a
file explicitly or --hyperparams-json none to use simulation flags and
defaults. Pass --evaluation-json the fixed-hyperparameter summary to
reproduce its test worlds, including any command-line overrides. Explicit
data settings here apply to both splits.

One private fit per held-out world provides both the predictive distribution
and the smoothed paths for the excursion metrics. All random streams are
seeded for the synthetic experiment.
"""

import argparse
import importlib.util
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky
from scipy.special import ndtr


EXACT_2D_SCRIPT = "run_2d_excursion_gp_private_sigmoid_smoothed_nll.py"
SVGP_1D_SCRIPT = "run_honkela_melkas_exp1d_paired.py"
DEFAULT_N_PUBLIC = 30
DEFAULT_EPSILON = 9.0

PLUME_DEFAULTS = {
    "reference_grid_size": 180,
    "latent_K": 2,
    "min_width": 0.20,
    "max_width": 0.35,
    "anisotropy_max": 1.4,
    "background_strength": 0.0,
    "nonlinearity": "sigmoid",
    "sigmoid_gamma": 5.0,
    "sigmoid_center_quantile": 0.65,
}
DATA_DEFAULTS = {
    **PLUME_DEFAULTS,
    "n_data": 400,
    "nsr": 1.0,
    "latent_seed": 0,
    "data_seed": 1,
    "grid_size": 80,
    "threshold_fraction": 0.5,
}
PATH_DEFAULTS = {
    "path_grid_size": 40,
    "path_smoothing_sigma": 2.0,
    "path_smoothing_truncate": 3.0,
}


@dataclass(frozen=True)
class WorldPool:
    worlds: list
    X_eval: np.ndarray
    y_test: np.ndarray
    labels: np.ndarray
    threshold: float
    X_path_grid: np.ndarray | None = None
    path_labels: np.ndarray | None = None


def load_script(path, filename, flag):
    """Import a reference script without running its command-line entry point."""
    if path is None:
        beside_runner = Path(__file__).with_name(filename)
        path = beside_runner if beside_runner.is_file() else Path(filename)
    path = path.absolute()
    if not path.is_file():
        raise FileNotFoundError(f"Could not find {path}. Set {flag} to the script path.")
    spec = importlib.util.spec_from_file_location(Path(filename).stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


def read_summary(path):
    if path is None:
        return {}
    with path.open(encoding="utf-8") as stream:
        summary = json.load(stream)
    if not isinstance(summary, dict) or not isinstance(summary.get("args"), dict):
        raise ValueError(f"{path} does not contain saved experiment arguments.")
    return summary


def resolve_grid_search_summary(args, base, fixed):
    if args.hyperparams_json is not None:
        return None if str(args.hyperparams_json).lower() == "none" else args.hyperparams_json

    results_dir = Path(base.DEFAULT_OUTPUT_DIR)
    results_dirs = (results_dir, Path(__file__).resolve().parent / results_dir)
    saved_path = fixed.get("loaded_hyperparams_json")
    if saved_path:
        recorded = Path(saved_path)
        parent = args.evaluation_json.parent
        options = (
            recorded, parent / recorded, parent / recorded.name,
            *(folder / recorded.name for folder in results_dirs),
        )
        for path in options:
            if path.is_file():
                return path
        raise FileNotFoundError(
            f"The fixed summary refers to {recorded}. Set --hyperparams-json to its current path."
        )

    config = dict(DATA_DEFAULTS)
    for key in ("n_data", "nsr", "grid_size", "latent_seed", "data_seed"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    n_reps = args.n_public if args.n_public is not None else DEFAULT_N_PUBLIC
    epsilon = args.epsilon if args.epsilon is not None else fixed.get("args", {}).get("epsilon0", DEFAULT_EPSILON)
    # Match the filename written by the 2D grid search, including :g formatting.
    filename = (
        f"pop_nreps{n_reps}_n{config['n_data']}_NSR{config['nsr']:g}_eps{epsilon:g}"
        f"_grid{config['grid_size']}_lseed{config['latent_seed']}_dseed{config['data_seed']}_summary.json"
    )
    for folder in results_dirs:
        path = folder / filename
        if path.is_file():
            return path
    print(f"No grid-search summary found for {filename}. Using validation flags and defaults.")
    return None


def experiment_settings(args, base):
    fixed = read_summary(args.evaluation_json)
    if fixed and "n_worlds" not in fixed["args"]:
        raise ValueError(f"{args.evaluation_json} is not a fixed-hyperparameter Monte Carlo summary.")
    search_path = resolve_grid_search_summary(args, base, fixed)
    search = read_summary(search_path)
    if search and search.get("selection_objective") != base.SELECTION_OBJECTIVE:
        raise ValueError(f"{search_path} is not a 2D predictive NLL grid-search summary.")

    search_args = search.get("args", {})
    fixed_args = fixed.get("args", {})
    validation = {}
    test = {}
    for key, default in DATA_DEFAULTS.items():
        value = getattr(args, key)
        validation[key] = search_args.get(key, default) if value is None else value
        test[key] = fixed_args.get(key, validation[key]) if value is None else value
    validation["n_reps"] = (
        args.n_public if args.n_public is not None else search_args.get("n_reps", DEFAULT_N_PUBLIC)
    )
    test["n_worlds"] = args.n_test if args.n_test is not None else fixed_args.get("n_worlds", 1000)
    test["n_paths"] = args.mc_paths if args.mc_paths is not None else fixed_args.get("n_paths", 50)
    test["path_seed"] = args.path_seed if args.path_seed is not None else fixed_args.get("path_seed", 123)
    for key, default in PATH_DEFAULTS.items():
        value = getattr(args, key)
        test[key] = fixed_args.get(key, search_args.get(key, default)) if value is None else value

    epsilon = args.epsilon
    if epsilon is None:
        epsilon = fixed_args.get("epsilon0", search_args.get("epsilon0", DEFAULT_EPSILON))
    delta = args.delta
    if delta is None:
        delta = fixed_args.get("delta", search_args.get("delta"))
    if delta is None and test["n_data"] >= 2:
        delta = test["n_data"] ** (-1.1)

    public = search.get("public", {})
    exact = dict(public.get("best_hyperparameters") or {})
    exact["cutoff"] = (public.get("population_threshold") or {}).get("C")
    for key, source in (("ell", "public_ell"), ("r", "public_r"),
                        ("sigma", "public_sigma"), ("cutoff", "public_C")):
        if source in fixed_args:
            exact[key] = fixed_args[source]
    exact_keys = ("ell", "r", "sigma", "cutoff")
    if all(exact.get(key) is not None for key in exact_keys):
        exact = {key: exact[key] for key in exact_keys}
    else:
        exact = None

    settings = {
        "validation": validation,
        "test": test,
        "epsilon": epsilon,
        "delta": delta,
        "hyperparams_json": str(search_path.absolute()) if search_path is not None else None,
        "evaluation_json": str(args.evaluation_json.absolute()) if args.evaluation_json is not None else None,
    }
    return settings, exact


def validate_settings(settings, base):
    for split in ("validation", "test"):
        data = settings[split]
        base.generating_scales(data["nsr"])
        if min(data["n_data"], data["grid_size"], data["reference_grid_size"]) < 2:
            raise ValueError(f"{split} requires at least two training records and grid points per side.")
        if min(data["latent_seed"], data["data_seed"], data["latent_K"]) < 0:
            raise ValueError(f"{split} latent/data seeds and latent K must be nonnegative.")
        if not 0.0 < data["threshold_fraction"] < 1.0:
            raise ValueError(f"{split} threshold fraction must lie in (0, 1).")
    test = settings["test"]
    if min(settings["validation"]["n_reps"], test["n_worlds"], test["n_paths"]) < 1:
        raise ValueError("Validation world, test world, and path counts must be positive.")
    if test["path_grid_size"] < 2 or test["path_seed"] < 0:
        raise ValueError("Use a path grid size of at least 2 and a nonnegative path seed.")
    if not math.isfinite(test["path_smoothing_sigma"]) or test["path_smoothing_sigma"] < 0:
        raise ValueError("Path smoothing sigma must be finite and nonnegative.")
    if not math.isfinite(test["path_smoothing_truncate"]) or test["path_smoothing_truncate"] <= 0:
        raise ValueError("Path smoothing truncate must be finite and positive.")
    if not math.isfinite(settings["epsilon"]) or settings["epsilon"] <= 0 or not 0 < settings["delta"] < 1:
        raise ValueError("Require finite epsilon > 0 and 0 < delta < 1.")


def draw_worlds(base, settings, validation):
    """Use the source experiment's simulator and its split-specific seeds."""
    latent_seed = settings["latent_seed"]
    data_seed = settings["data_seed"]
    response_spawn_key = (1,)
    count = settings["n_reps"] if validation else settings["n_worlds"]
    if not validation:
        # Fixed-hyperparameter summary uses independent evaluation worlds.
        latent_seed = np.random.SeedSequence(latent_seed, spawn_key=(2,))
        data_seed = np.random.SeedSequence(data_seed, spawn_key=(3,))
        response_spawn_key = (4,)
    fields, worlds = base.sample_population_worlds(
        n_reps=count, n_data=settings["n_data"], nsr=settings["nsr"],
        latent_seed=latent_seed, data_seed=data_seed,
        **{key: settings[key] for key in PLUME_DEFAULTS},
    )
    X_grid = base.make_unit_square_grid(settings["grid_size"])[-1]
    F = base.to_signed_latent(fields(X_grid)).reshape(count, -1)
    amplitude, sigma_xi = base.generating_scales(settings["nsr"])
    y_test = base.sample_test_responses(
        amplitude * F, sigma_xi, np.random.SeedSequence(settings["data_seed"], spawn_key=response_spawn_key),
    )
    latent_threshold = 2.0 * settings["threshold_fraction"] - 1.0
    X_path = path_labels = None
    if not validation:
        X_path = base.make_unit_square_grid(settings["path_grid_size"])[-1]
        F_path = base.to_signed_latent(fields(X_path)).reshape(count, -1)
        path_labels = F_path >= latent_threshold
    return WorldPool(
        worlds, X_grid.reshape(-1, 2), y_test, F >= latent_threshold, amplitude * latent_threshold,
        X_path, path_labels,
    )


def joint_sensitivity(axis, ell, sigma, response_bound):
    """Bound the joint replace-one sensitivity of the two inducing summaries.

    The scaled feature vector is k_Zx. By the Euclidean/L1 inequality,
    its squared norm is bounded by sigma**4 times the product of two
    one-dimensional sums of exp(-sqrt(2) * |x-z| / ell). Each sum is
    convex between knots and decreases away from the grid, so each
    supremum is achieved at a knot. This bounds every point of the square.
    """
    offsets = np.abs(axis[:, None] - axis[None, :])
    axis_max = float(np.max(np.sum(np.exp(-math.sqrt(2.0) * offsets / ell), axis=0)))
    radius_sq = sigma**4 * axis_max**2
    bound_sq_y = response_bound**2
    # Maximise the bound over the absolute inner product of two features.
    # Packed symmetric matrices scale off-diagonals by sqrt(2), giving the
    # Frobenius norm in the joint squared sensitivity.
    inner = min(radius_sq, bound_sq_y / 2.0)
    return math.sqrt(2.0 * (radius_sq**2 - inner**2 + bound_sq_y * (radius_sq + inner)))


def projection_on_grid(base, svgp, X, Z, ell):
    kernel = base.exponential_kernel(Z, Z, ell)
    cross = base.exponential_kernel(Z, X, ell)
    weights = cho_solve(cho_factor(kernel, lower=True), cross).T
    residual_variance = np.maximum(1.0 - np.sum(weights * cross.T, axis=1), 0.0)
    return svgp.GridProjection(kernel, weights, residual_variance)


def unit_summaries(base, world, Z, ell):
    features = base.exponential_kernel(Z, world.X_train, ell)
    return features @ world.y_train, features @ features.T


def score_validation(base, svgp, pool, projection, summaries, params, noise_sd, seed, draws, keep_maps=False):
    rng = np.random.default_rng(seed)
    variance_scale = params.sigma**2
    scaled_kernel = variance_scale * projection.inducing_kernel
    nlls = np.empty((len(summaries), draws))
    maps = np.empty(nlls.shape + (len(pool.X_eval),)) if keep_maps else None
    for i, (a, b) in enumerate(summaries):
        first = variance_scale * a
        second = variance_scale**2 * b
        for j in range(draws):
            posterior = svgp.fit_inducing_posterior(
                scaled_kernel, first, second, params.observation_variance, noise_sd, rng,
            )
            mean, variance = svgp.grid_moments(posterior, projection, variance_scale)
            nlls[i, j] = base.mean_predictive_nll(pool.y_test[i], mean, variance / variance_scale,
                                                  params.r, params.sigma)
            if maps is not None:
                maps[i, j] = ndtr((mean - pool.threshold) / np.sqrt(variance))
    return float(nlls.mean()), maps


def calibrate(base, svgp, pool, Z, axis, args, mu, noise_seed):
    private_tuning = args.calibrate == "dp-svgp"
    draws = args.calibration_noise_draws if private_tuning else 1
    best = None
    best_nll = math.inf
    for ell_index, ell in enumerate(args.ell_model, start=1):
        projection = projection_on_grid(base, svgp, pool.X_eval, Z, ell)
        summaries = [unit_summaries(base, world, Z, ell) for world in pool.worlds]
        for sigma in args.sigma_values:
            noise_sd = joint_sensitivity(axis, ell, sigma, base.TRAIN_RESPONSE_BOUND) / mu if private_tuning else 0.0
            for r in args.r_values:
                params = svgp.Hyperparameters(ell, r, sigma)
                # Recreate the same standardized draws for each candidate.
                nll, _ = score_validation(
                    base, svgp, pool, projection, summaries, params, noise_sd, noise_seed, draws,
                )
                if math.isfinite(nll) and nll < best_nll:
                    best_nll = nll
                    best = params
        print(f"  [validation {ell_index}/{len(args.ell_model)}] ell={ell:g} | best NLL {best_nll:.6f}", flush=True)
    if best is None:
        raise ValueError("No hyperparameter candidate produced finite public predictive NLL.")

    projection = projection_on_grid(base, svgp, pool.X_eval, Z, best.ell)
    summaries = [unit_summaries(base, world, Z, best.ell) for world in pool.worlds]
    noise_sd = joint_sensitivity(axis, best.ell, best.sigma, base.TRAIN_RESPONSE_BOUND) / mu if private_tuning else 0.0
    _, maps = score_validation(
        base, svgp, pool, projection, summaries, best, noise_sd, noise_seed, draws, keep_maps=True,
    )
    cutoff_stats = base.choose_population_probability_threshold_by_iou(
        maps.reshape(-1, len(pool.X_eval)), np.repeat(pool.labels, draws, axis=0),
        C_grid=np.asarray(args.c_values) if args.c_values is not None else None,
    )
    return best, cutoff_stats["C"], best_nll, cutoff_stats["mean_iou"]


def path_residual_factor(base, projection, X_path, Z, ell):
    """Factor the unit-scale conditional covariance of the path given u."""
    cross = base.exponential_kernel(X_path, Z, ell)
    free = np.all(cross < 1.0, axis=1)
    # At shared knots the conditional residual is exactly zero.
    X_free = X_path[free]
    covariance = base.exponential_kernel(X_free, X_free, ell)
    covariance -= projection.weights[free] @ cross[free].T
    covariance = 0.5 * (covariance + covariance.T)
    try:
        factor = cholesky(covariance, lower=True)
    except np.linalg.LinAlgError:
        covariance.flat[::len(X_free) + 1] += 1e-10
        factor = cholesky(covariance, lower=True)
    return free, factor


def score_test_fit(base, svgp, pool, i, posterior, eval_projection, path_projection, params, cutoff, test,
                   residual, z_inducing):
    variance_scale = params.sigma**2
    mean, variance = svgp.grid_moments(posterior, eval_projection, variance_scale)
    predictive_nll = base.mean_predictive_nll(pool.y_test[i], mean, variance / variance_scale,
                                               params.r, params.sigma)
    probabilities = ndtr((mean - pool.threshold) / np.sqrt(variance))
    inducing_paths = posterior.mean[:, None] + cholesky(posterior.covariance, lower=True) @ z_inducing
    paths = (residual + path_projection.weights @ inducing_paths).T
    side = test["path_grid_size"]
    smoothed = base.smooth_path_grids(
        paths.reshape(-1, side, side), test["path_smoothing_sigma"], test["path_smoothing_truncate"],
    )
    path_ious = [
        base.iou_score(path.ravel() >= pool.threshold, pool.path_labels[i]) for path in smoothed
    ]
    return {
        "predictive_nll": float(predictive_nll),
        "probability_iou": float(base.iou_score(probabilities >= cutoff, pool.labels[i])),
        "one_path_iou": float(np.mean(path_ious)),
        "one_path_iou_sd": float(np.std(path_ious, ddof=1)) if len(path_ious) > 1 else 0.0,
    }


def exact_gp_scores(base, pool, i, config):
    world = pool.worlds[i]
    ell, r, sigma = (config[key] for key in ("ell", "r", "sigma"))
    mean, variance = base.gp_posterior_mean_and_var_diag(world.X_train, world.y_train, pool.X_eval, ell, r)
    if mean is None:
        raise np.linalg.LinAlgError(f"Exact GP factorization failed on test world {i + 1}.")
    probabilities = base.posterior_excursion_probability(mean, variance, sigma, pool.threshold)
    return {
        "predictive_nll": float(base.mean_predictive_nll(pool.y_test[i], mean, variance, r, sigma)),
        "probability_iou": float(base.iou_score(probabilities >= config["cutoff"], pool.labels[i])),
    }


def evaluate(base, svgp, pool, Z, axis, params, cutoff, mu, settings, exact, args):
    test = settings["test"]
    X_path = pool.X_path_grid.reshape(-1, 2)
    eval_projection = projection_on_grid(base, svgp, pool.X_eval, Z, params.ell)
    path_projection = projection_on_grid(base, svgp, X_path, Z, params.ell)
    free, residual_factor = path_residual_factor(base, path_projection, X_path, Z, params.ell)
    sensitivity = joint_sensitivity(axis, params.ell, params.sigma, base.TRAIN_RESPONSE_BOUND)
    noise_sd = sensitivity / mu
    rng_privacy = np.random.default_rng(np.random.SeedSequence(args.seed, spawn_key=(1,)))
    rng_paths = np.random.default_rng(test["path_seed"])
    draws = test["n_paths"]
    scale = params.sigma**2
    scaled_kernel = scale * eval_projection.inducing_kernel
    rows = []
    for i, world in enumerate(pool.worlds):
        first, second = unit_summaries(base, world, Z, params.ell)
        first *= scale
        second *= scale**2
        ordinary = svgp.fit_inducing_posterior(scaled_kernel, first, second, params.observation_variance)
        private = svgp.fit_inducing_posterior(
            scaled_kernel, first, second, params.observation_variance, noise_sd, rng_privacy,
        )
        # Common normals for the paired path scores. All DP paths for this
        # world are post-processing of the same perturbed summaries.
        residual = np.zeros((len(X_path), draws))
        residual[free] = params.sigma * (residual_factor @ rng_paths.standard_normal((free.sum(), draws)))
        z_inducing = rng_paths.standard_normal((len(Z), draws))
        row = {"world_index": i, "extra_private_ridge": private.extra_ridge}
        for name, posterior in (("svgp", ordinary), ("dp_svgp", private)):
            row[name] = score_test_fit(base, svgp, pool, i, posterior, eval_projection, path_projection,
                                       params, cutoff, test, residual, z_inducing)
        row["predictive_nll_difference_vs_svgp"] = (
            row["dp_svgp"]["predictive_nll"] - row["svgp"]["predictive_nll"]
        )
        row["one_path_iou_gap_vs_svgp"] = row["svgp"]["one_path_iou"] - row["dp_svgp"]["one_path_iou"]
        if exact is not None:
            row["exact_gp"] = exact_gp_scores(base, pool, i, exact)
            row["predictive_nll_difference_vs_exact_gp"] = (
                row["dp_svgp"]["predictive_nll"] - row["exact_gp"]["predictive_nll"]
            )
        rows.append(row)
        if args.progress_every > 0 and (i == 0 or (i + 1) % args.progress_every == 0):
            print(f"  [test {i + 1}/{len(pool.worlds)}]", flush=True)
    privacy = {
        "epsilon": settings["epsilon"],
        "delta": settings["delta"],
        "adjacency": "replace_one",
        "replace_one_sensitivity_bound": sensitivity,
        "gaussian_mu": mu,
        "moment_noise_sd": noise_sd,
        "extra_ridge_count": sum(row["extra_private_ridge"] > 0.0 for row in rows),
    }
    return rows, privacy


def summarize(svgp, rows):
    method_names = [key for key in ("svgp", "dp_svgp", "exact_gp") if key in rows[0]]
    test = {
        name: {metric: svgp.aggregate([row[name][metric] for row in rows]) for metric in rows[0][name]}
        for name in method_names
    }
    paired = {
        metric: svgp.aggregate([row[metric] for row in rows])
        for metric in ("predictive_nll_difference_vs_svgp", "predictive_nll_difference_vs_exact_gp",
                       "one_path_iou_gap_vs_svgp")
        if metric in rows[0]
    }
    return test, paired


def format_score(stats):
    return (
        f"{stats['median']:.4f} | mean {stats['mean']:.4f} | SD {stats['sd']:.4f}"
        f" | IQR [{stats['q1']:.4f}, {stats['q3']:.4f}]"
    )


def print_scores(test, paired, count):
    print(f"Test scores over {count} paired worlds")
    for name, label in (("svgp", "SVGP"), ("dp_svgp", "DP-SVGP"), ("exact_gp", "Public exact GP")):
        if name not in test:
            continue
        scores = test[name]
        print(f"  {label} median predictive NLL {format_score(scores['predictive_nll'])}")
        print(f"    Cutoff IoU median {format_score(scores['probability_iou'])}")
        if "one_path_iou" in scores:
            print(f"    Smoothed one-path IoU median {format_score(scores['one_path_iou'])}")
            print(f"    Median within-world path IoU SD {scores['one_path_iou_sd']['median']:.4f}")
    print("Paired test NLL differences in nats")
    for metric, label in (("predictive_nll_difference_vs_svgp", "SVGP"),
                          ("predictive_nll_difference_vs_exact_gp", "public exact GP")):
        if metric in paired:
            print(f"  DP-SVGP minus {label} | median {format_score(paired[metric])}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inducing-grid-size", "--n-inducing-side", type=int, required=True,
                        help="number of uniformly spaced inducing points per side of the unit square")
    parser.add_argument("--exact-2d-script", type=Path, help=f"path to {EXACT_2D_SCRIPT}")
    parser.add_argument("--svgp-1d-script", type=Path, help=f"path to {SVGP_1D_SCRIPT}")
    parser.add_argument(
        "--hyperparams-json", type=Path,
        help="override automatic grid-search summary lookup, or pass 'none' to disable it",
    )
    parser.add_argument("--evaluation-json", type=Path, help="fixed-hyperparameter Monte Carlo summary JSON")
    parser.add_argument("--n-public", "--n-reps", type=int, help="number of validation worlds")
    parser.add_argument("--n-test", "--n-worlds", type=int, default=200, help="number of test worlds")
    parser.add_argument("--n-data", "--n-train", type=int, help="training records per world")
    parser.add_argument("--mc-paths", "--n-paths", type=int, help="posterior paths per test world")
    parser.add_argument("--nsr", type=float, help="Gaussian noise-to-signal SD ratio for both splits")
    parser.add_argument("--grid-size", type=int)
    parser.add_argument("--reference-grid-size", type=int)
    parser.add_argument("--path-grid-size", type=int)
    parser.add_argument("--latent-seed", type=int)
    parser.add_argument("--data-seed", type=int)
    parser.add_argument("--path-seed", type=int)
    parser.add_argument("--latent-K", type=int)
    parser.add_argument("--min-width", type=float)
    parser.add_argument("--max-width", type=float)
    parser.add_argument("--anisotropy-max", type=float)
    parser.add_argument("--background-strength", type=float)
    parser.add_argument("--nonlinearity", choices=("identity", "sigmoid"))
    parser.add_argument("--sigmoid-gamma", type=float)
    parser.add_argument("--sigmoid-center-quantile", type=float)
    parser.add_argument("--threshold-fraction", type=float)
    parser.add_argument("--path-smoothing-sigma", type=float)
    parser.add_argument("--path-smoothing-truncate", type=float)
    parser.add_argument("--calibrate", choices=("svgp", "dp-svgp"), default="dp-svgp")
    parser.add_argument("--calibration-noise-draws", type=int, default=8,
                        help="private fits per validation world and candidate (default: %(default)s)")
    parser.add_argument("--ell-model", nargs="+", default=["0.1,0.2,0.3,0.4,0.5"])
    parser.add_argument("--r-values", nargs="+", default=["0.05,0.1,0.2,0.4,0.5,0.6,1"])
    parser.add_argument("--sigma-values", nargs="+", default=["0.5,0.65,0.8,0.9,1.,1.1"])
    parser.add_argument("--c-values", type=float, nargs="+", help="candidate probability cutoffs (default: 2D grid)")
    parser.add_argument("--epsilon", "--epsilon0", "--epsilon-threshold", type=float)
    parser.add_argument("--delta", type=float)
    parser.add_argument("--seed", type=int, default=0, help="seed for the two synthetic privacy-noise streams")
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--out", "--output-json", type=Path, help="write per-world and aggregate results to JSON")
    args = parser.parse_args()
    if min(args.inducing_grid_size, args.calibration_noise_draws) < 1 or args.seed < 0:
        parser.error("Inducing side size and calibration draws must be positive, and seed must be nonnegative.")
    if args.c_values is not None and any(not 0 < c < 1 for c in args.c_values):
        parser.error("Probability cutoff candidates must lie in (0, 1).")
    return parser, args


def main():
    parser, args = parse_args()
    try:
        base = load_script(args.exact_2d_script, EXACT_2D_SCRIPT, "--exact-2d-script")
        svgp = load_script(args.svgp_1d_script, SVGP_1D_SCRIPT, "--svgp-1d-script")
        settings, exact = experiment_settings(args, base)
        validate_settings(settings, base)
        for key in ("ell_model", "r_values", "sigma_values"):
            setattr(args, key, base.parse_positive_grid(getattr(args, key)))
    except (OSError, ImportError, ValueError) as exc:
        parser.error(str(exc))

    side = args.inducing_grid_size
    if side == 1:
        axis = np.array([0.5])
        Z = np.array([[0.5, 0.5]])
    else:
        axis, _, _, _, grid = base.make_unit_square_grid(side)
        Z = grid.reshape(-1, 2)
    validation, test = settings["validation"], settings["test"]
    mu = svgp.gaussian_mu(settings["epsilon"], settings["delta"])
    if settings["hyperparams_json"] is not None:
        print(f"Loaded grid-search summary from {settings['hyperparams_json']}")
    print(f"Joint replace-one DP target: epsilon={settings['epsilon']:g}, delta={settings['delta']:.6g}")
    print(f"Inducing grid: {side} x {side} ({len(Z)} inducing points)")
    print(f"Validation: {validation['n_reps']} worlds, {validation['n_data']} training records each, "
          f"NSR={validation['nsr']:g}, grid {validation['grid_size']} x {validation['grid_size']}", flush=True)
    calibration_pool = draw_worlds(base, validation, validation=True)
    tuning_message = f"Tuning {args.calibrate} by public predictive NLL"
    if args.calibrate == "dp-svgp":
        tuning_message += f" with {args.calibration_noise_draws} noise draws per world and candidate"
    print(tuning_message, flush=True)
    noise_seed = np.random.SeedSequence(args.seed, spawn_key=(0,))
    params, cutoff, public_nll, public_iou = calibrate(base, svgp, calibration_pool, Z, axis, args, mu, noise_seed)
    print(f"  ell={params.ell:g} r={params.r:g} sigma={params.sigma:g} C={cutoff:g}"
          f" | public mean predictive NLL={public_nll:.4f} | public mean cutoff IoU={public_iou:.4f}")
    del calibration_pool

    print(f"Test: {test['n_worlds']} worlds, {test['n_data']} training records each, NSR={test['nsr']:g}, "
          f"grid {test['grid_size']} x {test['grid_size']}, {test['n_paths']} paths per world", flush=True)
    test_pool = draw_worlds(base, test, validation=False)
    rows, privacy = evaluate(base, svgp, test_pool, Z, axis, params, cutoff, mu, settings, exact, args)
    test_summary, paired_summary = summarize(svgp, rows)
    print_scores(test_summary, paired_summary, test["n_worlds"])

    if args.out is not None:
        for key in ("calibrate", "calibration_noise_draws", "ell_model", "r_values", "sigma_values",
                    "c_values", "inducing_grid_size", "seed"):
            settings[key] = getattr(args, key)
        settings["exact_2d_script"] = base.__file__
        settings["svgp_1d_script"] = svgp.__file__
        report = {
            "settings": settings,
            "inducing_grid": Z.tolist(),
            "results": [{
                "nsr": test["nsr"],
                "selection_objective": base.SELECTION_OBJECTIVE,
                "predictive_nll_target": "unclipped_noisy_test_responses",
                "training_clip_amplitude": base.TRAIN_RESPONSE_BOUND,
                "hyperparameters": asdict(params),
                "observation_noise_sd": params.r * params.sigma,
                "cutoff": cutoff,
                "public_mean_predictive_nll": public_nll,
                "public_mean_probability_iou": public_iou,
                "exact_gp": exact,
                "test_signal_threshold": test_pool.threshold,
                "privacy": privacy,
                "test_summary": test_summary,
                "paired_test_summary": paired_summary,
                "test_pairs": rows,
            }],
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
