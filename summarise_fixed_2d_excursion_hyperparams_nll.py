#!/usr/bin/env python3
"""
Evaluate fixed public/private GP hyperparameters on synthetic 2D
excursion-set worlds, reporting predictive NLL and IoU.

This script does not run a grid search. It assumes that the best public and
private hyperparameters are already known, then draws many independent
(f_*, D)-pairs independently of the search and prints median [IQR] statistics.

The public and private 1-path metrics use the same processing:
    posterior sample path -> Gaussian smoothing -> threshold -> IoU.

Place this file next to:
    run_2d_excursion_gp_private_sigmoid_smoothed_nll.py
    synthetic_pollution_utils.py
    dp_utils.py with the unit-diagonal mean refinements
"""

import argparse
import json
import os
import sys
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import gaussian_filter

try:
    import dp_utils as DP
except ImportError as exc:
    raise ImportError(
        "Could not import dp_utils.py. Place the tightened dp_utils.py in the "
        "same directory as this script."
    ) from exc

import run_2d_excursion_gp_private_sigmoid_smoothed_nll as base


REQUIRED_DP_ACCOUNTANT_VERSION = "tight-rdp-2026-11-spectral"
'''
if (
    getattr(DP, "ACCOUNTANT_VERSION", None) != REQUIRED_DP_ACCOUNTANT_VERSION
    or not callable(getattr(DP, "rdp_bound_components", None))
):
    raise ImportError(
        "Place the updated dp_utils.py with the unit-diagonal mean "
        "refinements beside this script (or on PYTHONPATH)."
    )
'''
# ---------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------


def median_iqr(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan, np.nan, np.nan
    return (
        float(np.median(x)),
        float(np.quantile(x, 0.25)),
        float(np.quantile(x, 0.75)),
    )


def fmt_scalar(x, digits=3):
    if x is None or not np.isfinite(x):
        return "nan"
    if abs(x) >= 100:
        return f"{x:.1f}"
    if abs(x) >= 10:
        return f"{x:.2f}"
    return f"{x:.{digits}f}"


def fmt_med_iqr(x, digits=3, suffix=""):
    med, q25, q75 = median_iqr(x)
    return (
        f"{fmt_scalar(med, digits)}{suffix} "
        f"[{fmt_scalar(q25, digits)}{suffix},{fmt_scalar(q75, digits)}{suffix}]"
    )


def print_bash_table(rows):
    col1 = max(len(r[0]) for r in rows + [("Metric", "")])
    col2 = max(len(r[1]) for r in rows + [("", "median [IQR]")])

    sep = "-" * (col1 + col2 + 5)
    print()
    print(sep)
    print(f"{'Metric':<{col1}} | {'median [IQR]':>{col2}}")
    print(sep)
    for name, value in rows:
        print(f"{name:<{col1}} | {value:>{col2}}")
    print(sep)
    print()


# ---------------------------------------------------------------------
# Tightened generic-response privacy accountant
# ---------------------------------------------------------------------


def tightened_generic_dp_details_2d(
    n,
    ell,
    r,
    sigma,
    M_Y,
    L,
    delta,
    grid_size,
):
    """Return unit-diagonal DP details for bounded responses on the unit square.

    For ``k(x,x') = exp(-||x-x'||/ell)`` on ``[0,1]^2``, the global kernel
    lower bound is ``kappa = exp(-sqrt(2)/ell)``.  The accountant uses the
    unit-diagonal mean refinement with the common-core bound, the signed
    rank-two covariance bound, and the improved RDP-to-DP conversion.
    """
    if ell <= 0.0:
        raise ValueError("ell must be positive for DP accounting.")

    kappa = base.exp_kernel_unit_square_kappa(ell)
    sensitivity = DP.generic_sensitivity_components(
        n=n,
        r=r,
        kappa=kappa,
        M_Y=M_Y,
    )
    source = min(("coupled", "operator", "spectral"), key=sensitivity.__getitem__)
    details = dict(
        DP.epsilon_for_delta(
            n=n,
            r=r,
            kappa=kappa,
            sigma=sigma,
            eta=0.0,
            L=L,
            delta=delta,
            model="generic",
            M_Y=M_Y,
            sensitivity_override=sensitivity["minimum"],
            grid_size=grid_size,
            return_details=True,
        )
    )
    details.update(
        {
            "AccountantVersion": REQUIRED_DP_ACCOUNTANT_VERSION,
            "UnitDiagonalMeanRefinement": True,
            "Domain": "[0,1]^2",
            "Kappa": kappa,
            "SensitivitySource": source,
            "SensitivityCoupled": float(sensitivity["coupled"]),
            "SensitivityOperator": float(sensitivity["operator"]),
            "SensitivitySpectral": float(sensitivity["spectral"]),
        }
    )
    return details


# ---------------------------------------------------------------------
# GP helper with effective dimension
# ---------------------------------------------------------------------


def gp_posterior_nll_iou_deff(
    world,
    X_eval,
    y_test,
    s_true_eval,
    ell,
    r,
    sigma,
    threshold,
    probability_threshold=None,
    jitter=1e-8,
):
    """
    Compute predictive NLL, optional thresholded probability-map IoU,
    and effective dimension trace K(K+r^2 I)^(-1).
    """
    X_train = world.X_train
    y_train = world.y_train
    n = X_train.shape[0]

    K_xx = base.exponential_kernel(X_train, X_train, ell)
    K_r = K_xx + (r**2 + jitter) * np.eye(n)

    c_factor = cho_factor(K_r, lower=True, check_finite=False)

    alpha = cho_solve(c_factor, y_train, check_finite=False)

    # d_eff = tr(K(K+r^2I)^(-1)) = n - r^2 tr((K+r^2I)^(-1)).
    # This is exact but costs an n x n triangular solve.
    K_r_inv = cho_solve(c_factor, np.eye(n), check_finite=False)
    d_eff = float(n - (r**2) * np.trace(K_r_inv))

    K_eval_train = base.exponential_kernel(X_eval, X_train, ell)

    mu = K_eval_train @ alpha
    v = cho_solve(c_factor, K_eval_train.T, check_finite=False)

    var_diag = 1.0 - np.sum(K_eval_train * v.T, axis=1)
    var_diag = np.maximum(var_diag, 1e-12)

    nll = float(base.mean_predictive_nll(y_test, mu, var_diag, r, sigma))

    if probability_threshold is None:
        iou = np.nan
    else:
        p = base.posterior_excursion_probability(mu, var_diag, sigma, threshold)
        iou = float(base.iou_score(p >= probability_threshold, s_true_eval))

    return nll, iou, d_eff


# ---------------------------------------------------------------------
# Posterior path metrics
# ---------------------------------------------------------------------


def cholesky_with_jitter(cov, base_jitter=1e-8, max_tries=6):
    cov = 0.5 * (cov + cov.T)
    eye = np.eye(cov.shape[0])

    for k in range(max_tries):
        jitter = base_jitter * (10**k)
        try:
            return np.linalg.cholesky(cov + jitter * eye)
        except np.linalg.LinAlgError:
            pass

    return np.linalg.cholesky(cov + 1e-4 * eye)


def smooth_path_grids(path_grids, sigma_pixels, truncate):
    path_grids = np.asarray(path_grids)

    if sigma_pixels <= 0:
        return path_grids.copy()

    out = np.empty_like(path_grids, dtype=float)
    for j, grid in enumerate(path_grids):
        out[j] = gaussian_filter(
            grid,
            sigma=sigma_pixels,
            mode="nearest",
            truncate=truncate,
        )
    return out


def smoothed_path_iou_stats(
    world,
    X_path,
    true_path_flat,
    path_grid_size,
    ell,
    r,
    sigma,
    threshold,
    n_paths,
    rng,
    smoothing_sigma,
    smoothing_truncate,
):
    """
    Draw n_paths posterior sample paths for one world, smooth them,
    threshold them, and return mean/std IoU across posterior draws.
    """
    mu, cov = base.gp_posterior_mean_and_cov(
        X_train=world.X_train,
        y_train=world.y_train,
        X_eval=X_path,
        ell=ell,
        r=r,
    )

    L_chol = cholesky_with_jitter(cov)

    Z = rng.standard_normal(size=(X_path.shape[0], n_paths))
    paths = (mu[:, None] + sigma * (L_chol @ Z)).T
    path_grids_raw = paths.reshape(n_paths, path_grid_size, path_grid_size)

    path_grids = smooth_path_grids(
        path_grids_raw,
        sigma_pixels=smoothing_sigma,
        truncate=smoothing_truncate,
    )
    path_values = path_grids.reshape(n_paths, -1)

    ious = np.array([
        base.iou_score(path_values[k] >= threshold, true_path_flat)
        for k in range(n_paths)
    ])

    return {
        "mean": float(np.mean(ious)),
        "std": float(np.std(ious, ddof=1)) if len(ious) > 1 else 0.0,
        "all": ious,
    }



# ---------------------------------------------------------------------
# Loading fixed hyperparameters from a grid-search JSON summary
# ---------------------------------------------------------------------


def _format_compact_number(x):
    """Use the same numeric filename format as the grid search."""
    try:
        return format(float(x), "g")
    except (TypeError, ValueError):
        return str(x)


def _resolve_hyperparams_json_template(path, args):
    """
    Fill simple placeholders in the hyperparameter JSON path.

    Supported placeholders:
        {nsr}, {n_data}, {epsilon0}, {grid_size}, {latent_seed}, {data_seed}

    The default template uses the sample size, noise level, and target epsilon.
    """
    if path is None:
        return None

    replacements = {
        "nsr": _format_compact_number(args.nsr),
        "n_data": str(getattr(args, "n_data", "")),
        "epsilon0": _format_compact_number(getattr(args, "epsilon0", None)),
        "grid_size": str(getattr(args, "grid_size", "")),
        "latent_seed": str(getattr(args, "latent_seed", "")),
        "data_seed": str(getattr(args, "data_seed", "")),
    }

    try:
        return path.format(**replacements)
    except Exception:
        return path


def _coerce_existing_json_path(path):
    """
    Resolve a grid-search JSON path. If the path does not exist, also try the
    same basename in the current working directory, with and without .json.
    """
    if path is None:
        return None

    candidates = [path]

    if not path.endswith(".json"):
        candidates.append(path + ".json")

    basename = os.path.basename(path)
    if basename != path:
        candidates.append(basename)
        if not basename.endswith(".json"):
            candidates.append(basename + ".json")

    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate

    raise FileNotFoundError(
        "Could not find hyperparameter JSON. Tried:\n  "
        + "\n  ".join(candidates)
    )


def _nested_get(payload, path, default=None):
    cur = payload
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def _argv_has_flag(*flags):
    """Check for an explicitly supplied flag or alias."""
    return any(arg.partition("=")[0] in flags for arg in sys.argv[1:])


def _set_from_json_unless_cli(args, attr, value, *flags):
    if value is not None and not _argv_has_flag(*flags):
        setattr(args, attr, value)


def apply_gridsearch_json_to_args(args):
    """
    Load public/private hyperparameters and experiment settings from a saved
    grid-search summary JSON.

    The parsed arguments resolve the summary filename. Explicit command-line
    arguments take precedence over the settings stored in the selected file.
    """
    resolved_path = _resolve_hyperparams_json_template(args.hyperparams_json, args)
    json_path = _coerce_existing_json_path(resolved_path)
    if json_path is None:
        return args

    with open(json_path, "r") as f:
        payload = json.load(f)

    if payload.get("selection_objective") != base.SELECTION_OBJECTIVE:
        raise ValueError(f"{json_path} is not a summary from the 2D predictive NLL grid search.")

    public_best = _nested_get(payload, ["public", "best_hyperparameters"]) or {}
    public_thr = _nested_get(payload, ["public", "population_threshold"], {})

    private_best = (
        _nested_get(payload, ["private", "refined_best"], None)
        or _nested_get(payload, ["private", "best_hyperparameters"], None)
        or _nested_get(payload, ["private", "coarse_best"], {})
    )

    saved_args = payload.get("args", {})

    _set_from_json_unless_cli(args, "public_ell", public_best.get("ell"), "--public-ell")
    _set_from_json_unless_cli(args, "public_r", public_best.get("r"), "--public-r")
    _set_from_json_unless_cli(args, "public_sigma", public_best.get("sigma"), "--public-sigma")
    _set_from_json_unless_cli(args, "public_C", public_thr.get("C"), "--public-C")

    _set_from_json_unless_cli(args, "private_ell", private_best.get("ell"), "--private-ell")
    _set_from_json_unless_cli(args, "private_r", private_best.get("r"), "--private-r")
    _set_from_json_unless_cli(args, "private_sigma", private_best.get("sigma"), "--private-sigma")

    # Read the experiment settings from JSON unless explicitly overridden.
    _set_from_json_unless_cli(args, "n_data", saved_args.get("n_data"), "--n-data")
    _set_from_json_unless_cli(args, "nsr", saved_args.get("nsr"), "--nsr")
    _set_from_json_unless_cli(args, "threshold_fraction", saved_args.get("threshold_fraction"), "--threshold-fraction")

    _set_from_json_unless_cli(args, "latent_seed", saved_args.get("latent_seed"), "--latent-seed")
    _set_from_json_unless_cli(args, "data_seed", saved_args.get("data_seed"), "--data-seed")
    _set_from_json_unless_cli(args, "grid_size", saved_args.get("grid_size"), "--grid-size")
    _set_from_json_unless_cli(args, "reference_grid_size", saved_args.get("reference_grid_size"), "--reference-grid-size")

    _set_from_json_unless_cli(args, "latent_K", saved_args.get("latent_K"), "--latent-K")
    _set_from_json_unless_cli(args, "min_width", saved_args.get("min_width"), "--min-width")
    _set_from_json_unless_cli(args, "max_width", saved_args.get("max_width"), "--max-width")
    _set_from_json_unless_cli(args, "anisotropy_max", saved_args.get("anisotropy_max"), "--anisotropy-max")
    _set_from_json_unless_cli(args, "background_strength", saved_args.get("background_strength"), "--background-strength")
    _set_from_json_unless_cli(args, "nonlinearity", saved_args.get("nonlinearity"), "--nonlinearity")
    _set_from_json_unless_cli(args, "sigmoid_gamma", saved_args.get("sigmoid_gamma"), "--sigmoid-gamma")
    _set_from_json_unless_cli(args, "sigmoid_center_quantile", saved_args.get("sigmoid_center_quantile"), "--sigmoid-center-quantile")

    _set_from_json_unless_cli(
        args, "epsilon0", saved_args.get("epsilon0"), "--epsilon0", "--epsilon", "--epsilon-threshold"
    )
    _set_from_json_unless_cli(args, "M_Y", saved_args.get("M_Y"), "--M-Y")
    _set_from_json_unless_cli(args, "L", saved_args.get("L"), "--L")
    _set_from_json_unless_cli(args, "alpha_grid_size", saved_args.get("alpha_grid_size"), "--alpha-grid-size")

    _set_from_json_unless_cli(args, "path_grid_size", saved_args.get("path_grid_size"), "--path-grid-size")
    _set_from_json_unless_cli(args, "path_smoothing_sigma", saved_args.get("path_smoothing_sigma"), "--path-smoothing-sigma")
    _set_from_json_unless_cli(args, "path_smoothing_truncate", saved_args.get("path_smoothing_truncate"), "--path-smoothing-truncate")

    _set_from_json_unless_cli(args, "delta", saved_args.get("delta"), "--delta")

    args.loaded_hyperparams_json = json_path
    return args



# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    # Monte Carlo setup.
    parser.add_argument("--n-worlds", type=int, default=1000)
    parser.add_argument("--n-data", type=int, default=400)
    parser.add_argument(
        "--nsr", type=float, default=base.DEFAULT_NSR,
        help="Amplitude ratio sigma_xi / sqrt(1 - sigma_xi^2).",
    )
    parser.add_argument("--n-paths", type=int, default=50)

    parser.add_argument("--latent-seed", type=int, default=0)
    parser.add_argument("--data-seed", type=int, default=1)
    parser.add_argument("--path-seed", type=int, default=123)

    parser.add_argument("--grid-size", type=int, default=80)
    parser.add_argument(
        "--path-grid-size",
        type=int,
        default=40,
        help=(
            "Grid size for exact posterior path sampling. The path calculation "
            "is cubic in path_grid_size^2, so increasing this can be expensive."
        ),
    )
    parser.add_argument("--reference-grid-size", type=int, default=180)

    # Latent model.
    parser.add_argument("--latent-K", type=int, default=2, help="Use 0 for random K.")
    parser.add_argument("--min-width", type=float, default=0.20)
    parser.add_argument("--max-width", type=float, default=0.35)
    parser.add_argument("--anisotropy-max", type=float, default=1.4)
    parser.add_argument("--background-strength", type=float, default=0.0)
    parser.add_argument("--nonlinearity", choices=["identity", "sigmoid"], default="sigmoid")
    parser.add_argument("--sigmoid-gamma", type=float, default=5.0)
    parser.add_argument("--sigmoid-center-quantile", type=float, default=0.65)

    # Threshold q on original [0,1] generated field g_*.
    parser.add_argument("--threshold-fraction", type=float, default=0.5)

    # Fixed public hyperparameters and selected probability threshold.
    parser.add_argument("--public-ell", type=float, default=0.5)
    parser.add_argument("--public-r", type=float, default=1.3)
    parser.add_argument("--public-sigma", type=float, default=0.18)
    parser.add_argument("--public-C", type=float, default=0.417)

    # Fixed private hyperparameters.
    parser.add_argument("--private-ell", type=float, default=0.135)
    parser.add_argument("--private-r", type=float, default=8.0)
    parser.add_argument("--private-sigma", type=float, default=0.0375)

    # DP setup.
    parser.add_argument(
        "--epsilon0", "--epsilon", "--epsilon-threshold", type=float, default=9.0,
        help="Target epsilon used to locate the grid-search summary (default: 9).",
    )
    parser.add_argument("--delta", type=float, default=None)
    parser.add_argument("--M-Y", type=float, default=1.0, help="DP response bound, at least 1.")
    parser.add_argument("--L", type=int, default=1)
    parser.add_argument(
        "--alpha-grid-size",
        type=int,
        default=81,
        help=(
            "Optimizer grid size used by the tightened dp_utils.py accountant. "
            "The --alpha-grid-size name is retained for compatibility."
        ),
    )

    # Smoothing for both sets of posterior sample paths.
    parser.add_argument(
        "--path-smoothing-sigma",
        type=float,
        default=1.5,
        help="Gaussian smoothing sigma for posterior sample-path values, in path-grid pixels.",
    )
    parser.add_argument("--path-smoothing-truncate", type=float, default=3.0)

    # Output / progress.
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--output-npz", type=str, default=None)

    parser.add_argument(
        "--hyperparams-json",
        type=str,
        default=(
            f"{base.DEFAULT_OUTPUT_DIR}/"
            "pop_nreps30_n{n_data}_NSR{nsr}_eps{epsilon0}_grid80_lseed0_dseed1_summary.json"
        ),
        help=(
            "Saved grid-search summary JSON from which to read public/private "
            "hyperparameters and experiment settings. By default, the filename "
            "uses --n-data, --nsr, and --epsilon. Command-line arguments "
            "override values read from this file. Use --hyperparams-json none "
            "to disable JSON loading."
        ),
    )

    args = parser.parse_args()

    if args.hyperparams_json is not None and args.hyperparams_json.lower() == "none":
        args.hyperparams_json = None

    args = apply_gridsearch_json_to_args(args)

    if args.n_worlds <= 0:
        raise ValueError("--n-worlds must be positive.")
    if args.n_data <= 1:
        raise ValueError("--n-data must be at least 2.")
    if args.n_paths <= 0:
        raise ValueError("--n-paths must be positive.")
    signal_amplitude, sigma_xi = base.generating_scales(args.nsr)
    if not (0.0 < args.threshold_fraction < 1.0):
        raise ValueError("--threshold-fraction must lie in (0,1).")
    if args.path_grid_size <= 1:
        raise ValueError("--path-grid-size must be at least 2.")
    if args.path_smoothing_sigma < 0:
        raise ValueError("--path-smoothing-sigma must be nonnegative.")
    if not np.isfinite(args.M_Y) or args.M_Y < base.TRAIN_RESPONSE_BOUND:
        raise ValueError("--M-Y must be finite and at least 1 for training responses clipped to [-1, 1].")
    if not np.isfinite(args.epsilon0) or args.epsilon0 <= 0:
        raise ValueError("--epsilon0 must be finite and positive.")
    if args.L <= 0:
        raise ValueError("--L must be positive.")
    if args.alpha_grid_size < 12:
        raise ValueError("--alpha-grid-size must be at least 12.")

    delta = args.delta if args.delta is not None else args.n_data ** (-1.1)

    latent_threshold = 2.0 * args.threshold_fraction - 1.0
    threshold = signal_amplitude * latent_threshold

    print("Fixed-hyperparameter Monte Carlo summary")
    print("----------------------------------------")
    print(f"n_worlds = {args.n_worlds}")
    print(f"n_data = {args.n_data}")
    print(f"n_paths per world = {args.n_paths}")
    if getattr(args, "loaded_hyperparams_json", None) is not None:
        print(f"loaded hyperparams JSON = {args.loaded_hyperparams_json}")
    else:
        print("loaded hyperparams JSON = none")
    print(f"NSR = {args.nsr:g}")
    print(f"signal amplitude = {signal_amplitude:.6g}")
    print(f"observation-noise SD sigma_xi = {sigma_xi:.6g}")
    print(f"q on [0,1] scale = {args.threshold_fraction}")
    print(f"signed latent threshold = {latent_threshold:.6f}")
    print(f"signal/path threshold = {threshold:.6f}")
    print(f"grid_size = {args.grid_size}")
    print(f"path_grid_size = {args.path_grid_size}")
    print(f"path_smoothing_sigma = {args.path_smoothing_sigma}")
    print()
    print("Public hyperparameters:")
    print(f"  ell={args.public_ell}, r={args.public_r}, sigma={args.public_sigma}, C={args.public_C}")
    print("Private hyperparameters:")
    print(f"  ell={args.private_ell}, r={args.private_r}, sigma={args.private_sigma}")
    print()

    # Recompute both epsilons from the selected hyperparameters, including
    # when the parameters came from an older grid-search summary.
    dp_public = tightened_generic_dp_details_2d(
        n=args.n_data,
        ell=args.public_ell,
        r=args.public_r,
        sigma=args.public_sigma,
        M_Y=args.M_Y,
        L=args.L,
        delta=delta,
        grid_size=args.alpha_grid_size,
    )
    dp_private = tightened_generic_dp_details_2d(
        n=args.n_data,
        ell=args.private_ell,
        r=args.private_r,
        sigma=args.private_sigma,
        M_Y=args.M_Y,
        L=args.L,
        delta=delta,
        grid_size=args.alpha_grid_size,
    )
    eps_public = float(dp_public["Epsilon"])
    eps_private = float(dp_private["Epsilon"])
    private_under_budget = eps_private < args.epsilon0
    budget_label = f"ε{'<' if private_under_budget else '≥'}{args.epsilon0:g}"

    print(f"DP accountant = {REQUIRED_DP_ACCOUNTANT_VERSION} (unit-diagonal mean refinement)")
    print(f"epsilon public/unconstrained = {eps_public:.6f}")
    print(
        "  sensitivity public = "
        f"{dp_public['DeltaN']:.6f} ({dp_public['SensitivitySource']})"
    )
    print(f"epsilon private = {eps_private:.6f}")
    print(
        "  sensitivity private = "
        f"{dp_private['DeltaN']:.6f} ({dp_private['SensitivitySource']})"
    )
    print()

    print("Sampling independent evaluation fields and datasets...")
    # Use streams separate from the search even when both scripts use the same seeds.
    fields, worlds = base.sample_population_worlds(
        n_reps=args.n_worlds,
        n_data=args.n_data,
        nsr=args.nsr,
        latent_seed=np.random.SeedSequence(args.latent_seed, spawn_key=(2,)),
        data_seed=np.random.SeedSequence(args.data_seed, spawn_key=(3,)),
        reference_grid_size=args.reference_grid_size,
        latent_K=args.latent_K,
        min_width=args.min_width,
        max_width=args.max_width,
        anisotropy_max=args.anisotropy_max,
        background_strength=args.background_strength,
        nonlinearity=args.nonlinearity,
        sigmoid_gamma=args.sigmoid_gamma,
        sigmoid_center_quantile=args.sigmoid_center_quantile,
    )

    # Share the same unclipped test responses between the two fitted models.
    _, _, _, _, X_grid = base.make_unit_square_grid(args.grid_size)
    X_eval = X_grid.reshape(-1, 2)

    G_all = fields(X_grid)
    F_all = base.to_signed_latent(G_all)
    signal_all = signal_amplitude * F_all.reshape(args.n_worlds, -1)
    y_test_all = base.sample_test_responses(
        signal_all, sigma_xi, np.random.SeedSequence(args.data_seed, spawn_key=(4,)),
    )
    s_true_all = (F_all >= latent_threshold).reshape(args.n_worlds, -1)

    # Shared path grid for public and private sample-path IoU.
    _, _, _, _, X_path_grid = base.make_unit_square_grid(args.path_grid_size)
    X_path = X_path_grid.reshape(-1, 2)

    G_path_all = fields(X_path_grid)
    F_path_all = base.to_signed_latent(G_path_all)
    s_true_path_all = (F_path_all >= latent_threshold).reshape(args.n_worlds, -1)

    # Keep the private draws reproducible under the original path seed.
    rng_private_paths = np.random.default_rng(args.path_seed)
    public_path_seed = np.random.SeedSequence(args.path_seed).spawn(1)[0]
    rng_public_paths = np.random.default_rng(public_path_seed)

    path_options = dict(
        X_path=X_path,
        path_grid_size=args.path_grid_size,
        threshold=threshold,
        n_paths=args.n_paths,
        smoothing_sigma=args.path_smoothing_sigma,
        smoothing_truncate=args.path_smoothing_truncate,
    )

    public_nll = np.empty(args.n_worlds)
    private_nll = np.empty(args.n_worlds)
    public_iou = np.empty(args.n_worlds)
    d_eff_public = np.empty(args.n_worlds)
    d_eff_private = np.empty(args.n_worlds)
    public_path_iou_mean = np.empty(args.n_worlds)
    public_path_iou_std = np.empty(args.n_worlds)
    private_path_iou_mean = np.empty(args.n_worlds)
    private_path_iou_std = np.empty(args.n_worlds)

    t0 = time.time()

    for j, world in enumerate(worlds):
        nll_pub, iou_pub, deff_pub = gp_posterior_nll_iou_deff(
            world=world,
            X_eval=X_eval,
            y_test=y_test_all[j],
            s_true_eval=s_true_all[j],
            ell=args.public_ell,
            r=args.public_r,
            sigma=args.public_sigma,
            threshold=threshold,
            probability_threshold=args.public_C,
        )

        nll_priv, _, deff_priv = gp_posterior_nll_iou_deff(
            world=world,
            X_eval=X_eval,
            y_test=y_test_all[j],
            s_true_eval=s_true_all[j],
            ell=args.private_ell,
            r=args.private_r,
            sigma=args.private_sigma,
            threshold=threshold,
            probability_threshold=None,
        )

        public_path_stats = smoothed_path_iou_stats(
            world=world,
            true_path_flat=s_true_path_all[j],
            ell=args.public_ell,
            r=args.public_r,
            sigma=args.public_sigma,
            rng=rng_public_paths,
            **path_options,
        )

        private_path_stats = smoothed_path_iou_stats(
            world=world,
            true_path_flat=s_true_path_all[j],
            ell=args.private_ell,
            r=args.private_r,
            sigma=args.private_sigma,
            rng=rng_private_paths,
            **path_options,
        )

        public_nll[j] = nll_pub
        private_nll[j] = nll_priv
        public_iou[j] = iou_pub
        d_eff_public[j] = deff_pub
        d_eff_private[j] = deff_priv
        public_path_iou_mean[j] = public_path_stats["mean"]
        public_path_iou_std[j] = public_path_stats["std"]
        private_path_iou_mean[j] = private_path_stats["mean"]
        private_path_iou_std[j] = private_path_stats["std"]

        if args.progress_every > 0 and ((j + 1) % args.progress_every == 0 or j == 0):
            elapsed = time.time() - t0
            rate = (j + 1) / max(elapsed, 1e-12)
            remaining = (args.n_worlds - (j + 1)) / max(rate, 1e-12)
            print(
                f"[{j + 1:>5}/{args.n_worlds}] "
                f"elapsed={elapsed/60:.1f} min, "
                f"eta={remaining/60:.1f} min"
            )

    relative_iou_gap = (
        100.0 * (public_iou - private_path_iou_mean) / np.maximum(public_iou, 1e-12)
    )

    rows = [
        ("epsilon, unconstrained", fmt_scalar(eps_public, 1)),
        ("d_eff, unconstrained", fmt_med_iqr(d_eff_public, digits=2)),
        (f"d_eff, {budget_label}", fmt_med_iqr(d_eff_private, digits=2)),
        ("Predictive NLL, unconstrained", fmt_med_iqr(public_nll)),
        (f"Predictive NLL, {budget_label}", fmt_med_iqr(private_nll)),
        ("IoU, unconstrained", fmt_med_iqr(public_iou, digits=3)),
        ("1-path IoU mean, unconstrained", fmt_med_iqr(public_path_iou_mean, digits=3)),
        ("1-path IoU STD, unconstrained", fmt_med_iqr(public_path_iou_std, digits=3)),
        (f"1-path IoU mean, {budget_label}", fmt_med_iqr(private_path_iou_mean, digits=3)),
        (f"1-path IoU STD, {budget_label}", fmt_med_iqr(private_path_iou_std, digits=3)),
        ("relative IoU gap", fmt_med_iqr(relative_iou_gap, digits=1, suffix="%")),
    ]

    print_bash_table(rows)

    print("Notes:")
    print("  - epsilon, unconstrained is the DP bound for the public hyperparameters.")
    print("  - private epsilon for the fixed private hyperparameters is "
          f"{eps_private:.6f}.")
    if not private_under_budget:
        print(f"  - The fixed private hyperparameters exceed or equal the target epsilon {args.epsilon0:g}.")
    print("  - Predictive NLL scores the noisy, unclipped grid responses.")
    print("  - 1-path metrics summarise the within-world mean and sample STD across draws.")
    print("  - Sample paths from both posteriors are smoothed before thresholding.")
    print("  - The path threshold is the natural signal threshold "
          f"t={threshold:.6f}.")
    print()

    summary = {
        "args": vars(args),
        "loaded_hyperparams_json": getattr(args, "loaded_hyperparams_json", None),
        "dp_accountant_version": REQUIRED_DP_ACCOUNTANT_VERSION,
        "dp_unit_diagonal_mean_refinement": True,
        "dp_public": dp_public,
        "dp_private": dp_private,
        "response_model": {
            "signal_amplitude": signal_amplitude,
            "sigma_xi": sigma_xi,
            "training_clip_amplitude": base.TRAIN_RESPONSE_BOUND,
        },
        "delta": delta,
        "threshold": threshold,
        "latent_threshold": latent_threshold,
        "epsilon_public": eps_public,
        "epsilon_private": eps_private,
        "rows": rows,
        "metrics": {
            "public_nll": public_nll.tolist(),
            "private_nll": private_nll.tolist(),
            "d_eff_public": d_eff_public.tolist(),
            "d_eff_private": d_eff_private.tolist(),
            "public_iou": public_iou.tolist(),
            "public_path_iou_mean": public_path_iou_mean.tolist(),
            "public_path_iou_std": public_path_iou_std.tolist(),
            "path_iou_mean": private_path_iou_mean.tolist(),
            "path_iou_std": private_path_iou_std.tolist(),
            "relative_iou_gap": relative_iou_gap.tolist(),
        },
    }

    if args.output_json is not None:
        outdir = os.path.dirname(args.output_json)
        if outdir:
            os.makedirs(outdir, exist_ok=True)
        with open(args.output_json, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved JSON summary to {args.output_json}")

    if args.output_npz is not None:
        outdir = os.path.dirname(args.output_npz)
        if outdir:
            os.makedirs(outdir, exist_ok=True)
        np.savez(
            args.output_npz,
            public_nll=public_nll,
            private_nll=private_nll,
            d_eff_public=d_eff_public,
            d_eff_private=d_eff_private,
            public_iou=public_iou,
            public_path_iou_mean=public_path_iou_mean,
            public_path_iou_std=public_path_iou_std,
            path_iou_mean=private_path_iou_mean,
            path_iou_std=private_path_iou_std,
            relative_iou_gap=relative_iou_gap,
            epsilon_public=np.array(eps_public),
            epsilon_private=np.array(eps_private),
            dp_accountant_version=np.array(REQUIRED_DP_ACCOUNTANT_VERSION),
            dp_unit_diagonal_mean_refinement=np.array(True),
            dp_delta_n_public=np.array(dp_public["DeltaN"]),
            dp_delta_n_private=np.array(dp_private["DeltaN"]),
            dp_optimal_alpha_public=np.array(dp_public["OptimalAlpha"]),
            dp_optimal_alpha_private=np.array(dp_private["OptimalAlpha"]),
            threshold=np.array(threshold),
            latent_threshold=np.array(latent_threshold),
            nsr=np.array(args.nsr),
            sigma_xi=np.array(sigma_xi),
            signal_amplitude=np.array(signal_amplitude),
        )
        print(f"Saved NPZ arrays to {args.output_npz}")


if __name__ == "__main__":
    main()
