#!/usr/bin/env python3
r"""
Polished shadow-distribution histograms for the latent LiRA experiment.

This script imports the sampling and density-fitting routines from
``lira_fhat_vhat_latent_gmm_exp1d_logv.py`` and produces appendix-ready panels
showing the in/out shadow distributions in

    f-space:      \hat f_D(x_0),
    log-v space:  \log \hat v_D(x_0),

as the regularisation parameter r and posterior sampling scale sigma vary.  The
histograms are overlaid with the fitted marginal density models used by the
LiRA score: latent GMM(2) for \hat f and a two-component GMM in
\log \hat v-space for the variance statistic.  
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# ``numpy.trapezoid`` was introduced in NumPy 2.0.  ``numpy.trapz`` computes
# the same composite trapezoidal rule and keeps the script compatible with
# older NumPy releases.
_trapezoid = getattr(np, "trapezoid", None)
if _trapezoid is None:  # pragma: no cover - exercised with NumPy < 2.0
    _trapezoid = np.trapz

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter


_REQUIRED_DP_ACCOUNTANT_VERSION = "tight-rdp-2026-09"

try:
    import dp_utils as _dp_utils
except ImportError as exc:  # pragma: no cover - allowed with --no-show-dp-epsilon
    _dp_utils = None
    _DP_UTILS_IMPORT_ERROR = exc
else:
    _loaded_accountant_version = getattr(_dp_utils, "ACCOUNTANT_VERSION", None)
    if _loaded_accountant_version != _REQUIRED_DP_ACCOUNTANT_VERSION:
        _DP_UTILS_IMPORT_ERROR = ImportError(
            "dp_utils.py does not provide the required tightened accountant "
            f"version {_REQUIRED_DP_ACCOUNTANT_VERSION!r}; found "
            f"{_loaded_accountant_version!r}."
        )
        _dp_utils = None
    else:
        _DP_UTILS_IMPORT_ERROR = None


def _require_tight_dp_utils():
    """Return the tightened accountant module or raise a targeted error."""
    if _dp_utils is None:
        raise ImportError(
            "Could not load the required tightened accountant from dp_utils.py. "
            "Place the current dp_utils.py in the same directory as this script, "
            "or use --no-show-dp-epsilon."
        ) from _DP_UTILS_IMPORT_ERROR
    return _dp_utils


# -----------------------------------------------------------------------------
# CLI and configuration
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class PlotConfig:
    lira_script: str
    n: int
    x0: float
    ell: float
    m_eps: float
    L: int
    n_shadow: int
    seed: int
    jitter: float
    transform_eps: float
    bins: int
    gmm_max_iter: int
    gmm_tol: float
    gmm_var_floor: float
    latent_obs_var_floor: float
    latent_quad_order: int
    latent_n_restarts: int
    latent_fft_grid_size: int
    latent_fft_margin_stds: float
    out_dir: str
    basename: str
    formats: Tuple[str, ...]
    dpi: int
    n_cols: int
    figure_width: float
    panel_height: float
    title: Optional[str]
    share_x: bool
    robust_xlim: bool
    range_quantile: float
    density_grid_size: int
    smooth_f_density: bool
    f_density_smooth_frac: float
    show_dp_epsilon: bool
    dp_n: int
    dp_delta: float
    dp_eta: float
    dp_M_Y: float
    dp_grid_size: int
    legend_loc: str
    show_rug: bool
    save_npz: bool
    save_summary_json: bool


def _parse_float_list(s: str) -> List[float]:
    vals = []
    for piece in re.split(r"[,\s]+", s.strip()):
        if piece:
            vals.append(float(piece))
    if not vals:
        raise argparse.ArgumentTypeError("Expected at least one numeric value.")
    return vals


def _parse_pairs(pairs: Optional[str], r_values: Sequence[float], sigma_values: Sequence[float]) -> List[Tuple[float, float]]:
    if pairs is None or pairs.strip() == "":
        return [(float(r), float(sigma)) for r in r_values for sigma in sigma_values]

    out: List[Tuple[float, float]] = []
    for chunk in pairs.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        fields = [x.strip() for x in chunk.split(",")]
        if len(fields) != 2:
            raise argparse.ArgumentTypeError(
                "--pairs must have form 'r,sigma;r,sigma;...', e.g. '0.5,0.05;2,0.25'."
            )
        r, sigma = float(fields[0]), float(fields[1])
        out.append((r, sigma))
    if not out:
        raise argparse.ArgumentTypeError("--pairs did not contain any valid pairs.")
    return out


def parse_args() -> Tuple[PlotConfig, List[Tuple[float, float]]]:
    parser = argparse.ArgumentParser(
        description=(
            "Generate appendix-ready in/out histograms for the latent LiRA shadow "
            "distributions in f-space and log-v latent space, with fitted density overlays."
        )
    )
    parser.add_argument(
        "--lira-script",
        type=str,
        default="lira_fhat_vhat_latent_gmm_exp1d_logv.py",
        help="Path to the main LiRA script whose sampling/fitting functions should be reused.",
    )
    parser.add_argument("--n", type=int, default=20, help="Training set size.")
    parser.add_argument("--x0", type=float, default=0.5, help="Target point x0.")
    parser.add_argument("--ell", type=float, default=0.2, help="Exponential-kernel lengthscale.")
    parser.add_argument("--m-eps", type=float, default=0.0, help="Bounded label-noise level M_xi.")
    parser.add_argument("--L", "--n-posterior-draws", dest="L", type=int, default=10, help="Number L of posterior draws.")
    parser.add_argument("--n-shadow", type=int, default=5000, help="Number of shadow datasets per hypothesis used for histograms and fits.")
    parser.add_argument("--seed", type=int, default=0, help="Base random seed.")
    parser.add_argument("--jitter", type=float, default=1e-10, help="Numerical jitter for matrix solves.")
    parser.add_argument("--transform-eps", type=float, default=1e-8, help="Clipping epsilon used by density transforms.")

    parser.add_argument(
        "--r-values",
        type=_parse_float_list,
        default=[0.5, 2.0],
        help="Comma-separated r values. Used in Cartesian product with --sigma-values unless --pairs is given.",
    )
    parser.add_argument(
        "--sigma-values",
        type=_parse_float_list,
        default=[0.05, 0.25],
        help="Comma-separated sigma values. Used in Cartesian product with --r-values unless --pairs is given.",
    )
    parser.add_argument(
        "--pairs",
        type=str,
        default=None,
        help="Explicit semicolon-separated (r,sigma) pairs, e.g. '0.5,0.05;0.5,0.25;2,0.05'.",
    )

    parser.add_argument("--bins", type=int, default=55, help="Number of histogram bins.")
    parser.add_argument("--density-grid-size", type=int, default=900, help="Number of points for density overlay curves.")
    parser.add_argument(
        "--smooth-f-density",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Lightly smooth the displayed f-space fitted density curves. "
            "This is plotting-only and does not alter the fitted density model."
        ),
    )
    parser.add_argument(
        "--f-density-smooth-frac",
        type=float,
        default=0.015,
        help=(
            "Gaussian smoothing bandwidth for displayed f-space density curves, "
            "given as a fraction of the plotted x-range. Set to 0 to disable."
        ),
    )
    parser.add_argument("--share-x", action=argparse.BooleanOptionalAction, default=True, help="Use a common x-range within each figure.")
    parser.add_argument(
        "--robust-xlim",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use central quantiles rather than extreme min/max to determine plotting ranges.",
    )
    parser.add_argument(
        "--range-quantile",
        type=float,
        default=0.995,
        help="Central quantile for robust plotting ranges. Ignored when --no-robust-xlim is used.",
    )
    parser.add_argument("--show-rug", action="store_true", help="Add a small rug plot under each histogram.")

    parser.add_argument(
        "--show-dp-epsilon",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Annotate each panel title with the rounded, tightened Exp-1D DP epsilon. "
            "Use --no-show-dp-epsilon to omit it."
        ),
    )
    parser.add_argument(
        "--dp-n",
        type=int,
        default=10,
        help="Sample size n used in the displayed DP epsilon calculation. Default: 10.",
    )
    parser.add_argument(
        "--dp-delta",
        type=float,
        default=0.05,
        help="Delta used in the displayed DP epsilon calculation. Default: 0.05.",
    )
    parser.add_argument(
        "--dp-eta",
        type=float,
        default=0.0,
        help=(
            "Additional eta parameter in the Exp1D DP bound. For the posterior-sample "
            "mechanism used here, the default eta=0 reproduces the usual sample-path bound."
        ),
    )
    parser.add_argument(
        "--M-Y",
        "--dp-M-Y",
        dest="dp_M_Y",
        type=float,
        default=1.0,
        help="Absolute response bound M_Y used in the displayed DP guarantee.",
    )
    parser.add_argument(
        "--dp-grid-size",
        type=int,
        default=31,
        help="Coarse grid size for the beta-optimized DP epsilon calculation.",
    )

    parser.add_argument("--gmm-max-iter", type=int, default=250, help="Maximum optimizer iterations for density fitting.")
    parser.add_argument("--gmm-tol", type=float, default=1e-6, help="Optimizer tolerance for density fitting.")
    parser.add_argument("--gmm-var-floor", type=float, default=1e-6, help="Minimum latent/component variance.")
    parser.add_argument("--latent-obs-var-floor", type=float, default=1e-6, help="Minimum observation variance for f-space latent GMM.")
    parser.add_argument("--latent-quad-order", type=int, default=50, help="Quadrature order for latent-density evaluation.")
    parser.add_argument("--latent-n-restarts", type=int, default=16, help="Number of optimizer restarts for f-space latent GMM.")
    parser.add_argument("--latent-fft-grid-size", type=int, default=8193, help="FFT grid size passed through to the original fitting code.")
    parser.add_argument("--latent-fft-margin-stds", type=float, default=8.0, help="FFT grid padding passed through to the original fitting code.")

    parser.add_argument("--out-dir", type=str, default="lira_hist_appendix", help="Output directory.")
    parser.add_argument("--basename", type=str, default="lira_shadow_histograms", help="Base name for saved figures/data.")
    parser.add_argument("--formats", type=str, default="pdf,png", help="Comma-separated output formats, e.g. 'pdf,png'.")
    parser.add_argument("--dpi", type=int, default=300, help="Raster DPI for PNG output.")
    parser.add_argument("--n-cols", type=int, default=2, help="Number of panel columns.")
    parser.add_argument("--figure-width", type=float, default=7.2, help="Figure width in inches.")
    parser.add_argument("--panel-height", type=float, default=2.65, help="Height per panel row in inches.")
    parser.add_argument("--title", type=str, default=None, help="Optional figure title. By default no suptitle is used.")
    parser.add_argument("--legend-loc", type=str, default="best", help="Legend location for the first panel.")
    parser.add_argument("--save-npz", action=argparse.BooleanOptionalAction, default=True, help="Save sampled statistics and fitted parameter arrays.")
    parser.add_argument("--save-summary-json", action=argparse.BooleanOptionalAction, default=True, help="Save a JSON summary of fitted parameters.")

    args = parser.parse_args()
    pairs = _parse_pairs(args.pairs, args.r_values, args.sigma_values)
    if args.L <= 1:
        raise ValueError("This plotting script needs L > 1 to produce the v-space statistic.")
    if any(sigma <= 0.0 or not np.isfinite(sigma) for _, sigma in pairs):
        raise ValueError("All sigma values must be finite and strictly positive.")
    if not (0.5 < args.range_quantile < 1.0):
        raise ValueError("--range-quantile must lie in (0.5, 1).")
    if args.f_density_smooth_frac < 0.0:
        raise ValueError("--f-density-smooth-frac must be nonnegative.")
    if args.dp_n < 2:
        raise ValueError("--dp-n must be at least 2.")
    if not (0.0 < args.dp_delta < 1.0):
        raise ValueError("--dp-delta must lie in (0, 1).")
    if args.dp_eta < 0.0:
        raise ValueError("--dp-eta must be nonnegative.")
    if args.dp_M_Y <= 0.0:
        raise ValueError("--M-Y must be positive.")
    if args.dp_grid_size < 3:
        raise ValueError("--dp-grid-size must be at least 3.")

    formats = tuple(fmt.strip().lower() for fmt in args.formats.split(",") if fmt.strip())
    if not formats:
        raise ValueError("At least one output format is required.")

    cfg = PlotConfig(
        lira_script=args.lira_script,
        n=args.n,
        x0=args.x0,
        ell=args.ell,
        m_eps=args.m_eps,
        L=args.L,
        n_shadow=args.n_shadow,
        seed=args.seed,
        jitter=args.jitter,
        transform_eps=args.transform_eps,
        bins=args.bins,
        gmm_max_iter=args.gmm_max_iter,
        gmm_tol=args.gmm_tol,
        gmm_var_floor=args.gmm_var_floor,
        latent_obs_var_floor=args.latent_obs_var_floor,
        latent_quad_order=args.latent_quad_order,
        latent_n_restarts=args.latent_n_restarts,
        latent_fft_grid_size=args.latent_fft_grid_size,
        latent_fft_margin_stds=args.latent_fft_margin_stds,
        out_dir=args.out_dir,
        basename=args.basename,
        formats=formats,
        dpi=args.dpi,
        n_cols=args.n_cols,
        figure_width=args.figure_width,
        panel_height=args.panel_height,
        title=args.title,
        share_x=args.share_x,
        robust_xlim=args.robust_xlim,
        range_quantile=args.range_quantile,
        density_grid_size=args.density_grid_size,
        smooth_f_density=args.smooth_f_density,
        f_density_smooth_frac=args.f_density_smooth_frac,
        show_dp_epsilon=args.show_dp_epsilon,
        dp_n=args.dp_n,
        dp_delta=args.dp_delta,
        dp_eta=args.dp_eta,
        dp_M_Y=args.dp_M_Y,
        dp_grid_size=args.dp_grid_size,
        legend_loc=args.legend_loc,
        show_rug=args.show_rug,
        save_npz=args.save_npz,
        save_summary_json=args.save_summary_json,
    )
    return cfg, pairs


# -----------------------------------------------------------------------------
# Loading and fitting
# -----------------------------------------------------------------------------


def load_lira_module(path: str):
    module_path = Path(path).expanduser().resolve()
    if not module_path.exists():
        raise FileNotFoundError(
            f"Could not find --lira-script at {module_path}. "
            "Pass the path to lira_fhat_vhat_latent_gmm_exp1d_logv.py."
        )
    spec = importlib.util.spec_from_file_location("lira_latent_module", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import module from {module_path}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_lira_config(module: Any, cfg: PlotConfig, r: float, sigma: float) -> Any:
    """Create the original script's Config object with plotting-fit defaults."""
    return module.Config(
        n=cfg.n,
        x0=cfg.x0,
        ell=cfg.ell,
        r=float(r),
        sigma=float(sigma),
        m_eps=cfg.m_eps,
        n_posterior_draws=cfg.L,
        n_shadow=cfg.n_shadow,
        n_eval=0,
        jitter=cfg.jitter,
        transform_eps=cfg.transform_eps,
        bins=cfg.bins,
        gmm_max_iter=cfg.gmm_max_iter,
        gmm_tol=cfg.gmm_tol,
        gmm_var_floor=cfg.gmm_var_floor,
        latent_obs_var_floor=cfg.latent_obs_var_floor,
        latent_quad_order=cfg.latent_quad_order,
        latent_n_restarts=cfg.latent_n_restarts,
        latent_small_sigma_threshold=float("inf"),
        latent_small_sigma_method="bounded_convolution",
        latent_fft_grid_size=cfg.latent_fft_grid_size,
        latent_fft_margin_stds=cfg.latent_fft_margin_stds,
        seed=cfg.seed,
        save_dir=cfg.out_dir,
        plot_name="unused.png",
        show_plot=False,
        no_save=True,
    )


def finite_summary(x: np.ndarray) -> Dict[str, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"mean": math.nan, "std": math.nan, "q05": math.nan, "q50": math.nan, "q95": math.nan}
    q05, q50, q95 = np.quantile(x, [0.05, 0.50, 0.95])
    return {
        "mean": float(np.mean(x)),
        "std": float(np.std(x, ddof=1)) if x.size > 1 else 0.0,
        "q05": float(q05),
        "q50": float(q50),
        "q95": float(q95),
    }




# -----------------------------------------------------------------------------
# Displayed DP epsilon annotation
# -----------------------------------------------------------------------------


def epsilon_for_delta_tight_exp_1d(
    n: int,
    ell: float,
    r: float,
    sigma: float,
    L: int,
    delta: float,
    eta: float = 0.0,
    beta_safety: float = 1e-8,
    grid_size: int = 31,
    M_Y: float = 1.0,
) -> Dict[str, Any]:
    """Return the tightened Exp-1D epsilon(delta) panel annotation.

    At ``eta=0`` this uses the full Exp-1D RDP bound, including the pointwise
    mean refinement.  For ``eta>0`` it uses the tightened enhanced-mechanism
    RDP bound with the specialized Exp-1D sensitivity supplied as an override.
    """
    if ell <= 0.0:
        raise ValueError("ell must be positive.")
    if r <= 0.0:
        raise ValueError("r must be positive.")
    if sigma <= 0.0:
        raise ValueError("sigma must be positive.")
    if L <= 0:
        raise ValueError("L must be positive.")
    if not (0.0 < delta < 1.0):
        raise ValueError("delta must lie in (0, 1).")
    if eta < 0.0:
        raise ValueError("eta must be nonnegative.")
    if M_Y <= 0.0:
        raise ValueError("M_Y must be positive.")

    dp = _require_tight_dp_utils()
    kappa = math.exp(-1.0 / ell)
    sensitivity = dp.delta_n_exp_1d(
        n=n,
        r=r,
        kappa=kappa,
        M_Y=M_Y,
    )

    # dp_utils reserves model="exp_1d" for eta=0 because its pointwise
    # refinement has only been proved for the ordinary posterior mechanism.
    accountant_model = "exp_1d" if eta == 0.0 else "generic"
    details = dp.epsilon_for_delta(
        n=n,
        r=r,
        kappa=kappa,
        sigma=sigma,
        eta=eta,
        L=L,
        delta=delta,
        model=accountant_model,
        M_Y=M_Y,
        sensitivity_override=sensitivity,
        beta_safety=beta_safety,
        grid_size=grid_size,
        return_details=True,
    )
    result = dict(details)
    result.update(
        {
            "Kappa": float(kappa),
            "SensitivityModel": "exp_1d",
            "PointwiseMeanRefinement": bool(eta == 0.0),
            "AccountantVersion": _REQUIRED_DP_ACCOUNTANT_VERSION,
            "ResponseBoundMY": float(M_Y),
        }
    )
    return result


def format_epsilon_for_title(epsilon: Optional[float]) -> str:
    """Short LaTeX-friendly epsilon formatting for panel titles."""
    if epsilon is None or not np.isfinite(epsilon):
        return r"\infty"
    eps = float(epsilon)
    if eps < 0.01:
        return f"{eps:.1e}"
    if eps < 10.0:
        return f"{eps:.1f}"
    if eps < 1000.0:
        return f"{eps:.0f}"

    exponent = int(math.floor(math.log10(abs(eps))))
    mantissa = eps / (10.0 ** exponent)
    return rf"{mantissa:.1f}\times 10^{{{exponent}}}"


def format_epsilon_plain(epsilon: Optional[float]) -> str:
    """Compact plain-text epsilon formatting for console output."""
    if epsilon is None or not np.isfinite(epsilon):
        return "inf"
    eps = float(epsilon)
    if eps < 0.01:
        return f"{eps:.1e}"
    if eps < 10.0:
        return f"{eps:.1f}"
    if eps < 1000.0:
        return f"{eps:.0f}"
    return f"{eps:.1e}"


def fit_to_jsonable(fit: Dict[str, Any]) -> Dict[str, Any]:
    keys = [
        "model_type",
        "weights",
        "means",
        "latent_variances",
        "obs_variance",
        "optimizer_success",
        "optimizer_message",
        "optimizer_n_iter",
        "optimizer_objective",
        "integration_method",
        "transform_kind",
        "transform_eps",
    ]
    out: Dict[str, Any] = {}
    for key in keys:
        if key not in fit:
            continue
        val = fit[key]
        if isinstance(val, np.ndarray):
            out[key] = val.astype(float).tolist()
        elif isinstance(val, (np.floating, float)):
            out[key] = float(val)
        elif isinstance(val, (np.integer, int)):
            out[key] = int(val)
        elif isinstance(val, (np.bool_, bool)):
            out[key] = bool(val)
        else:
            out[key] = str(val)
    return out


def run_one_panel(module: Any, cfg: PlotConfig, r: float, sigma: float, panel_index: int) -> Dict[str, Any]:
    panel_seed = cfg.seed + 1009 * panel_index + int(round(1000 * r)) + int(round(10000 * sigma))
    rng = np.random.default_rng(panel_seed)
    lira_cfg = make_lira_config(module, cfg, r=r, sigma=sigma)

    fhat_in, vhat_in, mu0_in, v0_in = module.sample_shadow_fhat_and_vhat(
        n_shadow=cfg.n_shadow,
        n=cfg.n,
        x0=cfg.x0,
        ell=cfg.ell,
        r=float(r),
        sigma=float(sigma),
        jitter=cfg.jitter,
        m_eps=cfg.m_eps,
        n_posterior_draws=cfg.L,
        rng=rng,
        membership="in",
    )
    fhat_out, vhat_out, mu0_out, v0_out = module.sample_shadow_fhat_and_vhat(
        n_shadow=cfg.n_shadow,
        n=cfg.n,
        x0=cfg.x0,
        ell=cfg.ell,
        r=float(r),
        sigma=float(sigma),
        jitter=cfg.jitter,
        m_eps=cfg.m_eps,
        n_posterior_draws=cfg.L,
        rng=rng,
        membership="out",
    )

    fit_fhat_in = module.fit_latent_density_for_stat(fhat_in, lira_cfg, rng)
    fit_fhat_out = module.fit_latent_density_for_stat(fhat_out, lira_cfg, rng)
    fit_vhat_in = module.fit_latent_density_for_vhat(vhat_in, lira_cfg)
    fit_vhat_out = module.fit_latent_density_for_vhat(vhat_out, lira_cfg)

    dp_info: Optional[Dict[str, Any]]
    if cfg.show_dp_epsilon:
        dp_info = epsilon_for_delta_tight_exp_1d(
            n=cfg.dp_n,
            ell=cfg.ell,
            r=float(r),
            sigma=float(sigma),
            L=cfg.L,
            delta=cfg.dp_delta,
            eta=cfg.dp_eta,
            grid_size=cfg.dp_grid_size,
            M_Y=cfg.dp_M_Y,
        )
        dp_epsilon = float(dp_info["Epsilon"])
    else:
        dp_info = None
        dp_epsilon = math.nan

    return {
        "r": float(r),
        "sigma": float(sigma),
        "epsilon": dp_epsilon,
        "dp_info": dp_info,
        "seed": int(panel_seed),
        "fhat_in": fhat_in,
        "fhat_out": fhat_out,
        "vhat_in": vhat_in,
        "vhat_out": vhat_out,
        "mu0_in": mu0_in,
        "mu0_out": mu0_out,
        "v0_in": v0_in,
        "v0_out": v0_out,
        "fit_fhat_in": fit_fhat_in,
        "fit_fhat_out": fit_fhat_out,
        "fit_vhat_in": fit_vhat_in,
        "fit_vhat_out": fit_vhat_out,
        "summary": {
            "fhat_in": finite_summary(fhat_in),
            "fhat_out": finite_summary(fhat_out),
            "vhat_in": finite_summary(vhat_in),
            "vhat_out": finite_summary(vhat_out),
            "logvhat_in": finite_summary(log_v_transform(vhat_in, cfg.transform_eps)),
            "logvhat_out": finite_summary(log_v_transform(vhat_out, cfg.transform_eps)),
            "mu0_in": finite_summary(mu0_in),
            "mu0_out": finite_summary(mu0_out),
            "v0_in": finite_summary(v0_in),
            "v0_out": finite_summary(v0_out),
        },
    }


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------


def set_matplotlib_for_paper() -> None:
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "figure.titlesize": 9.0,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
        }
    )


def clean_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.20, linewidth=0.6)
    ax.tick_params(direction="out")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune=None))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, prune=None))


def central_range(values: Sequence[np.ndarray], robust: bool, q: float, lower_floor: Optional[float] = None) -> Tuple[float, float]:
    all_values = np.concatenate([np.asarray(v, dtype=float).reshape(-1) for v in values])
    all_values = all_values[np.isfinite(all_values)]
    if all_values.size == 0:
        return 0.0, 1.0
    if robust:
        lo_q = 0.5 * (1.0 - q)
        hi_q = 1.0 - lo_q
        xmin, xmax = np.quantile(all_values, [lo_q, hi_q])
    else:
        xmin, xmax = np.min(all_values), np.max(all_values)
    xmin, xmax = float(xmin), float(xmax)
    if lower_floor is not None:
        xmin = max(float(lower_floor), xmin)
    span = max(xmax - xmin, 1e-8)
    pad = 0.06 * span
    xmin -= pad
    xmax += pad
    if lower_floor is not None:
        xmin = max(float(lower_floor), xmin)
    if not np.isfinite(xmin) or not np.isfinite(xmax) or xmin >= xmax:
        xmin, xmax = (0.0 if lower_floor is None else float(lower_floor)), 1.0
    return xmin, xmax


def clipped_for_hist(values: np.ndarray, xlim: Tuple[float, float]) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return values[(values >= xlim[0]) & (values <= xlim[1])]


def density_curve(module: Any, xs: np.ndarray, fit: Dict[str, Any]) -> np.ndarray:
    logdens = module.density_logpdf_1d(xs, fit)
    dens = np.exp(logdens)
    dens[~np.isfinite(dens)] = np.nan
    return dens


def smooth_density_curve(xs: np.ndarray, dens: np.ndarray, smooth_frac: float) -> np.ndarray:
    """Lightly smooth a plotted density curve with a Gaussian kernel.

    This is deliberately a display-only operation.  The fitted density model is
    still evaluated exactly as before, and the saved fitted parameters are not
    changed.  The smoothed curve is rescaled to preserve its numerical integral
    over the plotted x-grid.
    """
    xs = np.asarray(xs, dtype=float).reshape(-1)
    dens = np.asarray(dens, dtype=float).reshape(-1)
    if dens.size != xs.size or dens.size < 5 or smooth_frac <= 0.0:
        return dens

    finite = np.isfinite(dens)
    if np.count_nonzero(finite) < 3:
        return dens

    y = dens.copy()
    if not np.all(finite):
        idx = np.arange(y.size)
        y[~finite] = np.interp(idx[~finite], idx[finite], y[finite])

    sigma_grid = float(smooth_frac) * max(y.size - 1, 1)
    if sigma_grid < 0.5:
        return y

    radius = max(1, int(np.ceil(4.0 * sigma_grid)))
    offsets = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (offsets / sigma_grid) ** 2)
    kernel /= np.sum(kernel)

    padded = np.pad(y, pad_width=radius, mode="edge")
    smoothed = np.convolve(padded, kernel, mode="valid")
    smoothed = np.maximum(smoothed, 0.0)

    original_area = float(_trapezoid(np.maximum(y, 0.0), xs))
    smoothed_area = float(_trapezoid(smoothed, xs))
    if np.isfinite(original_area) and np.isfinite(smoothed_area) and original_area > 0.0 and smoothed_area > 0.0:
        smoothed *= original_area / smoothed_area
    return smoothed


def log_v_transform(values: np.ndarray, transform_eps: float) -> np.ndarray:
    """Map nonnegative v-hat samples to the latent coordinate phi=log(max(v, eps))."""
    values = np.asarray(values, dtype=float)
    return np.log(np.maximum(values, transform_eps))


def latent_logv_gmm_density(xs: np.ndarray, fit: Dict[str, Any]) -> np.ndarray:
    """Density of the fitted two-component GMM in phi=log(v) space.

    The original LiRA code stores the log-v GMM parameters as
    ``weights``, ``means`` and ``latent_variances`` inside a
    ``positive_log_gmm2`` fit.  Here we intentionally evaluate the density
    with respect to phi=log(v), so no 1/v Jacobian is included.
    """
    xs = np.asarray(xs, dtype=float).reshape(-1, 1)
    weights = np.asarray(fit["weights"], dtype=float).reshape(1, -1)
    means = np.asarray(fit["means"], dtype=float).reshape(1, -1)
    variances = np.asarray(fit["latent_variances"], dtype=float).reshape(1, -1)
    comp = np.exp(-0.5 * (np.log(2.0 * np.pi * variances) + (xs - means) ** 2 / variances))
    dens = np.sum(weights * comp, axis=1)
    dens[~np.isfinite(dens)] = np.nan
    return dens


def add_hist_panel(
    ax: plt.Axes,
    module: Any,
    result: Dict[str, Any],
    stat: str,
    xlim: Tuple[float, float],
    cfg: PlotConfig,
    is_first_panel: bool,
) -> None:
    if stat == "fhat":
        vals_in = result["fhat_in"]
        vals_out = result["fhat_out"]
        fit_in = result["fit_fhat_in"]
        fit_out = result["fit_fhat_out"]
        xlabel = r"$\widehat f_D(x_0)$"
        fit_name = "fitted latent GMM" if cfg.smooth_f_density and cfg.f_density_smooth_frac > 0.0 else "fitted GMM"
    elif stat == "vhat":
        # Plot the variance statistic in the latent coordinate used for fitting:
        # phi_v = log(max(v_hat, transform_eps)).  The fitted density overlay is
        # therefore the GMM density in phi_v-space, not the raw-v density.
        vals_in = log_v_transform(result["vhat_in"], cfg.transform_eps)
        vals_out = log_v_transform(result["vhat_out"], cfg.transform_eps)
        fit_in = result["fit_vhat_in"]
        fit_out = result["fit_vhat_out"]
        xlabel = r"$\log \widehat v_D(x_0)$"
        fit_name = "fitted GMM"
    else:
        raise ValueError(f"Unknown stat {stat!r}.")

    hist_in = clipped_for_hist(vals_in, xlim)
    hist_out = clipped_for_hist(vals_out, xlim)
    bins = np.linspace(xlim[0], xlim[1], cfg.bins + 1)

    color_in = "#4C78A8"
    color_out = "#F58518"
    line_in = "#1F4E79"
    line_out = "#9A4D00"

    ax.hist(
        hist_out,
        bins=bins,
        density=True,
        color=color_out,
        alpha=0.33,
        edgecolor="none",
        label=r"$H_{\rm out}$" if is_first_panel else None,
    )
    ax.hist(
        hist_in,
        bins=bins,
        density=True,
        color=color_in,
        alpha=0.40,
        edgecolor="none",
        label=r"$H_{\rm in}$" if is_first_panel else None,
    )

    xs = np.linspace(xlim[0], xlim[1], cfg.density_grid_size)
    if stat == "vhat":
        dens_in = latent_logv_gmm_density(xs, fit_in)
        dens_out = latent_logv_gmm_density(xs, fit_out)
    else:
        dens_in = density_curve(module, xs, fit_in)
        dens_out = density_curve(module, xs, fit_out)
        if cfg.smooth_f_density and cfg.f_density_smooth_frac > 0.0:
            dens_in = smooth_density_curve(xs, dens_in, cfg.f_density_smooth_frac)
            dens_out = smooth_density_curve(xs, dens_out, cfg.f_density_smooth_frac)
    ax.plot(xs, dens_out, color=line_out, linewidth=1.8, label=f"{fit_name}, out" if is_first_panel else None)
    ax.plot(xs, dens_in, color=line_in, linewidth=1.8, label=f"{fit_name}, in" if is_first_panel else None)

    if cfg.show_rug:
        ymin, ymax = ax.get_ylim()
        rug_height = 0.018 * ymax
        ax.vlines(hist_out[:: max(1, len(hist_out) // 350)], ymin, ymin + rug_height, color=line_out, alpha=0.35, linewidth=0.35)
        ax.vlines(hist_in[:: max(1, len(hist_in) // 350)], ymin + rug_height, ymin + 2 * rug_height, color=line_in, alpha=0.35, linewidth=0.35)
        ax.set_ylim(ymin, ymax)

    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("density")
    panel_title = rf"$r={result['r']:g}$, $\sigma={result['sigma']:g}$"
    if cfg.show_dp_epsilon:
        panel_title += rf", $\varepsilon\approx {format_epsilon_for_title(result.get('epsilon'))}$"
    ax.set_title(panel_title, pad=3)
    clean_axis(ax)

    # The log-v axis is already on a natural latent scale, so ordinary tick
    # formatting is preferable to scientific notation.


def make_figure(
    module: Any,
    results: Sequence[Dict[str, Any]],
    cfg: PlotConfig,
    stat: str,
    global_xlim: Optional[Tuple[float, float]],
) -> plt.Figure:
    n_panels = len(results)
    n_cols = max(1, min(cfg.n_cols, n_panels))
    n_rows = int(math.ceil(n_panels / n_cols))
    fig_height = cfg.panel_height * n_rows
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(cfg.figure_width, fig_height), squeeze=False)
    axes_flat = axes.reshape(-1)

    for i, result in enumerate(results):
        if global_xlim is None:
            if stat == "fhat":
                vals = [result["fhat_in"], result["fhat_out"]]
                xlim = central_range(vals, cfg.robust_xlim, cfg.range_quantile)
            else:
                vals = [
                    log_v_transform(result["vhat_in"], cfg.transform_eps),
                    log_v_transform(result["vhat_out"], cfg.transform_eps),
                ]
                xlim = central_range(vals, cfg.robust_xlim, cfg.range_quantile)
        else:
            xlim = global_xlim
        add_hist_panel(axes_flat[i], module, result, stat=stat, xlim=xlim, cfg=cfg, is_first_panel=(i == 0))

    for ax in axes_flat[n_panels:]:
        ax.axis("off")

    if n_panels > 0:
        handles, labels = axes_flat[0].get_legend_handles_labels()
        if handles:
            # A compact shared legend avoids repeated legend boxes in all panels.
            fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 1.015 if cfg.title is None else 1.055),
                ncol=min(4, len(labels)),
                frameon=False,
                handlelength=1.8,
                columnspacing=1.2,
            )

    stat_title = (
        r"$\widehat f_D(x_0)$ shadow distributions"
        if stat == "fhat"
        else r"$\log \widehat v_D(x_0)$ shadow distributions"
    )
    if cfg.title:
        fig.suptitle(cfg.title + " — " + stat_title, y=1.04)

    # Leave room for the shared legend.
    fig.tight_layout(rect=(0, 0, 1, 0.965 if cfg.title is None else 0.94))
    return fig


# -----------------------------------------------------------------------------
# Saving
# -----------------------------------------------------------------------------


def save_figures(fig: plt.Figure, cfg: PlotConfig, suffix: str) -> List[str]:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[str] = []
    for fmt in cfg.formats:
        path = out_dir / f"{cfg.basename}_{suffix}.{fmt}"
        fig.savefig(path, dpi=cfg.dpi if fmt.lower() in {"png", "jpg", "jpeg", "tif", "tiff"} else None)
        paths.append(str(path))
    return paths


def save_npz(results: Sequence[Dict[str, Any]], cfg: PlotConfig) -> str:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "r": np.array([res["r"] for res in results], dtype=float),
        "sigma": np.array([res["sigma"] for res in results], dtype=float),
        "epsilon": np.array([res.get("epsilon", np.nan) for res in results], dtype=float),
        "panel_seed": np.array([res["seed"] for res in results], dtype=int),
        "dp_M_Y": np.array(cfg.dp_M_Y),
        "dp_accountant_version": np.array(
            _REQUIRED_DP_ACCOUNTANT_VERSION if cfg.show_dp_epsilon else "not_used"
        ),
    }
    for i, res in enumerate(results):
        for name in ["fhat_in", "fhat_out", "vhat_in", "vhat_out", "mu0_in", "mu0_out", "v0_in", "v0_out"]:
            payload[f"panel{i}_{name}"] = np.asarray(res[name], dtype=float)
        payload[f"panel{i}_logvhat_in"] = log_v_transform(res["vhat_in"], cfg.transform_eps)
        payload[f"panel{i}_logvhat_out"] = log_v_transform(res["vhat_out"], cfg.transform_eps)
        for fit_name in ["fit_fhat_in", "fit_fhat_out", "fit_vhat_in", "fit_vhat_out"]:
            fit = res[fit_name]
            payload[f"panel{i}_{fit_name}_weights"] = np.asarray(fit["weights"], dtype=float)
            payload[f"panel{i}_{fit_name}_means"] = np.asarray(fit["means"], dtype=float)
            payload[f"panel{i}_{fit_name}_latent_variances"] = np.asarray(fit["latent_variances"], dtype=float)
            payload[f"panel{i}_{fit_name}_obs_variance"] = np.array(float(fit["obs_variance"]))
    path = out_dir / f"{cfg.basename}_samples_and_fits.npz"
    np.savez_compressed(path, **payload)
    return str(path)


def save_summary(results: Sequence[Dict[str, Any]], cfg: PlotConfig, figure_paths: Dict[str, List[str]], npz_path: Optional[str]) -> str:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "config": asdict(cfg),
        "dp_accountant_version": (
            _REQUIRED_DP_ACCOUNTANT_VERSION if cfg.show_dp_epsilon else None
        ),
        "figure_paths": figure_paths,
        "npz_path": npz_path,
        "panels": [],
    }
    for i, res in enumerate(results):
        summary["panels"].append(
            {
                "panel": i,
                "r": res["r"],
                "sigma": res["sigma"],
                "epsilon": res.get("epsilon", math.nan),
                "dp_info": res.get("dp_info"),
                "seed": res["seed"],
                "summary": res["summary"],
                "fit_fhat_in": fit_to_jsonable(res["fit_fhat_in"]),
                "fit_fhat_out": fit_to_jsonable(res["fit_fhat_out"]),
                "fit_vhat_in": fit_to_jsonable(res["fit_vhat_in"]),
                "fit_vhat_out": fit_to_jsonable(res["fit_vhat_out"]),
            }
        )
    path = out_dir / f"{cfg.basename}_summary.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return str(path)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main() -> None:
    cfg, pairs = parse_args()
    if cfg.show_dp_epsilon:
        _require_tight_dp_utils()
    set_matplotlib_for_paper()
    module = load_lira_module(cfg.lira_script)

    print("Generating latent LiRA histogram examples")
    print(f"  lira script: {Path(cfg.lira_script).expanduser().resolve()}")
    print(f"  pairs: {pairs}")
    print(f"  n_shadow per hypothesis: {cfg.n_shadow}")
    if cfg.show_dp_epsilon:
        print(
            "  DP annotation: "
            f"n={cfg.dp_n}, delta={cfg.dp_delta:g}, eta={cfg.dp_eta:g}, "
            f"M_Y={cfg.dp_M_Y:g}, L={cfg.L}, "
            f"accountant={_REQUIRED_DP_ACCOUNTANT_VERSION}"
        )
    print(f"  output directory: {Path(cfg.out_dir).resolve()}")

    results: List[Dict[str, Any]] = []
    for i, (r, sigma) in enumerate(pairs):
        print(f"[{i + 1}/{len(pairs)}] Sampling and fitting r={r:g}, sigma={sigma:g} ...", flush=True)
        res = run_one_panel(module, cfg, r=r, sigma=sigma, panel_index=i)
        results.append(res)
        f_in = res["summary"]["fhat_in"]
        f_out = res["summary"]["fhat_out"]
        v_in = res["summary"]["vhat_in"]
        v_out = res["summary"]["vhat_out"]
        eps_msg = ""
        if cfg.show_dp_epsilon:
            eps_msg = f"; epsilon≈{format_epsilon_plain(res.get('epsilon'))}"
        print(
            "    medians: "
            f"f_in={f_in['q50']:.4g}, f_out={f_out['q50']:.4g}; "
            f"v_in={v_in['q50']:.4g}, v_out={v_out['q50']:.4g}"
            f"{eps_msg}",
            flush=True,
        )

    if cfg.share_x:
        f_xlim = central_range(
            [arr for res in results for arr in (res["fhat_in"], res["fhat_out"])],
            robust=cfg.robust_xlim,
            q=cfg.range_quantile,
        )
        v_xlim = central_range(
            [
                log_v_transform(arr, cfg.transform_eps)
                for res in results
                for arr in (res["vhat_in"], res["vhat_out"])
            ],
            robust=cfg.robust_xlim,
            q=cfg.range_quantile,
        )
    else:
        f_xlim = None
        v_xlim = None

    figure_paths: Dict[str, List[str]] = {}
    fig_f = make_figure(module, results, cfg, stat="fhat", global_xlim=f_xlim)
    figure_paths["fhat"] = save_figures(fig_f, cfg, suffix="f_space")
    plt.close(fig_f)

    fig_v = make_figure(module, results, cfg, stat="vhat", global_xlim=v_xlim)
    figure_paths["logv"] = save_figures(fig_v, cfg, suffix="logv_space")
    plt.close(fig_v)

    npz_path: Optional[str] = None
    if cfg.save_npz:
        npz_path = save_npz(results, cfg)

    summary_path: Optional[str] = None
    if cfg.save_summary_json:
        summary_path = save_summary(results, cfg, figure_paths=figure_paths, npz_path=npz_path)

    print("Saved figures:")
    for stat, paths in figure_paths.items():
        for path in paths:
            print(f"  {stat}: {path}")
    if npz_path:
        print(f"Saved samples/fits: {npz_path}")
    if summary_path:
        print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
