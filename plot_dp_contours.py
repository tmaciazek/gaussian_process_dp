"""Compare three DP bounds for GP posterior sampling.

Panels:
    1. general bounded-diagonal kernel with bounded responses;
    2. unit-diagonal kernel with bounded responses;
    3. unit-diagonal kernel with fixed noiseless RKHS responses.

The panels share a log10(epsilon) scale. PDF and PNG figures and the
underlying NumPy arrays are saved.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
from pathlib import Path
from types import ModuleType

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm, patheffects, ticker


def _load_dp_utils() -> ModuleType:
    """Load the unit-diagonal accountant next to this script."""
    path = Path(__file__).resolve().with_name("dp_utils.py")
    if path.is_file():
        spec = importlib.util.spec_from_file_location("gp_dp_utils_tight", path)
        if spec is not None and spec.loader is not None:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            if hasattr(module, "rdp_bound_components"):
                return module
    raise ImportError("Place the updated dp_utils.py beside this script.")


DP = _load_dp_utils()


def _sensitivity_curves(
    *,
    rs: np.ndarray,
    n: int,
    kappa: float,
    M_Y: float,
    rkhs_norm: float,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    generic = np.empty(len(rs), dtype=float)
    unit_diagonal = np.empty(len(rs), dtype=float)
    coupled = np.empty(len(rs), dtype=float)
    operator = np.empty(len(rs), dtype=float)
    rkhs = np.empty(len(rs), dtype=float)

    for index, r in enumerate(rs):
        # With kappa=0 the generic sensitivity formulas use only V_n <= 1.
        generic[index] = DP.delta_n_generic(
            n=n, r=float(r), kappa=0.0, M_Y=M_Y, tolerance=tolerance,
        )
        components = DP.generic_sensitivity_components(
            n=n,
            r=float(r),
            kappa=kappa,
            M_Y=M_Y,
            tolerance=tolerance,
        )
        coupled[index] = components["coupled"]
        operator[index] = components["operator"]
        unit_diagonal[index] = components["minimum"]
        rkhs[index] = DP.delta_n_rkhs(
            n=n,
            r=float(r),
            kappa=kappa,
            rkhs_norm=rkhs_norm,
        )

    return generic, unit_diagonal, coupled, operator, rkhs


def _generic_epsilon(
    *,
    r: float,
    sigma: float,
    sensitivity: float,
    L: int,
    delta: float,
    beta_safety: float,
    grid_size: int,
    xatol: float,
) -> float:
    """Convert the variance-based RDP bound using V_n,V_{n+1} <= 1."""
    variance_bound = 1.0
    tau = variance_bound / (r * r)

    def objective(beta: float) -> float:
        alpha = 1.0 + beta / tau
        if alpha <= 1.0:
            return math.inf
        rdp = DP.rdp_bound_tight(
            alpha=alpha, v=variance_bound, r=r, sigma=sigma,
            sensitivity=sensitivity, tau=tau,
        )
        return DP.improved_rdp_to_dp(alpha=alpha, rdp_epsilon=rdp, L=L, delta=delta)

    epsilon, _ = DP._minimize_over_beta(objective, beta_safety, grid_size, xatol)
    return max(0.0, epsilon)


def compute_epsilon_grids(
    *,
    sigmas: np.ndarray,
    rs: np.ndarray,
    generic_sensitivity: np.ndarray,
    unit_diagonal_sensitivity: np.ndarray,
    rkhs_sensitivity: np.ndarray,
    n: int,
    kappa: float,
    L: int,
    delta_dp: float,
    M_Y: float,
    rkhs_norm: float,
    beta_safety: float,
    alpha_grid_size: int,
    xatol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the general, unit-diagonal, and RKHS epsilon grids."""
    shape = (len(rs), len(sigmas))
    epsilon_generic = np.empty(shape, dtype=float)
    epsilon_unit_diagonal = np.empty(shape, dtype=float)
    epsilon_rkhs = np.empty(shape, dtype=float)

    total = len(rs) * len(sigmas)
    completed = 0
    report_every = max(1, len(rs) // 10)

    for i, r in enumerate(rs):
        for j, sigma in enumerate(sigmas):
            common = dict(
                r=float(r),
                sigma=float(sigma),
                L=L,
                delta=delta_dp,
                beta_safety=beta_safety,
                grid_size=alpha_grid_size,
                xatol=xatol,
            )
            epsilon_generic[i, j] = _generic_epsilon(
                **common,
                sensitivity=float(generic_sensitivity[i]),
            )

            unit_diagonal = dict(common, n=n, kappa=kappa, M_Y=M_Y)
            epsilon_unit_diagonal[i, j] = DP.epsilon_for_delta(
                **unit_diagonal,
                model="generic",
                sensitivity_override=float(unit_diagonal_sensitivity[i]),
            )
            epsilon_rkhs[i, j] = DP.epsilon_for_delta(
                **unit_diagonal,
                model="rkhs",
                rkhs_norm=rkhs_norm,
                sensitivity_override=float(rkhs_sensitivity[i]),
            )
            completed += 1

        if (i + 1) % report_every == 0 or i + 1 == len(rs):
            print(f"Finished {completed}/{total} parameter pairs")

    return epsilon_generic, epsilon_unit_diagonal, epsilon_rkhs


def _positive_log10(values: np.ndarray) -> np.ndarray:
    floor = np.finfo(float).tiny
    return np.log10(np.maximum(values, floor))


def _add_epsilon_panel(
    *,
    ax: plt.Axes,
    sigma_mesh: np.ndarray,
    r_mesh: np.ndarray,
    log10_epsilon: np.ndarray,
    levels: np.ndarray,
    threshold_levels: np.ndarray,
    title: str,
):
    filled = ax.contourf(
        sigma_mesh,
        r_mesh,
        log10_epsilon,
        levels=levels,
        extend="both",
        cmap=cm.Greys,
    )

    finite = log10_epsilon[np.isfinite(log10_epsilon)]
    if finite.size:
        active = threshold_levels[
            (threshold_levels >= np.min(finite))
            & (threshold_levels <= np.max(finite))
        ]
        if active.size:
            contours = ax.contour(
                sigma_mesh,
                r_mesh,
                log10_epsilon,
                levels=active,
                linewidths=1.5,
                colors="black",
            )
            labels = {
                0.0: r"$\varepsilon=1$",
                1.0: r"$\varepsilon=10$",
                2.0: r"$\varepsilon=100$",
            }
            label_artists = ax.clabel(
                contours,
                fmt=labels,
                inline=False,
                use_clabeltext=True,
                fontsize=17,
            )
            for label in label_artists:
                # A narrow halo keeps the text legible
                label.set_path_effects(
                    [
                        patheffects.Stroke(linewidth=10, foreground="white"),
                        patheffects.Normal(),
                    ]
                )

    ax.set_title(title, fontsize=22)
    return filled


def _configure_axes(
    axes: np.ndarray,
    sigma_min: float,
    sigma_max: float,
    r_min: float,
    r_max: float,
) -> None:
    default_ticks = np.asarray([0.1, 0.5, 1.0, 5.0, 10.0])
    sigma_ticks = default_ticks[
        (default_ticks >= sigma_min) & (default_ticks <= sigma_max)
    ]
    r_ticks = default_ticks[(default_ticks >= r_min) & (default_ticks <= r_max)]

    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$\sigma$", fontsize=22)
        ax.tick_params(axis="both", labelsize=18)
        if sigma_ticks.size:
            ax.xaxis.set_major_locator(ticker.FixedLocator(sigma_ticks))
            ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
        if r_ticks.size:
            ax.yaxis.set_major_locator(ticker.FixedLocator(r_ticks))
            ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))

    axes[0].set_ylabel(r"$r$", fontsize=22)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare general, unit-diagonal, and RKHS GP-posterior DP bounds."
    )
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--kappa", type=float, default=math.sqrt(0.1),
                        help="kernel correlation floor for the two unit-diagonal panels")
    parser.add_argument("--L", type=int, default=1)
    parser.add_argument("--delta-dp", type=float, default=1e-4)
    parser.add_argument("--M-Y", type=float, default=1.0)
    parser.add_argument("--rkhs-norm", type=float, default=1.0)

    parser.add_argument("--sigma-min", type=float, default=0.1)
    parser.add_argument("--sigma-max", type=float, default=10.0)
    parser.add_argument("--r-min", type=float, default=0.1)
    parser.add_argument("--r-max", type=float, default=10.0)
    parser.add_argument("--num-grid", type=int, default=80)

    parser.add_argument("--beta-safety", type=float, default=1e-8)
    parser.add_argument("--alpha-grid-size", type=int, default=100)
    parser.add_argument("--xatol", type=float, default=1e-7)
    parser.add_argument("--sensitivity-tolerance", type=float, default=1e-10)

    parser.add_argument("--output-prefix", type=str,
                        default="dp_plots")
    parser.add_argument("--dpi", type=int, default=250)
    args = parser.parse_args()

    if args.num_grid < 2:
        parser.error("--num-grid must be at least 2")
    if args.sigma_min <= 0 or args.sigma_max <= args.sigma_min:
        parser.error("require 0 < --sigma-min < --sigma-max")
    if args.r_min <= 0 or args.r_max <= args.r_min:
        parser.error("require 0 < --r-min < --r-max")

    sigmas = np.logspace(
        np.log10(args.sigma_min), np.log10(args.sigma_max), args.num_grid
    )
    rs = np.logspace(np.log10(args.r_min), np.log10(args.r_max), args.num_grid)
    sigma_mesh, r_mesh = np.meshgrid(sigmas, rs)

    print("Computing the sensitivity curves...")
    generic_delta, unit_diagonal_delta, coupled_delta, operator_delta, rkhs_delta = (
        _sensitivity_curves(
            rs=rs,
            n=args.n,
            kappa=args.kappa,
            M_Y=args.M_Y,
            rkhs_norm=args.rkhs_norm,
            tolerance=args.sensitivity_tolerance,
        )
    )

    print("Computing the epsilon grids...")
    epsilon_generic, epsilon_unit_diagonal, epsilon_rkhs = compute_epsilon_grids(
        sigmas=sigmas,
        rs=rs,
        generic_sensitivity=generic_delta,
        unit_diagonal_sensitivity=unit_diagonal_delta,
        rkhs_sensitivity=rkhs_delta,
        n=args.n,
        kappa=args.kappa,
        L=args.L,
        delta_dp=args.delta_dp,
        M_Y=args.M_Y,
        rkhs_norm=args.rkhs_norm,
        beta_safety=args.beta_safety,
        alpha_grid_size=args.alpha_grid_size,
        xatol=args.xatol,
    )

    epsilon_levels = np.arange(0.0, 7.0, 1.0)
    threshold_levels = np.asarray([0.0, 1.0, 2.0])

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12.0, 5.2),
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )
    _configure_axes(
        axes,
        sigma_min=args.sigma_min,
        sigma_max=args.sigma_max,
        r_min=args.r_min,
        r_max=args.r_max,
    )

    panels = (
        (epsilon_generic, "General kernel\n Bounded responses"),
        (epsilon_rkhs, "General kernel\n RKHS responses"),
    )
    for ax, (epsilon, title) in zip(axes, panels):
        epsilon_filled = _add_epsilon_panel(
            ax=ax,
            sigma_mesh=sigma_mesh,
            r_mesh=r_mesh,
            log10_epsilon=_positive_log10(epsilon),
            levels=epsilon_levels,
            threshold_levels=threshold_levels,
            title=title,
        )

    epsilon_bar = fig.colorbar(epsilon_filled, ax=axes, location="right")
    epsilon_bar.set_label(r"$\log_{10}(\varepsilon)$", fontsize=18)
    epsilon_bar.ax.tick_params(labelsize=18)

    output_prefix = Path(args.output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = output_prefix.with_suffix(".pdf")
    png_path = output_prefix.with_suffix(".png")
    npz_path = output_prefix.with_suffix(".npz")

    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    saved_arrays = dict(
        sigmas=sigmas,
        rs=rs,
        epsilon_generic=epsilon_generic,
        epsilon_middle=epsilon_unit_diagonal,
        epsilon_unit_diagonal=epsilon_unit_diagonal,
        epsilon_rkhs=epsilon_rkhs,
        generic_sensitivity=generic_delta,
        unit_diagonal_sensitivity=unit_diagonal_delta,
        coupled_sensitivity=coupled_delta,
        operator_sensitivity=operator_delta,
        rkhs_sensitivity=rkhs_delta,
        epsilon_levels=epsilon_levels,
        n=args.n,
        kappa=args.kappa,
        L=args.L,
        delta_dp=args.delta_dp,
        M_Y=args.M_Y,
        rkhs_norm=args.rkhs_norm,
        accountant_version=DP.ACCOUNTANT_VERSION,
    )
    np.savez(npz_path, **saved_arrays)

    print(f"Saved {pdf_path}")
    print(f"Saved {png_path}")
    print(f"Saved {npz_path}")


if __name__ == "__main__":
    main()
