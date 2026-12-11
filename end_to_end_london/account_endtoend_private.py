#!/usr/bin/env python3
r"""Account for GP tuning and posterior sampling over a public staircase.

For unit-diagonal kernels use kappa=0, V_n=1 and tau=1/r^2. The
lengthscale is free within any separately imposed public lengthscale bounds.
Use the same record replacement, hidden fresh minibatches and Laplace
centering conventions as account_private_gp_tuning.py.

Grid only the public r interval (256 evenly spaced points by default).
At each r, solve continuously in s=omega-1 for the smallest admissible
sigma in its public interval. Store the order and its sampling epsilon
as a feasibility witness. The tuner must output in the union of the
upper-right rectangles starting at the stored corners, within the public
r and sigma limits. Both GP mean bounds used here are monotone in r and
sigma at fixed order. The maximum of the corner profiles is therefore
the sampling envelope over those rectangles. The common order range
is 1 < alpha < 1 + r_min^2, where r_min is the first retained ridge.

Use the sandwich bound with the supplied generic sensitivity and the
same-order unit-diagonal bounded-response mean bound. Each bound is
A_omega(r) + B_omega(r)/sigma^2. The convex functions
s (L A_{1+s} + c_delta(1+s) - E + t L B_{1+s}) for fixed t >= 0
allow continuous searches in s with no order grid, separately for the
two mean bounds. Here E is the sampling cap minus a numerical margin and
t is inverse sigma squared. Each retained corner is checked at its
stored order before accepting it.

The script accounts for the tuner and exports its admissible region.
The optional output JSON contains the corners, checks, and composed
bound. Membership of a point can be checked with --check R SIGMA.
Uses floating-point arithmetic with the source accountant's padding.

Requirements: Python >=3.10, NumPy, SciPy and the supplied dp_utils.py.

Example:
  python account_private_gp_tuning_staircase.py --dp-utils dp_utils.py \
    --n 1000 --epsilon0 5 --region-margin 1 \
    --min-r 3 --max-r 20 --min-sigma 0.1 --max-sigma 1 \
    --M-aux 2 --epsilon-1 0.5 --out private_gp_staircase.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import math
import sys
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import gammaln, logsumexp


def padded_upper(x: float) -> float:
    """Small floating-point allowance, separate from optimisation accuracy."""
    if not math.isfinite(x):
        return x
    return math.nextafter(x + 2e-12 * (1.0 + abs(x)), math.inf)


def json_safe(value):
    """Strict JSON; infinities (for example a disabled tuner) become null."""
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    return value


def laplace_rdp(alpha: float, epsilon: float) -> float:
    """Exact RDP of sensitivity / Laplace-scale = epsilon."""
    if alpha <= 1 or epsilon < 0:
        raise ValueError("Require alpha>1 and epsilon>=0")
    if epsilon == 0:
        return 0.0
    if epsilon < 1e-5:
        # Avoid subtracting two O(epsilon) terms to obtain O(epsilon^2).
        # The pure-DP -> zCDP bound gives this conservative fallback.
        return alpha * epsilon * epsilon / 2.0
    s = alpha - 1.0
    # logsumexp in a form that avoids overflow at large alpha*epsilon.
    correction = math.log1p(s / (2.0 * alpha - 1.0)
                            * math.expm1(-(2.0 * alpha - 1.0) * epsilon))
    return max(0.0, epsilon + correction / s)


class WangTuning:
    """Theorem 9, Gaussian base mechanism, replace-one adjacency."""

    def __init__(self, n, steps, batch_size, clip, noise_sd, gradient_mode):
        self.steps = steps
        self.q = batch_size / n
        self.sensitivity = 2.0 * clip
        if gradient_mode == "per-example-mean":
            self.sensitivity /= batch_size
        self.z = (noise_sd / self.sensitivity
                  if self.sensitivity > 0 else math.inf)

    @lru_cache(maxsize=2048)
    def integer_rdp(self, order: int) -> float:
        if order <= 1 or self.steps == 0 or math.isinf(self.z):
            return 0.0
        inverse_z2 = 1.0 / (self.z * self.z)
        base = 0.5 * order * inverse_z2
        if self.q == 1.0:
            return base
        # A_2 = min(4*(exp(1/z^2)-1), 2*exp(1/z^2)).
        log_expm1 = (math.log(math.expm1(inverse_z2)) if inverse_z2 < 50
                     else inverse_z2 + math.log1p(-math.exp(-inverse_z2)))
        log_a2 = min(math.log(4.0) + log_expm1,
                     math.log(2.0) + inverse_z2)
        log_q = math.log(self.q)
        terms = [math.log(order * (order - 1) / 2.0) + 2 * log_q + log_a2]
        if order >= 3:
            j = np.arange(3, order + 1, dtype=float)
            log_choose = gammaln(order + 1) - gammaln(j + 1) - gammaln(order - j + 1)
            terms.extend(log_choose + j * log_q + math.log(2.0)
                         + 0.5 * j * (j - 1) * inverse_z2)
        log_moment = float(np.logaddexp(0.0, logsumexp(terms)))
        return min(base, log_moment / (order - 1))

    def rdp(self, alpha: float) -> float:
        if self.steps == 0 or math.isinf(self.z):
            return 0.0
        base = alpha / (2.0 * self.z * self.z)
        if self.q == 1.0 or alpha > 4096:
            # Above the summation limit use a valid Gaussian base bound.
            return self.steps * base
        lo = math.floor(alpha)
        hi = lo + 1
        weight = alpha - lo
        k_lo = (lo - 1) * self.integer_rdp(lo) if lo > 1 else 0.0
        k_hi = (hi - 1) * self.integer_rdp(hi)
        interpolated = ((1 - weight) * k_lo + weight * k_hi) / (alpha - 1)
        return self.steps * min(base, interpolated)


def load_accountant(path: Path):
    path = path.expanduser().resolve(strict=True)
    spec = importlib.util.spec_from_file_location("gp_sampling_accountant", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load sampling accountant {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "delta_n_generic", None)):
        raise ValueError("Use the supplied dp_utils.py with delta_n_generic")
    return module, path, hashlib.sha256(path.read_bytes()).hexdigest()


def scaled_conversion(s, delta):
    """Return s times the improved conversion at order 1+s."""
    return -math.log(delta) - math.log1p(s) - s * math.log1p(1.0 / s)


def epsilon_upper(rdp, s, delta):
    total = rdp + scaled_conversion(s, delta) / s
    return max(0.0, padded_upper(total)) if math.isfinite(total) else math.inf


def scaled_covariance_rdp(s, q):
    """Return s psi_(1+s)(1/q), q = r^2, with 0 < s < q."""
    if s <= q / 2.0:
        argument = (s / q) * ((1.0 + s) / (q + 1.0))
        return -0.5 * math.log1p(-argument)
    return -0.5 * (math.log((q - s) / q) + math.log1p(s / (q + 1.0)))


def order_offsets(q):
    """Offsets of the first and last representable orders inside (1, 1+q)."""
    return math.ulp(1.0), math.nextafter(1.0 + q, 1.0) - 1.0


@dataclass(frozen=True)
class PublicRanges:
    min_r: float
    max_r: float
    min_sigma: float
    max_sigma: float

    def __post_init__(self):
        for name, lo, hi in (("r", self.min_r, self.max_r),
                             ("sigma", self.min_sigma, self.max_sigma)):
            if not (math.isfinite(lo) and math.isfinite(hi) and 0 <= lo <= hi and hi > 0):
                raise ValueError(f"Require finite public {name} bounds with 0 <= min <= max and max > 0")
        if not math.isfinite(self.max_r * self.max_r):
            raise ValueError("The squared maximum ridge must be finite")

    def contains(self, r, sigma):
        return (0 < r <= self.max_r and r >= self.min_r
                and 0 < sigma <= self.max_sigma and sigma >= self.min_sigma)


@dataclass(frozen=True)
class RidgeProfile:
    r: float
    n: int
    M_Y: float
    sensitivity: float

    @property
    def q(self):
        return self.r * self.r

    def scaled_mean_bounds(self, s):
        """Return s B_(1+s)(r) for the two same-order upper bounds."""
        q = self.q
        alpha = 1.0 + s
        margin = q - s
        sandwich = (
            0.5 * self.sensitivity**2 * s * alpha * ((q + 1.0) / margin)
        )
        # The regular factor is the supremum over v in [0,1]. Each term
        # at fixed v decreases with q, and s times it is convex in s.
        v = min(1.0, q / math.sqrt(alpha))
        regular = (alpha * v / (q + alpha * v)) / (q + v)
        residual = 1.0 + math.sqrt(self.n - 1) / self.r
        unit_diagonal = 0.5 * self.M_Y**2 * (
            s * regular * residual**2 + s / margin + (self.n + s) / q
        )
        return sandwich, unit_diagonal

    def rdp(self, s, sigma):
        covariance = scaled_covariance_rdp(s, self.q)
        mean = min(self.scaled_mean_bounds(s)) / sigma / sigma
        return (covariance + mean) / s


@dataclass(frozen=True)
class StaircaseCorner:
    profile: RidgeProfile
    sigma: float
    witness_alpha: float
    sampling_epsilon_upper: float

    @property
    def r(self):
        return self.profile.r

    def as_dict(self):
        return {
            "r": self.r,
            "sigma": self.sigma,
            "witness_alpha": self.witness_alpha,
            "sampling_epsilon_upper": self.sampling_epsilon_upper,
        }


def covariance_budget_interval(q, L, delta, epsilon):
    """Bracket the interval where covariance and conversion leave mean budget."""
    lo, hi = order_offsets(q)
    if hi < lo:
        return None

    def slack(s):
        return s * epsilon - L * scaled_covariance_rdp(s, q) - scaled_conversion(s, delta)

    def slope(s):
        covariance_slope = 0.5 * (1.0 / (q - s) - 1.0 / (q + 1.0 + s))
        return epsilon - L * covariance_slope + math.log1p(1.0 / s)

    # Slack is strictly concave, so a derivative root locates its maximum.
    if slope(lo) <= 0:
        peak = lo
    elif slope(hi) >= 0:
        peak = hi
    else:
        peak = brentq(slope, lo, hi, xtol=math.ulp(1.0))
    if slack(peak) <= 0:
        return None
    left = lo if slack(lo) >= 0 else brentq(slack, lo, peak, xtol=math.ulp(1.0))
    right = hi if slack(hi) >= 0 else brentq(slack, peak, hi, xtol=math.ulp(1.0))
    return left, peak, right, slack


def least_sigma_corner(profile, interval, ranges, L, delta, epsilon_cap):
    """Optimise the witness order, then certify the corner at that order."""
    lo, peak, hi, slack = interval
    candidates = [lo, peak, hi]
    if hi > lo:
        # For each branch, precision >= t is the convex sublevel condition
        # t L s B_(1+s) - slack(s) <= 0 for t >= 0. Optimise separately:
        # the best precision for the minimum mean bound is the better peak.
        for branch in (0, 1):
            optimum = minimize_scalar(
                lambda s: -slack(s) / (L * profile.scaled_mean_bounds(s)[branch]),
                bounds=(lo, hi), method="bounded",
                options={"xatol": max(math.ulp(1.0), 1e-10 * (hi - lo))},
            )
            candidates.append(float(optimum.x))

    best = None
    for s in candidates:
        alpha = 1.0 + s
        s = alpha - 1.0
        if not (1.0 < alpha < 1.0 + profile.q and 0 < s < profile.q):
            continue
        available = slack(s)
        if available <= 0:
            continue
        scaled_mean = min(profile.scaled_mean_bounds(s))
        required_sigma = math.sqrt(L * scaled_mean / available)
        sigma = min(ranges.max_sigma,
                    max(ranges.min_sigma, math.nextafter(required_sigma, math.inf)))
        epsilon = epsilon_upper(L * profile.rdp(s, sigma), s, delta)
        if epsilon <= epsilon_cap and (
            best is None or (sigma, epsilon) < (best.sigma, best.sampling_epsilon_upper)
        ):
            best = StaircaseCorner(profile, sigma, alpha, epsilon)
    return best


class SamplingStaircase:
    """Public membership oracle and exact corner maximum of the sampling bound."""

    def __init__(self, accountant, n, delta, epsilon_cap, L, M_Y, ranges,
                 grid_size=256, frontier_tol=1e-4):
        if n < 2 or L < 1 or not math.isfinite(M_Y) or M_Y <= 0:
            raise ValueError("Require n >= 2, L >= 1 and finite M_Y > 0")
        if not 0 < delta < 1 or not math.isfinite(epsilon_cap):
            raise ValueError("Require 0 < delta < 1 and a finite sampling cap")
        if not 0 <= frontier_tol < epsilon_cap:
            raise ValueError("Require 0 <= frontier-tol < epsilon0 - region-margin")
        if grid_size < 1 or (ranges.min_r < ranges.max_r and grid_size < 2):
            raise ValueError("A nontrivial ridge interval needs at least two grid points")

        self.L, self.ranges = L, ranges
        self.epsilon_cap = epsilon_cap
        self.frontier_epsilon = epsilon_cap - frontier_tol
        self.grid_size = grid_size
        corners = []
        ridges = np.unique(np.linspace(ranges.min_r, ranges.max_r, grid_size))
        self.ridges_checked = int(np.count_nonzero(ridges > 0))
        supports_unit_diagonal = (
            "unit_diagonal" in inspect.signature(accountant.delta_n_generic).parameters
        )
        sensitivity_opts = {"unit_diagonal": True} if supports_unit_diagonal else {}
        for ridge in ridges:
            r = float(ridge)
            q = r * r
            interval = covariance_budget_interval(q, L, delta, self.frontier_epsilon)
            if interval is None:
                continue
            sensitivity = float(accountant.delta_n_generic(n, r, 0.0, M_Y, **sensitivity_opts))
            if not math.isfinite(sensitivity) or sensitivity <= 0:
                raise ValueError(f"Expected a finite positive sensitivity bound at r={r:g}")
            profile = RidgeProfile(r, n, M_Y, sensitivity)
            corner = least_sigma_corner(profile, interval, ranges, L, delta, epsilon_cap)
            if corner is not None and (not corners or corner.sigma < corners[-1].sigma):
                corners.append(corner)
        if not corners:
            raise ValueError("No certified staircase corners found in the supplied ranges")

        self.corners = tuple(corners)
        self.r_min = self.corners[0].r
        self.alpha_max = 1.0 + self.corners[0].profile.q

    def membership_corner(self, r, sigma):
        if self.ranges.contains(r, sigma):
            for corner in reversed(self.corners):
                if r >= corner.r:
                    return corner if sigma >= corner.sigma else None
        return None

    def contains(self, r, sigma):
        return self.membership_corner(r, sigma) is not None

    def evaluate(self, r, sigma):
        corner = self.membership_corner(r, sigma)
        return {
            "r": r,
            "sigma": sigma,
            "in_Theta_pub": corner is not None,
            "certificate": corner.as_dict() if corner is not None else None,
        }

    def rdp(self, alpha):
        """Return the L-draw envelope at a specified common order."""
        if not 1.0 < alpha < self.alpha_max:
            raise ValueError(f"Order must be inside (1, {self.alpha_max:.17g})")
        s = alpha - 1.0
        bound, corner = max(
            ((self.L * corner.profile.rdp(s, corner.sigma), corner)
             for corner in self.corners),
            key=lambda pair: pair[0],
        )
        return {"upper": padded_upper(bound), "maximizing_corner": corner.as_dict()}


def compose(staircase, tuning, epsilon_1, delta, alpha=None):
    evaluated = {}

    def assess(order):
        if order not in evaluated:
            sample = staircase.rdp(order)
            tune = tuning.rdp(order)
            center = laplace_rdp(order, epsilon_1)
            s = order - 1.0
            conversion = scaled_conversion(s, delta) / s
            epsilon = epsilon_upper(sample["upper"] + tune + center, s, delta)
            evaluated[order] = {
                "alpha": order, "epsilon_upper": epsilon,
                "sampling_rdp_upper": sample["upper"],
                "tuning_rdp": tune, "centering_rdp": center,
                "conversion_term": conversion,
                "sampling_envelope": sample,
            }
        return evaluated[order]["epsilon_upper"]

    if alpha is not None:
        assess(alpha)
    else:
        lo, hi = order_offsets(staircase.r_min**2)
        assess(1.0 + lo)
        assess(1.0 + hi)
        if hi > lo:
            # A logarithmic offset covers small and large orders in one
            # continuous search. Every assessed order gives an upper bound.
            def objective(log_s):
                order = min(1.0 + hi, max(1.0 + lo, 1.0 + math.exp(log_s)))
                return assess(order)

            optimum = minimize_scalar(
                objective, bounds=(math.log(lo), math.log(hi)), method="bounded",
                options={"xatol": 1e-9, "maxiter": 150},
            )
            objective(float(optimum.x))
    return min(evaluated.values(), key=lambda row: row["epsilon_upper"])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dp-utils", type=Path, default=Path("dp_utils.py"))
    parser.add_argument("--n", type=int, required=True, help="Public size of the fixed training table")
    parser.add_argument("--delta", type=float, help="DP delta (default: n**(-1.1))")
    parser.add_argument("--epsilon0", type=float, default=5.0)
    parser.add_argument("--region-margin", type=float, default=1.0)
    parser.add_argument("--frontier-tol", type=float, default=1e-4,
                        help="Subtract this from the sampling cap when solving for corners")
    parser.add_argument("--L", type=int, default=1)
    parser.add_argument("--M-Y", dest="M_Y", type=float, default=1.0)
    for name in ("r", "sigma"):
        for end in ("min", "max"):
            parser.add_argument(f"--{end}-{name}", f"--{name}-{end}", dest=f"{end}_{name}",
                                type=float, required=True, help=f"Public inclusive {end}imum {name}")
    parser.add_argument("--grid-size", "--r-grid-size", type=int, default=256,
                        help="Number of evenly spaced public ridge values (default: 256)")
    parser.add_argument("--steps", "--T", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--grad-noise-sd", type=float, default=20.0)
    parser.add_argument("--gradient-mode", choices=("batch", "per-example-mean"), default="batch")
    parser.add_argument("--M-aux", dest="M_aux", type=float)
    parser.add_argument("--epsilon-1", type=float, default=0.5)
    parser.add_argument("--no-centering", action="store_true")
    parser.add_argument("--alpha", type=float, help="Evaluate a fixed common order")
    parser.add_argument("--check", nargs=2, type=float, metavar=("R", "SIGMA"),
                        action="append", default=[], help="Check staircase membership")
    parser.add_argument("--check-only", action="store_true", help="Build and report the region")
    parser.add_argument("--out", type=Path, help="Optional JSON output including all corners")
    args = parser.parse_args()

    public = [args.epsilon0, args.region_margin, args.frontier_tol, args.M_Y,
              args.grad_clip, args.grad_noise_sd, args.epsilon_1]
    public.extend(x for x in (args.delta, args.alpha, args.M_aux) if x is not None)
    if not all(math.isfinite(x) for x in public):
        parser.error("Public numeric parameters must be finite")
    if args.n < 2 or args.L < 1 or args.M_Y <= 0:
        parser.error("Require n >= 2, L >= 1 and M_Y > 0")
    if args.delta is not None and not 0 < args.delta < 1:
        parser.error("--delta must be in (0, 1)")
    if not 0 <= args.region_margin < args.epsilon0:
        parser.error("Require 0 <= region-margin < epsilon0")
    if not 0 <= args.frontier_tol < args.epsilon0 - args.region_margin:
        parser.error("Require 0 <= frontier-tol < epsilon0 - region-margin")
    if any(not all(math.isfinite(x) and x > 0 for x in pair) for pair in args.check):
        parser.error("--check requires finite positive r and sigma")
    if not args.check_only:
        if args.steps < 0 or not 1 <= args.batch_size <= args.n:
            parser.error("Require steps >= 0 and 1 <= batch-size <= n")
        if args.grad_clip < 0 or (args.steps and args.grad_noise_sd <= 0):
            parser.error("Require grad-clip >= 0 and positive gradient noise SD for tuning")
        if not args.no_centering and (args.M_aux is None or args.M_aux <= 0 or args.epsilon_1 <= 0):
            parser.error("Centering requires positive --M-aux and --epsilon-1")
    if args.out and args.out.resolve() in {args.dp_utils.resolve(), Path(__file__).resolve()}:
        parser.error("--out must be separate from the accountant source files")
    return args


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temp = Path(file.name)
        try:
            file.write(json.dumps(json_safe(value), indent=2, allow_nan=False) + "\n")
            file.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def main():
    args = parse_args()
    ranges = PublicRanges(args.min_r, args.max_r, args.min_sigma, args.max_sigma)
    accountant, source_path, source_hash = load_accountant(args.dp_utils)
    delta = args.delta if args.delta is not None else args.n**(-1.1)
    cap = args.epsilon0 - args.region_margin
    print(f"n={args.n} | delta={delta:.12g} | L={args.L} | kappa=0", flush=True)
    print(f"Building the public staircase on a {args.grid_size}-point r grid "
          f"with sampling epsilon <= {cap:.8g}", flush=True)
    staircase = SamplingStaircase(
        accountant, args.n, delta, cap, args.L, args.M_Y, ranges,
        grid_size=args.grid_size, frontier_tol=args.frontier_tol,
    )
    print(f"Retained {len(staircase.corners)} corners from {staircase.ridges_checked} positive r values. "
          f"Minimum admitted r={staircase.r_min:.10g}. "
          f"Common order range: 1 < alpha < {staircase.alpha_max:.12g}.")
    checks = [staircase.evaluate(*pair) for pair in args.check]
    for check in checks:
        cert = check["certificate"]
        print(f"  r={check['r']:g}, sigma={check['sigma']:g}: in staircase={check['in_Theta_pub']}")
        if cert:
            print(f"    Corner ({cert['r']:.8g}, {cert['sigma']:.8g}), witness "
                  f"alpha={cert['witness_alpha']:.9g}, sampling epsilon <= {cert['sampling_epsilon_upper']:.9g}")

    output = {
        "method": "kappa_zero_staircase",
        "region": "union of upper-right rectangles at the stored corners, within the public ranges",
        "n": args.n, "delta": delta, "L": args.L, "M_Y": args.M_Y, "kappa": 0.0,
        "epsilon0": args.epsilon0, "region_margin": args.region_margin,
        "region_sampling_epsilon_cap": cap,
        "frontier_tolerance": args.frontier_tol,
        "frontier_sampling_epsilon": staircase.frontier_epsilon,
        "hyperparameter_ranges": asdict(ranges),
        "r_grid_size": args.grid_size, "ridges_checked": staircase.ridges_checked,
        "r_min": staircase.r_min, "alpha_max": staircase.alpha_max,
        "tau_upper": 1.0 / staircase.corners[0].profile.q,
        "sampling_accountant_path": str(source_path),
        "sampling_accountant_sha256": source_hash,
        "corners": [corner.as_dict() for corner in staircase.corners],
        "checks": checks,
    }
    if not args.check_only:
        tuning = WangTuning(args.n, args.steps, args.batch_size, args.grad_clip,
                            args.grad_noise_sd, args.gradient_mode)
        epsilon_1 = 0.0 if args.no_centering else args.epsilon_1
        center_scale = None if args.no_centering else 2.0 * args.M_aux / (args.n * epsilon_1)
        result = compose(staircase, tuning, epsilon_1, delta, args.alpha)
        certified = result["epsilon_upper"] <= args.epsilon0
        print(f"Combined epsilon <= {result['epsilon_upper']:.10g} at alpha={result['alpha']:.10g}")
        print(f"  Sampling RDP <= {result['sampling_rdp_upper']:.9g}, "
              f"tuning RDP <= {result['tuning_rdp']:.9g}, centering RDP <= {result['centering_rdp']:.9g}")
        status = "certified" if certified else "above target"
        print(f"  Budget epsilon0={args.epsilon0:g}: {status}")
        output.update({
            "T": args.steps, "batch_size": args.batch_size,
            "gradient_mode": args.gradient_mode, "gradient_clip": args.grad_clip,
            "gradient_noise_sd": args.grad_noise_sd,
            "replacement_gradient_sensitivity": tuning.sensitivity,
            "sampling_fraction": tuning.q, "noise_multiplier": tuning.z,
            "centering_epsilon_1": epsilon_1, "M_aux": args.M_aux,
            "centering_laplace_scale": center_scale,
            "result": result, "target_certified": certified,
        })
    if args.out:
        write_json(args.out, output)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, ArithmeticError) as exc:
        sys.exit(f"Error: {exc}")


