#!/usr/bin/env python3
r"""Tune the London exponential GP with batch-clipped DP-SGD.

Keep the staircase accountant as account_endtoend_private.py and supply the
matching dp_utils.py. Use --accountant to select a different file.
Dependencies: Python >=3.10, numpy, pandas, scipy, torch.

Each of T updates uses an independent uniform size-b subset of the n training
records, with distinct indices within that subset. The gradient is of the
joint minibatch GP marginal NLL divided by b, in (log sigma^2, log ell, log r)
coordinates. Clip the entire vector to L2 norm C and add isotropic Gaussian
noise of SD --grad-noise-sd per coordinate. The replace-one sensitivity of
this clipped vector is 2C. This is the batch mode of the supplied accountant.

Chen et al. (JMLR 2022), Eq. (4) and Algorithm 1, motivate the minibatch
objective and the default 1/t schedule. Joint lengthscale and variance tuning
in log coordinates, noise, and feasibility projection are adaptations.
Wang, Balle and Kasiviswanathan (AISTATS 2019), Theorem 9 and Corollary 10,
give the sampled Gaussian RDP profile used by the supplied accountant.

The accountant evaluates centering + T updates + the uniform sampling
envelope at a common order. A finite combined bound above epsilon0 produces
a warning and tuning continues. The output records whether the bound
certifies the requested budget.
The staircase fixes kappa=0 and constrains r and sigma to the union of
certified rectangles, within the public ranges. The lengthscale has its
own public box. Use --staircase-json to reuse an export from the accountant,
or give finite --max-r and --max-sigma with the desired lower bounds to
build the staircase here. The same corners govern every iterate and the
sampling envelope in the composed account. Projection takes the closest
point in this union in (log sigma^2, log ell, log r) coordinates.
Selecting the legacy continuous accountant with --accountant uses its
pointwise membership checks and segment projections.

Each step prints ell, r and sigma after the feasibility check, the mean joint
minibatch NLL before the update, and the gradient L2 norm before clipping and
noise. With a validation split, the console also reports mean joint minibatch
NLL for both splits at the final hyperparameters. The losses and raw norms
are local diagnostics outside the DP accounting. Use --report-every 0 to
suppress them. The optional history CSV retains the noisy norm and the
updated iterates. At the reporting interval, the
console also shows the log-coordinate update length, the distance estimate
to a box face or sampling boundary, and the sampling cap minus the pointwise
witness epsilon.

The privacy unit is one replacement in the fixed-size geocoded London table
after selecting the property segment. The eligible table size, coordinate
bounds, postcode lookup, and split settings are public. Coordinates are
clipped recordwise to the public box and scaled to [0,1]^2. The supplied
calibration JSON must be from public data. The default split assigns ordered
row positions to training and validation using a reproducible public seed.
Use --all-train to train on every eligible row. The script reads n from the
selected training rows and uses it for the batch rate, private centering,
and posterior accounting. Repeated locations are retained.

The script reports the Laplace-perturbed, auxiliary-clipped training mean in
threshold-centered units and as a log-price offset. With a held-out split,
--local-validation-out optionally scores the final GP on validation rows.
Keep this separate diagnostic file local. Its scores access the underlying
transactions and are outside the accounting for the released results.
Bounds use real-valued noise and the supplied floating-point accountant.

For a later L-path release, use the same training rows, coordinate map and fitted
parameters. Fit to clip(log(price) - threshold - private_center, -M_Y, M_Y)
on the unit square, then add threshold + private_center to a sampled path
to restore log prices. Reuse the stored center for these draws.
This tuner outputs the feasible parameters and private center. The combined
epsilon includes the indicated L subsequent draws from the exact posterior.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import math
from functools import lru_cache
from pathlib import Path
import random
import re
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
import torch


SEGMENTS = ("existing-leasehold-flats", "all-standard-residential")
PARAMETERS = ("ell", "r", "sigma")
PPD_FIELDS = {
    1: "price", 3: "postcode", 4: "property_type", 5: "new_build",
    6: "tenure", 13: "county", 14: "ppd_category", 15: "record_status",
}


def postcode_key(series):
    return series.astype("string").str.upper().str.replace(r"\s+", "", regex=True)


def load_transactions(ppd, postcode_lookup, segment):
    columns = list(pd.read_csv(postcode_lookup, nrows=0).columns)
    by_lower = {column.lower(): column for column in columns}

    def find(names, pattern):
        for name in names:
            if name in by_lower:
                return by_lower[name]
        return next((name for name in columns if re.search(pattern, name, re.I)), None)

    postcode = find(("pcds", "pcd", "pcd2", "postcode"), r"^pcd|post")
    east = find(("oseast1m", "easting", "eastings", "x"), r"east")
    north = find(("osnrth1m", "northing", "northings", "y"), r"north")
    coordinate_type = "bng"
    if east is None or north is None:
        east = find(("long", "lon", "longitude"), r"lon|long")
        north = find(("lat", "latitude"), r"^lat")
        coordinate_type = "lonlat"
    if None in (postcode, east, north):
        raise ValueError("Postcode lookup needs postcode and projected or longitude/latitude columns")

    lookup = pd.read_csv(postcode_lookup, usecols=[postcode, east, north], dtype="string")
    lookup = lookup.rename(columns={postcode: "postcode", east: "x", north: "y"})
    lookup["key"] = postcode_key(lookup["postcode"])
    for coordinate in ("x", "y"):
        lookup[coordinate] = pd.to_numeric(lookup[coordinate], errors="coerce")
    lookup = lookup.dropna(subset=["key", "x", "y"]).drop_duplicates("key")

    df = pd.read_csv(ppd, header=None, names=list(PPD_FIELDS.values()),
                     usecols=list(PPD_FIELDS), dtype="string", low_memory=False)
    for column in ("property_type", "new_build", "tenure", "county", "ppd_category", "record_status"):
        df[column] = df[column].str.upper().str.strip()
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    keep = ((df["county"] == "GREATER LONDON") & (df["record_status"] == "A") &
            (df["ppd_category"] == "A") & df["postcode"].notna() & (df["price"] > 0))
    if segment == "existing-leasehold-flats":
        keep &= ((df["property_type"] == "F") & (df["new_build"] == "N") & (df["tenure"] == "L"))
    else:
        keep &= df["property_type"] != "O"
    selected = df.loc[keep, ["postcode", "price"]].copy()
    selected["key"] = postcode_key(selected["postcode"])
    matched = selected.merge(lookup[["key", "x", "y"]], on="key", how="inner",
                             sort=False, validate="many_to_one")
    coordinates = matched[["x", "y"]].to_numpy(dtype=float)
    log_prices = np.log(matched["price"].to_numpy(dtype=float))
    if not np.isfinite(coordinates).all() or not np.isfinite(log_prices).all():
        raise ValueError("The training table must contain finite coordinates and log prices")
    return coordinates, log_prices, coordinate_type


def split_rows(size, val_frac, split_seed, all_train):
    """Select row positions from the fixed-size table using the public split settings."""
    if size < 2:
        raise ValueError("At least two eligible geocoded transactions are required")
    if all_train:
        return slice(None), np.empty(0, dtype=int)
    n_validation = min(size - 1, max(1, round(size*val_frac)))
    positions = np.random.default_rng(split_seed).permutation(size)
    return np.sort(positions[n_validation:]), np.sort(positions[:n_validation])


def public_transform(args):
    keys = ("xmin", "xmax", "ymin", "ymax")
    if args.public_calibration_json is not None:
        summary = json.loads(args.public_calibration_json.read_text())
        if not isinstance(summary, dict) or not isinstance(summary.get("normalisation_bounds"), dict):
            raise ValueError("The public calibration JSON needs normalisation_bounds")
        bounds = {key: float(summary["normalisation_bounds"][key]) for key in keys}
    else:
        summary = {}
        bounds = dict(zip(keys, args.public_bounds))
    widths = (bounds["xmax"] - bounds["xmin"], bounds["ymax"] - bounds["ymin"])
    if not all(math.isfinite(x) for x in bounds.values()) or not all(
        math.isfinite(width) and width > 0 for width in widths
    ):
        raise ValueError("The public coordinate bounds must have finite, positive width on both axes")
    threshold = args.threshold
    segment = args.segment or summary.get("segment", SEGMENTS[0])
    if not math.isfinite(threshold) or segment not in SEGMENTS:
        raise ValueError("Expected a finite threshold and a supported London property segment")
    return bounds, summary.get("coordinate_type"), threshold, segment


def load_tuning_accountant(path):
    path = path.expanduser().resolve(strict=True)
    spec = importlib.util.spec_from_file_location("london_gp_tuning_accountant", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Could not import the tuning accountant at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    staircase_api = ("SamplingStaircase", "PublicRanges", "StaircaseCorner", "RidgeProfile",
                     "compose", "epsilon_upper", "WangTuning", "padded_upper", "load_accountant")
    legacy_api = ("SamplingRegion", "HyperparameterRanges", "RangeGeometry", "ContinuousEnvelope",
                  "WangTuning", "laplace_rdp", "conversion", "padded_upper", "load_accountant")
    staircase_mode = all(hasattr(module, name) for name in staircase_api)
    if not staircase_mode and not all(hasattr(module, name) for name in legacy_api):
        raise ValueError("Use account_endtoend_private.py or a compatible legacy tuning accountant")
    return module, hashlib.sha256(path.read_bytes()).hexdigest(), staircase_mode


def public_ranges(args):
    return {f"{end}_{name}": getattr(args, f"{end}_{name}")
            for name in PARAMETERS for end in ("min", "max")}


class StaircaseRegion:
    """Rechecked public corners for membership and common-order composition."""

    def __init__(self, account, dp_utils, args):
        self.account = account
        self.n, self.delta, self.L = args.n, args.delta, args.L
        self.epsilon_cap = args.epsilon0 - args.region_margin
        self.ranges = public_ranges(args)
        if args.max_r is None or args.max_sigma is None:
            raise ValueError("The staircase needs finite --max-r and --max-sigma, or --staircase-json")
        self.sampling_ranges = account.PublicRanges(
            args.min_r, args.max_r, args.min_sigma, args.max_sigma,
        )
        if args.staircase_export is None:
            print(f"Building public staircase on a {args.grid_size}-point r grid", flush=True)
            sampling = account.SamplingStaircase(
                dp_utils, args.n, args.delta, self.epsilon_cap, args.L, args.M_Y,
                self.sampling_ranges, grid_size=args.grid_size, frontier_tol=args.frontier_tol,
            )
            self.corners = sampling.corners
        else:
            self.corners = self._recheck_corners(dp_utils, args)
        self.r_min = self.corners[0].r
        self.alpha_max = 1.0 + self.corners[0].profile.q

    def _recheck_corners(self, dp_utils, args):
        export = args.staircase_export
        if export["n"] != args.n:
            raise ValueError(f"Staircase n={export['n']} does not match training n={args.n}")
        if export["region_sampling_epsilon_cap"] != self.epsilon_cap:
            raise ValueError("The exported sampling cap must equal epsilon0 - region-margin")
        rows = export["corners"]
        if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
            raise ValueError("The staircase JSON needs a nonempty list of corner objects")
        sensitivity_opts = {}
        if "unit_diagonal" in inspect.signature(dp_utils.delta_n_generic).parameters:
            sensitivity_opts["unit_diagonal"] = True

        corners = []
        for row in rows:
            r, sigma, alpha = (float(row[key]) for key in ("r", "sigma", "witness_alpha"))
            if not self.sampling_ranges.contains(r, sigma) or not 1.0 < alpha < 1.0 + r*r:
                raise ValueError(f"Invalid staircase corner or witness at (r, sigma)=({r:g}, {sigma:g})")
            if corners and (r <= corners[-1].r or sigma >= corners[-1].sigma):
                raise ValueError("Staircase corners must be sorted by increasing r and decreasing sigma")
            sensitivity = float(dp_utils.delta_n_generic(args.n, r, 0.0, args.M_Y, **sensitivity_opts))
            if not math.isfinite(sensitivity) or sensitivity <= 0:
                raise ValueError(f"Expected a finite positive sensitivity bound at r={r:g}")
            profile = self.account.RidgeProfile(r, args.n, args.M_Y, sensitivity)
            s = alpha - 1.0
            epsilon = self.account.epsilon_upper(self.L * profile.rdp(s, sigma), s, self.delta)
            if epsilon > self.epsilon_cap:
                raise ValueError(f"Staircase corner ({r:g}, {sigma:g}) failed witness rechecking: "
                                 f"epsilon={epsilon:.9g}, cap={self.epsilon_cap:.9g}")
            corners.append(self.account.StaircaseCorner(profile, sigma, alpha, epsilon))
        return tuple(corners)

    def membership_corner(self, r, sigma):
        if self.sampling_ranges.contains(r, sigma):
            for corner in reversed(self.corners):
                if r >= corner.r:
                    return corner if sigma >= corner.sigma else None
        return None

    def rdp(self, alpha):
        if not 1.0 < alpha < self.alpha_max:
            raise ValueError(f"Order must be inside (1, {self.alpha_max:.17g})")
        s = alpha - 1.0
        # The same validated corners define both membership and the envelope.
        bound, corner = max(
            ((self.L * c.profile.rdp(s, c.sigma), c) for c in self.corners),
            key=lambda item: item[0],
        )
        return {"upper": self.account.padded_upper(bound), "maximizing_corner": corner.as_dict()}


def make_region(account, args, staircase_mode):
    dp_utils, _, digest = account.load_accountant(args.dp_utils)
    if getattr(dp_utils, "ACCOUNTANT_VERSION", None) != "tight-rdp-2026-11-spectral":
        raise ValueError("Use the matching tight-rdp-2026-11-spectral dp_utils.py")
    if staircase_mode:
        return StaircaseRegion(account, dp_utils, args), digest
    if args.staircase_export is not None:
        raise ValueError("--staircase-json requires the staircase accountant account_endtoend_private.py")
    if not 0 <= args.membership_tol < args.epsilon0 - args.region_margin:
        raise ValueError("Legacy accounting requires 0 <= membership-tol < epsilon0 - region-margin")
    ranges = account.HyperparameterRanges(**public_ranges(args))
    region = account.SamplingRegion(
        accountant=dp_utils, n=args.n, delta=args.delta,
        epsilon_cap=args.epsilon0 - args.region_margin, L=args.L, M_Y=args.M_Y, ranges=ranges,
    )
    return region, digest


def composed_bound(account, region, args, noise_sd, staircase_mode):
    tuning = account.WangTuning(region.n, args.steps, args.batch_size,
                               args.grad_clip, noise_sd, "batch")
    eps1 = 0.0 if args.no_centering else args.epsilon_1
    if staircase_mode:
        result = account.compose(region, tuning, eps1, region.delta, alpha=args.alpha)
        if not math.isfinite(result["epsilon_upper"]):
            raise ValueError("The staircase accountant did not produce a finite combined bound")
        return {
            **result,
            "delta": region.delta,
            "tau_upper": 1.0 / region.corners[0].profile.q,
            "tuning_rdp_upper": result["tuning_rdp"],
            "centering_rdp_upper": result["centering_rdp"],
        }

    geometry = account.RangeGeometry(region.ranges, region.n, region.L, region.M_Y)
    envelope = account.ContinuousEnvelope(region.epsilon_cap, region.delta, region.L,
                                          args.profile_tol, args.max_boxes, geometry)
    evaluated = []

    def assess(alpha):
        profile = envelope.rdp(alpha)
        rho_tune = tuning.rdp(alpha)
        rho_center = account.laplace_rdp(alpha, eps1)
        conversion = account.conversion(alpha, region.delta)
        epsilon = account.padded_upper(profile["upper"] + rho_tune + rho_center + conversion)
        row = {
            "alpha": alpha,
            "epsilon_upper": max(0.0, epsilon) if math.isfinite(epsilon) else math.inf,
            "delta": region.delta,
            "sampling_rdp_upper": profile["upper"],
            "tuning_rdp_upper": rho_tune,
            "centering_rdp_upper": rho_center,
            "conversion_term": conversion,
            "envelope_gap": profile["gap"],
            "envelope_tolerance_reached": profile["tolerance_reached"],
        }
        evaluated.append(row)
        return row["epsilon_upper"]

    if args.alpha is not None:
        if not 1 < args.alpha < 1 + 1/envelope.tau_upper:
            raise ValueError("--alpha must lie below the uniform covariance cutoff")
        assess(args.alpha)
    else:
        def objective(fraction):
            return assess(1 + float(fraction)/envelope.tau_upper)

        optimum = minimize_scalar(objective, bounds=(1e-5, 1-1e-5), method="bounded",
                                  options={"xatol": 2e-5, "maxiter": 50})
        objective(optimum.x)
    result = min(evaluated, key=lambda row: row["epsilon_upper"])
    if not math.isfinite(result["epsilon_upper"]):
        raise ValueError("The accountant did not produce a finite combined bound")
    result["tau_upper"] = envelope.tau_upper
    return result


def log_parameters(theta):
    ell, r, sigma = theta
    return np.array([2*math.log(sigma), math.log(ell), math.log(r)])


class ParameterBox:
    def __init__(self, ranges):
        self.ranges = ranges
        self.lower = tuple(ranges[f"min_{key}"] for key in PARAMETERS)
        self.upper = tuple(ranges[f"max_{key}"] for key in PARAMETERS)

    def clip_to_box(self, theta):
        return tuple(float(max(lo, min(value, hi if hi is not None else math.inf)))
                     for value, lo, hi in zip(theta, self.lower, self.upper))

    def from_log(self, phi):
        with np.errstate(over="ignore", under="ignore"):
            return self.clip_to_box(np.exp(phi[[1, 2, 0]] * [1, 1, 0.5]))

    def box_distance(self, theta):
        best = math.inf
        for value, factor, lo, hi in zip(theta, (1, 1, 2), self.lower, self.upper):
            if lo > 0:
                best = min(best, factor*(math.log(value) - math.log(lo)))
            if hi is not None:
                best = min(best, factor*(math.log(hi) - math.log(value)))
        return best


class FeasibleParameters(ParameterBox):
    """Public box, legacy sampling witness checks, and segment projection."""

    def __init__(self, account, region, tolerance):
        super().__init__(region.ranges.as_dict())
        self.account = account
        self.region = region
        self.limit = region.epsilon_cap - tolerance

    @lru_cache(maxsize=4096)
    def _pointwise_sampling_check(self, theta):
        if not all(math.isfinite(value) and value > 0 for value in theta):
            return None
        try:
            return self.region.evaluate(*theta)
        except (ValueError, ArithmeticError):
            return None

    @lru_cache(maxsize=4096)
    def witness(self, theta):
        info = self._pointwise_sampling_check(theta)
        if info is None or not info["in_Theta_pub"] or not info["sampling_epsilon"] <= self.limit:
            return None
        try:
            alpha = info["witness_alpha"]
            if not math.isfinite(alpha) or alpha <= 1:
                return None
            rho = self.region.rdp(alpha, theta)
            bound = self.account.padded_upper(rho + self.account.conversion(alpha, self.region.delta))
        except (ValueError, ArithmeticError):
            return None
        if not math.isfinite(bound) or bound > self.limit:
            return None
        return {"alpha": alpha, "sampling_epsilon_upper": max(0.0, bound)}

    def _segment_projection(self, target_log, safe):
        direction = log_parameters(safe) - target_log
        lo, hi = 0.0, 1.0
        # The upper endpoint is always checked feasible. This also works when
        # the segment intersects more than one feasible interval.
        for _ in range(16):
            mid = (lo + hi)/2
            candidate = self.from_log(target_log + mid*direction)
            if self.witness(candidate) is not None:
                hi, safe = mid, candidate
            else:
                lo = mid
        return safe

    def _nearest_along_segments(self, target, anchors):
        target_log = log_parameters(target)
        feasible = (self._segment_projection(target_log, anchor) for anchor in dict.fromkeys(anchors)
                    if self.witness(anchor) is not None)
        return min(feasible, key=lambda theta: np.linalg.norm(log_parameters(theta) - target_log),
                   default=None)

    def _upper_corner(self, target, multiplier):
        return tuple(hi if hi is not None else multiplier*value for value, hi in zip(target, self.upper))

    @staticmethod
    def _coordinate_endpoint(target, corner, index):
        return tuple(corner[i] if i == index else target[i] for i in range(len(target)))

    def start(self, requested, public_anchor=None):
        target = self.clip_to_box(requested)
        if self.witness(target) is not None:
            return target
        if public_anchor is not None:
            if self.witness(public_anchor) is None:
                raise ValueError("--theta-safe must itself pass the public range and sampling witness checks")
            return self._segment_projection(log_parameters(target), public_anchor)

        corner = self._upper_corner(target, 2)
        anchors = [corner, *(self._coordinate_endpoint(target, corner, i) for i in range(3))]
        nearby = self._nearest_along_segments(target, anchors)
        if nearby is not None:
            return nearby
        if None in self.upper:
            for power in range(2, 21):
                corner = self._upper_corner(target, 2**power)
                if self.witness(corner) is not None:
                    return self._segment_projection(log_parameters(target), corner)
        raise ValueError("No feasible starting point found. Provide a feasible public --theta-safe ELL R SIGMA "
                         "or revise the public ranges or sampling cap.")

    def update(self, proposal_log, previous):
        if not np.isfinite(proposal_log).all():
            return previous, True
        target = self.from_log(proposal_log)
        if self.witness(target) is not None:
            return target, False
        if not all(math.isfinite(value) and value > 0 for value in target):
            return previous, True
        corner = self._upper_corner(target, 2)
        # An axis move in r or sigma can retain useful tangential motion
        # near the sampling boundary. The previous iterate is a safe anchor.
        anchors = [previous, self._coordinate_endpoint(target, corner, 1),
                   self._coordinate_endpoint(target, corner, 2)]
        projected = self._nearest_along_segments(target, anchors)
        return projected if projected is not None else previous, True

    def boundary_distance(self, theta):
        """Approximate the distance to the nominal region boundary in log coordinates.

        Start with the nearest box face. Check for a closer crossing of the
        sampling cap along each coordinate axis. Keep an outside endpoint
        during bisection. This estimates distance along those directions.
        """
        log_theta = log_parameters(theta)
        best = self.box_distance(theta)
        if best <= 0:
            return 0.0

        for index in range(3):
            for sign in (-1, 1):
                def past_sampling_cap(distance):
                    proposal = log_theta.copy()
                    proposal[index] += sign*distance
                    check = self._pointwise_sampling_check(self.from_log(proposal))
                    return (check is not None and check["sampling_epsilon"] is not None
                            and math.isfinite(check["sampling_epsilon"])
                            and check["sampling_epsilon"] > self.region.epsilon_cap)

                # For an unbounded box, try a short sequence of expanding
                # radii. If none crosses the cap, this direction is unresolved.
                radii = (best,) if math.isfinite(best) else (0.25, 0.5, 1, 2, 4, 8, 16)
                far = next((radius for radius in radii if past_sampling_cap(radius)), None)
                if far is None:
                    continue
                near = 0.0
                for _ in range(16):
                    mid = (near + far)/2
                    if past_sampling_cap(mid):
                        far = mid
                    else:
                        near = mid
                best = far
        return best if math.isfinite(best) else None


class StaircaseParameters(ParameterBox):
    """Exact projection onto the certified staircase in the SGD coordinates."""

    def __init__(self, region):
        super().__init__(region.ranges)
        self.region = region

    def witness(self, theta):
        if not all(math.isfinite(value) and value > 0 for value in theta):
            return None
        if self.clip_to_box(theta) != tuple(theta):
            return None
        _, r, sigma = theta
        corner = self.region.membership_corner(r, sigma)
        if corner is None:
            return None
        return {
            "alpha": corner.witness_alpha,
            "sampling_epsilon_upper": corner.sampling_epsilon_upper,
            "corner_r": corner.r,
            "corner_sigma": corner.sigma,
        }

    def project(self, target, target_log):
        ell, r, sigma = target
        if not math.isfinite(ell) or ell <= 0:
            return None
        # Projection onto each rectangle only raises r and sigma after
        # box clipping. Compare distances to the original log proposal.
        candidates = ((ell, max(r, c.r), max(sigma, c.sigma)) for c in self.region.corners)
        return min(candidates, key=lambda theta: math.dist(log_parameters(theta), target_log))

    def start(self, requested, public_anchor=None):
        target = self.clip_to_box(requested)
        if self.witness(target) is not None:
            return target
        if public_anchor is not None:
            if self.witness(public_anchor) is None:
                raise ValueError("--theta-safe must lie in the public staircase and lengthscale range")
            return public_anchor
        return self.project(target, log_parameters(requested))

    def update(self, proposal_log, previous):
        if not np.isfinite(proposal_log).all():
            return previous, True
        target = self.from_log(proposal_log)
        if self.witness(target) is not None:
            return target, False
        projected = self.project(target, proposal_log)
        return (projected if projected is not None else previous), True

    def boundary_distance(self, theta):
        _, r, sigma = theta
        ridge_floor = next(c.r for c in self.region.corners if sigma >= c.sigma)
        sigma_floor = self.region.membership_corner(r, sigma).sigma
        return min(self.box_distance(theta), math.log(r) - math.log(ridge_floor),
                   2.0 * (math.log(sigma) - math.log(sigma_floor)))


def minibatch_covariance(X, ell, r, variance):
    # Explicit differences preserve exact zeros at repeated locations.
    distances = torch.linalg.vector_norm(X[:, None, :] - X[None, :, :], dim=-1)
    scaled_distances = distances/ell
    R = torch.exp(-scaled_distances)
    K = variance*R
    K.diagonal().add_(variance*r*r)
    return K, R, scaled_distances


def joint_gaussian_nll(factor, quadratic):
    logdet = 2*factor.diagonal().log().sum()
    return 0.5*(quadratic + logdet + len(factor)*math.log(2*math.pi))


@torch.no_grad()
def minibatch_gradient(X, y, theta, *, return_nll=False):
    """Joint mean minibatch NLL gradient in log coordinates, with optional loss."""
    ell, r, sigma = theta
    variance = sigma**2
    K, R, scaled_distances = minibatch_covariance(X, ell, r, variance)
    factor = torch.linalg.cholesky(K)
    rhs = torch.column_stack((y, torch.eye(len(y), device=X.device, dtype=X.dtype)))
    solved = torch.linalg.solve_triangular(factor, rhs, upper=False)
    whitened_y, inv_factor = solved[:, 0], solved[:, 1:]
    alpha = inv_factor.T @ whitened_y
    A = inv_factor.T @ inv_factor - torch.outer(alpha, alpha)
    # dK/dlog(sigma^2) = K, dK/dlog(ell) = variance*R*(D/ell),
    # and dK/dlog(r) = 2*variance*r^2*I.
    quadratic = torch.dot(whitened_y, whitened_y)
    gradient = torch.stack((
        len(y) - quadratic,
        (A*variance*R*scaled_distances).sum(),
        2*variance*r*r*torch.trace(A),
    ))/(2*len(y))
    if return_nll:
        return gradient, joint_gaussian_nll(factor, quadratic)/len(y)
    return gradient


def clipped_gradient(X, y, theta, clip_norm, *, return_norm=False, return_diagnostics=False):
    raw_norm = None
    batch_nll = None
    try:
        if return_diagnostics:
            gradient, loss = minibatch_gradient(X, y, theta, return_nll=True)
            loss = loss.item()
            if math.isfinite(loss):
                batch_nll = loss
        else:
            gradient = minibatch_gradient(X, y, theta)
        gradient = gradient.cpu().double().numpy()
    except (torch.linalg.LinAlgError, ArithmeticError):
        # Keep the number of noisy queries fixed if a batch is ill-conditioned.
        gradient = np.zeros(3)
    else:
        norm = math.hypot(*gradient)
        if math.isfinite(norm):
            raw_norm = norm
            if norm > clip_norm:
                gradient *= math.nextafter(clip_norm, 0.0)/norm
                if math.hypot(*gradient) > clip_norm:
                    gradient = np.zeros(3)
        else:
            gradient = np.zeros(3)
    if return_diagnostics:
        return gradient, raw_norm, batch_nll
    return (gradient, raw_norm) if return_norm else gradient


@torch.no_grad()
def mean_joint_minibatch_nll(X, y, theta, batch_size, rng):
    """Average per record of the joint NLLs of a partition into minibatches."""
    ell, r, sigma = theta
    order = rng.permutation(len(y))
    batch_losses = []
    try:
        for start in range(0, len(y), batch_size):
            indices = order[start:start + batch_size]
            idx = torch.as_tensor(indices, device=X.device, dtype=torch.long)
            K, _, _ = minibatch_covariance(X[idx], ell, r, sigma**2)
            factor = torch.linalg.cholesky(K)
            whitened = torch.linalg.solve_triangular(factor, y[idx, None], upper=False)[:, 0]
            loss = joint_gaussian_nll(factor, torch.dot(whitened, whitened)).item()
            if not math.isfinite(loss):
                return None
            batch_losses.append(loss)
        return math.fsum(batch_losses)/len(y)
    except (torch.linalg.LinAlgError, ArithmeticError):
        return None


def device_and_dtype(requested, precision):
    device = requested
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    if ((device == "mps" and not torch.backends.mps.is_available()) or
            (device == "cuda" and not torch.cuda.is_available())):
        raise ValueError(f"{device} is unavailable. Use --device cpu or a supported device.")
    if precision == "auto":
        precision = "float32" if device == "mps" else "float64"
    if device == "mps" and precision == "float64":
        raise ValueError("MPS requires --dtype float32 or auto")
    return torch.device(device), torch.float32 if precision == "float32" else torch.float64


def private_center(y_raw, args, rng):
    if args.no_centering:
        return 0.0, None
    n_train = len(y_raw)
    scale = (2*(args.M_aux/n_train))/args.epsilon_1
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Laplace scale is outside the supported numeric range")
    laplace = scale*(rng.expovariate(1.0) - rng.expovariate(1.0))
    # Dividing first keeps the summation bounded by M_aux.
    mean = np.sum(np.clip(y_raw, -args.M_aux, args.M_aux)/n_train)
    return float(mean + laplace), scale


@torch.no_grad()
def local_validation_nll(X_train, y_train, X_val, y_val, theta, chunk_size=256):
    """Mean pointwise prior and posterior predictive NLL on raw held-out responses."""
    ell, r, sigma = theta
    n_train = len(y_train)

    def kernel(X, Z):
        distances = torch.linalg.vector_norm(X[:, None, :] - Z[None, :, :], dim=-1)
        return distances.div_(-ell).exp_()

    gram = X_train.new_empty((n_train, n_train))
    for start in range(0, n_train, chunk_size):
        stop = min(start + chunk_size, n_train)
        gram[start:stop] = kernel(X_train[start:stop], X_train)
    gram.diagonal().add_(r*r)
    factor = torch.linalg.cholesky(gram)
    del gram
    solved_y = torch.linalg.solve_triangular(factor, y_train[:, None], upper=False)
    weights = torch.linalg.solve_triangular(factor.T, solved_y, upper=True)[:, 0]
    prior_var = sigma**2*(1 + r*r)
    prior = 0.5*(math.log(2*math.pi*prior_var) + y_val.square().mean().item()/prior_var)
    predictive = 0.0
    for start in range(0, len(y_val), chunk_size):
        stop = min(start + chunk_size, len(y_val))
        cross = kernel(X_train, X_val[start:stop])
        solved_cross = torch.linalg.solve_triangular(factor, cross, upper=False)
        latent_var = (1 - solved_cross.square().sum(dim=0)).clamp_min(0)
        pred_var = sigma**2*(r*r + latent_var)
        residuals = y_val[start:stop] - cross.T @ weights
        predictive += 0.5*(torch.log(2*math.pi*pred_var) + residuals.square()/pred_var).sum().item()
    return {"prior_nll": prior, "predictive_nll": predictive/len(y_val)}


def run_updates(X, y, initial, feasible, args, noise_sd, rng):
    theta = initial
    history = []
    projected_steps = 0
    show_steps = args.report_every > 0
    for step in range(1, args.steps+1):
        indices = rng.sample(range(args.n), args.batch_size)
        idx = torch.as_tensor(indices, device=X.device, dtype=torch.long)
        if show_steps:
            gradient, raw_norm, batch_nll = clipped_gradient(
                X[idx], y[idx], theta, args.grad_clip, return_diagnostics=True,
            )
        else:
            gradient = clipped_gradient(X[idx], y[idx], theta, args.grad_clip)
        noise = np.array([rng.normalvariate(0.0, noise_sd) for _ in range(3)])
        rate = args.learning_rate/step if args.schedule == "inverse" else args.learning_rate
        previous_log = log_parameters(theta)
        with np.errstate(over="ignore", invalid="ignore"):
            noisy_gradient = gradient + noise
            proposal = previous_log - rate*noisy_gradient
        theta, projected = feasible.update(proposal, theta)
        projected_steps += projected
        show_diagnostics = show_steps and (step in (1, args.steps) or step % args.report_every == 0)
        diagnostics = ""
        if show_diagnostics or args.out_history is not None:
            distance = feasible.boundary_distance(theta)
            slack = feasible.region.epsilon_cap - feasible.witness(theta)["sampling_epsilon_upper"]
            step_norm = math.hypot(*(log_parameters(theta) - previous_log))
            if show_diagnostics:
                distance_text = f"{distance:.6g}" if distance is not None else "unresolved"
                diagnostics = (f" | log-step norm={step_norm:.6g} | boundary distance~{distance_text}"
                               f" | epsilon slack={slack:.6g}")
            if args.out_history is not None:
                history.append({"step": step, "learning_rate": rate, "sampling_cap_repair": projected,
                                "noisy_gradient_norm": math.hypot(*noisy_gradient), "log_step_norm": step_norm,
                                "log_boundary_distance_axis_estimate": distance,
                                "sampling_epsilon_slack": slack, **dict(zip(PARAMETERS, theta))})
        if show_steps:
            ell, r, sigma = theta
            norm_text = f"{raw_norm:.6g}" if raw_norm is not None else "unavailable"
            nll_text = f"{batch_nll:.6g}" if batch_nll is not None else "unavailable"
            print(f"Step {step}/{args.steps} | ell={ell:.8g} r={r:.8g} sigma={sigma:.8g} "
                  f"| batch NLL ={nll_text} | grad norm={norm_text}{diagnostics}", flush=True)
    return theta, projected_steps, history


def resolve_sampling_options(args):
    """Take sampling defaults from an export or from the command defaults."""
    defaults = {
        "epsilon0": 5.0, "region_margin": 1.0, "L": 1, "M_Y": 1.0,
        "delta": None, "grid_size": 256, "frontier_tol": 1e-4,
        "min_r": 0.0, "max_r": None, "min_sigma": 0.0, "max_sigma": None,
    }
    args.staircase_export = None
    args.staircase_export_sha256 = None
    if args.staircase_json is not None:
        payload = args.staircase_json.read_bytes()
        export = json.loads(payload)
        if not isinstance(export, dict) or export.get("method") != "kappa_zero_staircase" or export.get("kappa") != 0:
            raise ValueError("--staircase-json must be an export from the kappa=0 staircase accountant")
        defaults = {name: export[name] for name in ("epsilon0", "region_margin", "L", "M_Y", "delta")}
        defaults["grid_size"] = export["r_grid_size"]
        defaults["frontier_tol"] = export["frontier_tolerance"]
        saved_ranges = export["hyperparameter_ranges"]
        defaults.update({name: saved_ranges[name] for name in ("min_r", "max_r", "min_sigma", "max_sigma")})
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in defaults.values()):
            raise ValueError("The staircase configuration must contain finite numeric settings")
        if type(defaults["L"]) is not int or type(defaults["grid_size"]) is not int:
            raise ValueError("The staircase draw count and grid size must be integers")
        args.staircase_export = export
        args.staircase_export_sha256 = hashlib.sha256(payload).hexdigest()

    for name, value in defaults.items():
        supplied = getattr(args, name)
        if supplied is None:
            setattr(args, name, value)
        elif args.staircase_export is not None and supplied != value:
            flag = "--" + name.replace("M_Y", "M-Y").replace("_", "-")
            raise ValueError(f"{flag}={supplied:g} differs from the exported staircase value {value:g}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ppd", type=Path, required=True)
    parser.add_argument("--postcode-lookup", type=Path, required=True)
    parser.add_argument("--n", type=int, help="Optional check of the inferred training size")
    parser.add_argument("--val-frac", type=float, default=0.5, help="Held-out fraction, default 0.5")
    parser.add_argument("--split-seed", "--seed", type=int, default=0,
                        help="Public seed for partitioning row positions")
    parser.add_argument("--all-train", action="store_true", help="Use all eligible rows and skip validation")
    parser.add_argument("--segment", choices=SEGMENTS)
    parser.add_argument("--threshold", type=float, default=0.0, help="Public log-price threshold (default 0)")
    bounds = parser.add_mutually_exclusive_group(required=True)
    bounds.add_argument("--public-calibration-json", type=Path, help="2017 public summary with normalisation_bounds")
    bounds.add_argument("--public-bounds", type=float, nargs=4, metavar=("XMIN", "XMAX", "YMIN", "YMAX"))
    parser.add_argument("--accountant", type=Path, default=Path("account_endtoend_private.py"))
    parser.add_argument("--dp-utils", type=Path, default=Path("dp_utils.py"))
    parser.add_argument("--staircase-json", type=Path, help="Reuse a public staircase exported by the accountant")
    parser.add_argument("--grid-size", "--r-grid-size", type=int,
                        help="Ridge grid size when building the staircase (default 256)")
    parser.add_argument("--frontier-tol", type=float, help="Staircase corner search slack (default 1e-4)")
    parser.add_argument("--delta", type=float, help="DP delta (default n**(-1.1), or the exported value)")
    parser.add_argument("--epsilon0", type=float, help="Total epsilon target (default 5, or the exported value)")
    parser.add_argument("--region-margin", type=float, help="Sampling budget margin (default 1, or the exported value)")
    parser.add_argument("--L", type=int, help="Number of subsequent posterior draws (default 1, or the exported count)")
    parser.add_argument("--M-Y", dest="M_Y", type=float, help="Response clipping bound (default 1, or the exported value)")
    parser.add_argument("--M-aux", dest="M_aux", type=float, help="Public auxiliary response clipping for private centering")
    parser.add_argument("--epsilon-1", type=float, default=0.5)
    parser.add_argument("--no-centering", action="store_true", help="Use the public threshold as the only log-price offset")
    parser.add_argument("--steps", "--T", type=int, default=100, help="Number of gradient updates")
    parser.add_argument("--batch-size", type=int, default=64, help="Fixed sample size at every update")
    parser.add_argument("--grad-clip", "--clip-norm", type=float, default=1.0, help="Whole-batch L2 clipping norm C")
    noise = parser.add_mutually_exclusive_group()
    noise.add_argument("--grad-noise-sd", "--noise-sd", type=float, help="Noise SD per coordinate, default 20")
    noise.add_argument("--noise-multiplier", type=float, help="Noise SD divided by the replace-one sensitivity 2C")
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--schedule", choices=("inverse", "constant"), default="inverse", help="Use lr/t or constant lr")
    parser.add_argument("--ell", type=float, default=0.1)
    parser.add_argument("--r", type=float, default=1.0)
    parser.add_argument("--sigma", type=float, default=0.5, help="Initial prior SD")
    parser.add_argument("--theta-safe", type=float, nargs=3, metavar=("ELL", "R", "SIGMA"),
                        help="Optional public feasible projection anchor for the initial point")
    for name in PARAMETERS:
        parser.add_argument(f"--min-{name}", f"--{name}-min", type=float, default=0.0 if name == "ell" else None)
        parser.add_argument(f"--max-{name}", f"--{name}-max", type=float)
    parser.add_argument("--membership-tol", type=float, default=1e-6, help="Witness slack for the legacy accountant")
    parser.add_argument("--alpha", type=float, help="Evaluate composition at a fixed admissible order")
    parser.add_argument("--profile-tol", type=float, default=2e-4)
    parser.add_argument("--max-boxes", type=int, default=20000)
    parser.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "float32", "float64"), default="auto")
    parser.add_argument("--out", type=Path, default=Path("london_dp_sgd.json"))
    parser.add_argument("--report-every", type=int, default=10,
                        help="Print extra diagnostics every N updates (0 disables local console diagnostics)")
    parser.add_argument("--out-history", type=Path, help="Optional CSV of feasible iterates and noisy progress")
    parser.add_argument("--local-validation-out", type=Path,
                        help="Optional separate local-only validation NLL JSON, ignored with --all-train")
    args = parser.parse_args()
    resolve_sampling_options(args)
    if args.batch_size < 1 or args.steps < 1 or args.L < 1:
        parser.error("Require batch-size>=1, steps>=1 and L>=1")
    if args.n is not None and args.n < 2:
        parser.error("--n must be at least two when provided")
    if not args.all_train and (not 0 < args.val_frac < 1 or args.split_seed < 0):
        parser.error("The held-out split requires 0 < val-frac < 1 and split-seed >= 0")
    required_positive = (args.ell, args.r, args.sigma, args.grad_clip, args.learning_rate,
                         args.M_Y, args.profile_tol, args.epsilon0)
    if not all(math.isfinite(x) and x > 0 for x in required_positive) or args.max_boxes < 1:
        parser.error("Initial parameters, gradient clip, learning rate, M-Y, epsilon0 and envelope settings must be positive")
    if not 0 <= args.region_margin < args.epsilon0 or not math.isfinite(args.membership_tol) or args.membership_tol < 0:
        parser.error("Require 0 <= region-margin < epsilon0 and a finite nonnegative membership-tol")
    if args.delta is not None and not 0 < args.delta < 1:
        parser.error("--delta must be in (0, 1)")
    if not math.isfinite(args.min_ell) or args.min_ell < 0 or (
        args.max_ell is not None and (
            not math.isfinite(args.max_ell) or args.max_ell <= 0 or args.max_ell < args.min_ell
        )
    ):
        parser.error("Invalid public lengthscale bounds")
    if args.alpha is not None and (not math.isfinite(args.alpha) or args.alpha <= 1):
        parser.error("--alpha must be finite and larger than 1")
    if args.report_every < 0:
        parser.error("--report-every must be nonnegative")
    if not args.no_centering and (args.M_aux is None or not all(
        math.isfinite(x) and x > 0 for x in (args.M_aux, args.epsilon_1)
    )):
        parser.error("Private centering requires positive --M-aux and --epsilon-1")
    if args.grad_noise_sd is None:
        args.grad_noise_sd = 20.0 if args.noise_multiplier is None else 2*args.grad_clip*args.noise_multiplier
    z = args.grad_noise_sd/(2*args.grad_clip)
    if not math.isfinite(args.grad_noise_sd) or not math.isfinite(z) or z <= 0:
        parser.error("Gradient noise SD and noise multiplier must be finite and positive")
    outputs = [args.out, args.out_history, None if args.all_train else args.local_validation_out]
    outputs = [path.resolve() for path in outputs if path is not None]
    if len(set(outputs)) != len(outputs):
        parser.error("--out, --out-history and --local-validation-out must use separate paths")
    if args.staircase_json is not None and args.staircase_json.resolve() in outputs:
        parser.error("Output paths must be separate from the public staircase JSON")
    return args


def main():
    args = parse_args()
    bounds, expected_coordinate_type, threshold, segment = public_transform(args)
    coords, log_prices, coord_type = load_transactions(args.ppd, args.postcode_lookup, segment)
    if expected_coordinate_type is not None and coord_type != expected_coordinate_type:
        raise ValueError("Public calibration and the postcode lookup must use the same coordinate type")
    n_eligible = len(log_prices)
    train_rows, val_rows = split_rows(n_eligible, args.val_frac, args.split_seed, args.all_train)
    train_prices = log_prices[train_rows]
    n_train = len(train_prices)
    if n_train < 2 or args.batch_size > n_train:
        raise ValueError("The training split needs at least two records and at least --batch-size records")
    if args.n is not None and args.n != n_train:
        raise ValueError(f"--n={args.n} differs from the inferred training size {n_train}")
    args.n = n_train
    if args.delta is None:
        args.delta = n_train**(-1.1)
    print(f"Eligible transactions={n_eligible} | training n={n_train} | validation n={len(val_rows)}")

    account, tuning_hash, staircase_mode = load_tuning_accountant(args.accountant)
    region, sampling_hash = make_region(account, args, staircase_mode)
    if staircase_mode:
        feasible = StaircaseParameters(region)
        print(f"Public staircase: {len(region.corners)} certified corners, kappa=0, "
              f"common order range 1 < alpha < {region.alpha_max:.12g}")
    else:
        feasible = FeasibleParameters(account, region, args.membership_tol)
        print(f"Legacy membership slack={args.membership_tol:g}")
    requested = (args.ell, args.r, args.sigma)
    anchor = tuple(args.theta_safe) if args.theta_safe is not None else None
    initial = feasible.start(requested, anchor)
    print(f"Sampling cap={region.epsilon_cap:g}; public n={args.n}")
    if initial != requested:
        print(f"Projected public start (ell, r, sigma) from {requested} to {initial}")
    print(f"Initial sampling witness epsilon <= {feasible.witness(initial)['sampling_epsilon_upper']:.9g}")
    print("Computing the uniform accounting bound before fitting", flush=True)
    accounting = composed_bound(account, region, args, args.grad_noise_sd, staircase_mode)
    target_certified = accounting["epsilon_upper"] <= args.epsilon0
    if not target_certified:
        print(f"Warning: Combined bound {accounting['epsilon_upper']:.9g} exceeds epsilon0={args.epsilon0:g}. "
              "Continuing with tuning. The requested budget remains uncertified.",
              file=sys.stderr, flush=True)
    sensitivity = 2*args.grad_clip
    print(f"T={args.steps}, batch={args.batch_size}, q={args.batch_size/args.n:.8g}, "
          f"sensitivity={sensitivity:g}, gradient noise SD={args.grad_noise_sd:g}, "
          f"z={args.grad_noise_sd/sensitivity:g}")
    print(f"Combined epsilon <= {accounting['epsilon_upper']:.10g}, delta={region.delta:.12g} "
          f"at alpha={accounting['alpha']:.9g}, including {args.L} posterior draw(s)")
    print(f"RDP at this order | sampling <= {accounting['sampling_rdp_upper']:.9g} "
          f"| tuning <= {accounting['tuning_rdp_upper']:.9g} "
          f"| centering <= {accounting['centering_rdp_upper']:.9g}", flush=True)

    device, dtype = device_and_dtype(args.device, args.dtype)
    lower = np.array([bounds["xmin"], bounds["ymin"]])
    upper = np.array([bounds["xmax"], bounds["ymax"]])
    X = (np.clip(coords[train_rows], lower, upper) - lower)/(upper - lower)
    y_raw = train_prices - threshold
    rng = random.SystemRandom()
    center, mean_scale = private_center(y_raw, args, rng)
    if mean_scale is not None:
        print(f"Privatised training mean of log-price minus threshold={center:.10g} | "
              f"implied log-price mean={threshold + center:.10g} | Laplace scale={mean_scale:.8g}", flush=True)
    y = np.clip(y_raw - center, -args.M_Y, args.M_Y)
    X = torch.as_tensor(X, device=device, dtype=dtype)
    y = torch.as_tensor(y, device=device, dtype=dtype)
    theta, projected_steps, history = run_updates(X, y, initial, feasible, args, args.grad_noise_sd, rng)
    witness = feasible.witness(theta)
    if witness is None:
        raise RuntimeError("Final sampling parameters failed the public membership check")

    result = {
        "hyperparameters": dict(zip(PARAMETERS, theta)),
        "final_in_Theta_pub": True,
        "final_sampling_witness": witness,
        "final_sampling_epsilon_slack": region.epsilon_cap - witness["sampling_epsilon_upper"],
        "final_log_boundary_distance_axis_estimate": feasible.boundary_distance(theta),
        "requested_start": dict(zip(PARAMETERS, requested)),
        "feasible_start": dict(zip(PARAMETERS, initial)),
        "projected_steps": projected_steps,
        "n": args.n,
        "n_train": n_train,
        "n_validation": len(val_rows),
        "n_eligible": n_eligible,
        "all_train": args.all_train,
        "validation_fraction": 0.0 if args.all_train else args.val_frac,
        "split_seed": None if args.all_train else args.split_seed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "batch_sampling_fraction": args.batch_size/n_train,
        "gradient_clip": args.grad_clip,
        "gradient_noise_sd": args.grad_noise_sd,
        "gradient_sensitivity": sensitivity,
        "schedule": args.schedule,
        "learning_rate": args.learning_rate,
        "response_bound_M_Y": args.M_Y,
        "M_aux": args.M_aux if mean_scale is not None else None,
        "centering_epsilon_1": args.epsilon_1 if mean_scale is not None else 0.0,
        "centering_laplace_scale": mean_scale,
        "private_center": center,
        "threshold": threshold,
        "log_price_offset": threshold + center,
        "segment": segment,
        "normalisation_bounds": bounds,
        "coordinate_type": coord_type,
        "gp_kernel": "exp",
        "L_accounted_for": args.L,
        "epsilon0": args.epsilon0,
        "target_certified": target_certified,
        "region_margin": args.region_margin,
        "region_sampling_epsilon_cap": region.epsilon_cap,
        "membership_tol": None if staircase_mode else args.membership_tol,
        "hyperparameter_ranges": feasible.ranges,
        "accounting": accounting,
        "tuning_accountant_sha256": tuning_hash,
        "sampling_accountant_sha256": sampling_hash,
    }
    if staircase_mode:
        result["sampling_staircase"] = {
            "method": "kappa_zero_staircase",
            "kappa": 0.0,
            "r_grid_size": args.grid_size,
            "frontier_tolerance": args.frontier_tol,
            "r_min": region.r_min,
            "alpha_max": region.alpha_max,
            "source_export_sha256": args.staircase_export_sha256,
            "corners": [corner.as_dict() for corner in region.corners],
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.out_history is not None:
        args.out_history.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(history).to_csv(args.out_history, index=False)
    print(f"Final (ell, r, sigma)={theta}; in Theta_pub=True; "
          f"{projected_steps}/{args.steps} SGD proposals needed public-region adjustment")
    print(f"Wrote {args.out}")
    show_final_losses = args.report_every > 0 and len(val_rows) > 0
    save_local_validation = args.local_validation_out is not None and len(val_rows) > 0
    if show_final_losses or save_local_validation:
        X_val = (np.clip(coords[val_rows], lower, upper) - lower)/(upper - lower)
        y_val = log_prices[val_rows] - threshold - center
        X_val = torch.as_tensor(X_val, device=device, dtype=dtype)
        y_val = torch.as_tensor(y_val, device=device, dtype=dtype)
    if show_final_losses:
        score_rng = np.random.default_rng(args.split_seed)
        train_nll = mean_joint_minibatch_nll(X, y, theta, args.batch_size, score_rng)
        val_nll = mean_joint_minibatch_nll(X_val, y_val, theta, args.batch_size, score_rng)
        train_text = f"{train_nll:.9g}" if train_nll is not None else "unavailable"
        val_text = f"{val_nll:.9g}" if val_nll is not None else "unavailable"
        print(f"Final prior joint-NLL per record | train={train_text} | validation={val_text}",
              flush=True)
    if save_local_validation:
        scores = local_validation_nll(X, y, X_val, y_val, theta)
        args.local_validation_out.parent.mkdir(parents=True, exist_ok=True)
        args.local_validation_out.write_text(json.dumps({
            "scope": "local diagnostic using underlying transaction data, outside the DP accounting",
            "n_validation": len(val_rows),
            **scores,
        }, indent=2, allow_nan=False) + "\n")
        print(f"Wrote local validation diagnostics to {args.local_validation_out}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, ArithmeticError) as error:
        sys.exit(f"Error: {error}")
