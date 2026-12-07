#!/usr/bin/env python3
"""Exact GP excursion maps from individual London property transactions.

Fit 2018 transactions using hyperparameters selected by predictive NLL and
cutoffs selected by IoU on public 2017 calibration transactions.

Keep fit_transactions_gp_excursion_london_private_nll_norm.py beside this
script. Private response normalisation is enabled by default and inherits
public settings from the calibration JSON. --centre-only (also --center)
uses only a private mean. Moments are freshly drawn on the full evaluation
dataset and their Laplace scales use its actual record count.
Moment budgets are reoptimised for the loaded private GP, with maximum
epsilon increase 0.5, while respecting the calibration's total epsilon
threshold when present. --norm-max-increase and --epsilon0 override these
caps. Default delta is recomputed as n**(-1.1) for the full evaluation
dataset, rather than reusing the public calibration's delta.
Predictions and paths are transformed back to original centred log-price
units before excursion thresholding, smoothing or IoU evaluation.

Every matched transaction is a separate GP observation at its postcode-lookup
location. Repeated postcodes/coordinates are retained. No spatial training aggregation,
subsampling, or inducing-point approximation is performed. The optional
--gp-compress-duplicates flag uses an exact repeated-location likelihood
identity. Every transaction enters the GP fit with a privately transformed
response clipped to [-1, 1]. Excursion labels use the original
individual-sale indicators 1{log(price_i) > threshold}.

The default background shows original transaction locations as grey dots where
log(price_i) exceeds the excursion threshold and blue downward-pointing triangles
at or below it.
Repeated postcodes overlap at their original coordinates; no jitter or aggregation
is applied. --dot-size and --dot-alpha set the default marker size and opacity.
--blue-triangle-size and --blue-dot-alpha optionally override the filled blue
triangles only. --background heatmap
restores the previous median-price heatmap; its grid/count options are display
settings only. Dots, heatmaps and boundaries never change the fitted GP.
The full non-private probability boundary and smoothed private sample-path
boundaries are overlaid across the public plotting domain by default, including
regions without dots. --mask-outside-point-support restores the optional
public-calibration support mask.
--mask-sparse-outer-region instead applies a public density mask only where
(easting < 515000 AND northing < 170000), (easting < 515000 AND northing > 190000),
or easting > 545000: those grid points need at least five distinct public
calibration locations within 500 metres. All other regions are always kept.
This display-only mask is applied after smoothing
to both probability boundaries and private paths; transaction markers and IoUs
are unchanged.
--smooth-nonprivate-sigma optionally Gaussian-smooths the non-private posterior
probability grid before extracting its C-contour, exporting it and scoring its
IoU. The default is 0 (disabled); the bandwidth is in --pred-grid-size grid cells.
Private-path smoothing remains controlled separately by --smooth-path-sigma.
British National Grid figures show eastings 510000--550000 and northings
165000--192500. IoU counts every transaction inside that rectangle, including
transactions with identical locations and labels.
Original-data figures, transaction CSVs and utility statistics are non-private
research diagnostics. The accountant's n is the number of transaction records.

Coordinates use public calibration bounds. The evaluation script clips each
normalised location to [0,1]^2, retains every transaction, and uses the public
calibration bounds for output grids. Optional support masks use only public
calibration locations.
Select an exponential or squared-exponential kernel with --gp-kernel. Exact GP
fitting uses O(n^2) memory and O(n^3) time; the script reports matrix size.
Kernel construction, validation and predictions are batched; dense Cholesky
still needs quadratic storage. --gp-backend mps selects optional Apple GPU
float32 computation and checks available operators at startup. CPU float64
is the default. Fitted/path factors are reused without releasing extra draws.
Use dp_utils.py with the unit-diagonal mean refinements.
"""

from __future__ import annotations

import argparse
import hashlib
import time
import json
import math
import re
from functools import lru_cache
from dataclasses import asdict
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from scipy.linalg import cho_factor, cho_solve, solve_triangular, cholesky as scipy_cholesky
from scipy.special import ndtr
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import binned_statistic_2d
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RegularGridInterpolator

try:
    import dp_utils
except ImportError as exc:
    raise ImportError(
        "Could not import dp_utils.py. Put the updated dp_utils.py beside "
        "this script (or on PYTHONPATH)."
    ) from exc


from fit_transactions_gp_excursion_london_private_nll_norm import (
    ResponseTransform, add_response_normalisation_arguments, response_normalisation_from_args,
    prepare_gp_responses, print_response_normalisation, optimise_response_normalisation,
    joint_privacy_details,
)


REQUIRED_DP_ACCOUNTANT_VERSION = "tight-rdp-2026-11-spectral"
DP_MODEL = "generic"
DP_ETA = 0.0
DP_KAPPA_FORMULAS = {"exp": "exp(-sqrt(2)/ell)", "se": "exp(-1/ell^2)"}
TRAIN_RESPONSE_BOUND = 1.0
OUTER_PUBLIC_SUPPORT_RULE = {
    "radius_metres": 500.0,
    "min_distinct_locations": 10,
    "easting_below": 515000.0,
    "easting_above": 547000.0,
    "northing_below": 170000.0,
    "northing_above": 190000.0,
}

if (
    getattr(dp_utils, "ACCOUNTANT_VERSION", None) != REQUIRED_DP_ACCOUNTANT_VERSION
    or not callable(getattr(dp_utils, "rdp_bound_components", None))
):
    raise ImportError(
        "Place the updated dp_utils.py with the unit-diagonal mean "
        "refinements beside this script (or on PYTHONPATH)."
    )


PPD_COLUMNS = [
    "transaction_id",
    "price",
    "date",
    "postcode",
    "property_type",
    "new_build",
    "tenure",
    "paon",
    "saon",
    "street",
    "locality",
    "town_city",
    "district",
    "county",
    "ppd_category",
    "record_status",
]

SEGMENT_DESCRIPTIONS = {
    "existing-leasehold-flats": (
        "existing leasehold flats/maisonettes "
        "(property_type=F, new_build=N, tenure=L, ppd_category=A)"
    ),
    "all-standard-residential": (
        "all standard Greater London residential transactions, excluding property_type=O"
    ),
}


def normalise_postcode(s: pd.Series) -> pd.Series:
    """Upper-case postcodes and remove all whitespace for reliable joins."""
    return (
        s.astype("string")
        .str.upper()
        .str.replace(r"\s+", "", regex=True)
        .str.strip()
    )


def read_ppd_london(path: str | Path, segment: str) -> pd.DataFrame:
    """Read HMLR PPD CSV and keep the requested Greater London segment."""
    usecols = [0, 1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15]
    names = [PPD_COLUMNS[i] for i in usecols]

    df = pd.read_csv(
        path,
        header=None,
        names=names,
        usecols=usecols,
        dtype="string",
        low_memory=False,
    )

    for col in ["property_type", "new_build", "tenure", "county", "ppd_category", "record_status"]:
        df[col] = df[col].astype("string").str.upper().str.strip()

    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    london = df[
        (df["county"] == "GREATER LONDON")
        & (df["record_status"] == "A")
        & (df["ppd_category"] == "A")
        & df["postcode"].notna()
        & df["price"].notna()
        & (df["price"] > 0)
    ].copy()

    if segment == "existing-leasehold-flats":
        london = london[
            (london["property_type"] == "F")
            & (london["new_build"] == "N")
            & (london["tenure"] == "L")
        ].copy()
    elif segment == "all-standard-residential":
        london = london[london["property_type"] != "O"].copy()
    else:
        raise ValueError(f"Unknown segment: {segment}")

    london["postcode_key"] = normalise_postcode(london["postcode"])
    london["log_price"] = np.log(london["price"].astype(float))
    return london


def _find_col(cols: list[str], candidates: list[str], pattern: Optional[str] = None) -> Optional[str]:
    lower = {c.lower(): c for c in cols}
    for name in candidates:
        if name.lower() in lower:
            return lower[name.lower()]
    if pattern is not None:
        rx = re.compile(pattern, flags=re.IGNORECASE)
        for c in cols:
            if rx.search(c):
                return c
    return None


def read_postcode_lookup(path: str | Path) -> Tuple[pd.DataFrame, str, str, str]:
    """
    Read postcode lookup and detect postcode/coordinate columns.

    Supports common ONSPD columns:
        pcd, pcd2, pcds, oseast1m, osnrth1m, lat, long
    and common Code-Point Open style columns:
        Postcode, Eastings, Northings
    """
    # NSPL can have many columns: inspect its header, then load only the three used.
    cols = list(pd.read_csv(path, nrows=0).columns)

    pc_col = _find_col(cols, ["pcds", "pcd", "pcd2", "postcode", "Postcode"], r"^pcd|post")
    east_col = _find_col(cols, ["oseast1m", "easting", "eastings", "x"], r"east")
    north_col = _find_col(cols, ["osnrth1m", "northing", "northings", "y"], r"north")

    lat_col = _find_col(cols, ["lat", "latitude"], r"^lat")
    lon_col = _find_col(cols, ["long", "lon", "longitude"], r"lon|long")

    if pc_col is None:
        raise ValueError("Could not detect postcode column in lookup. Expected pcd/pcds/postcode.")

    if east_col is not None and north_col is not None:
        x_col, y_col = east_col, north_col
        coord_type = "bng"
    elif lon_col is not None and lat_col is not None:
        x_col, y_col = lon_col, lat_col
        coord_type = "lonlat"
    else:
        raise ValueError(
            "Could not detect coordinate columns. Expected either easting/northing "
            "or longitude/latitude columns."
        )

    lookup = pd.read_csv(path, usecols=[pc_col, x_col, y_col], dtype="string", low_memory=False)
    keep = lookup[[pc_col, x_col, y_col]].copy()
    keep.columns = ["postcode", "x", "y"]
    keep["postcode_key"] = normalise_postcode(keep["postcode"])
    keep["x"] = pd.to_numeric(keep["x"], errors="coerce")
    keep["y"] = pd.to_numeric(keep["y"], errors="coerce")
    keep = keep.dropna(subset=["postcode_key", "x", "y"]).drop_duplicates("postcode_key")

    return keep[["postcode_key", "x", "y"]], "x", "y", coord_type


def join_coordinates(london: pd.DataFrame, lookup: pd.DataFrame) -> pd.DataFrame:
    mapped = london.merge(lookup, on="postcode_key", how="inner")
    if mapped.empty:
        raise ValueError("No London transactions matched the postcode lookup.")
    return mapped


def make_transaction_dataset(mapped: pd.DataFrame) -> pd.DataFrame:
    """Keep every matched sale, including repeated postcodes and coordinates."""
    transactions = mapped.copy().reset_index(drop=True)
    if transactions.empty:
        raise ValueError("No matched transactions are available for GP regression.")
    values = transactions[["x", "y", "log_price"]].to_numpy(dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("Transaction coordinates and log prices must be finite.")
    return transactions


def transaction_heatmap(
    transactions: pd.DataFrame,
    grid_size: int,
    min_count: int,
    bounds: dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Median original log prices on rectangular display pixels; never GP input."""
    if grid_size < 1 or min_count < 1:
        raise ValueError("Heatmap grid size and minimum display count must be positive.")
    x_edges = np.linspace(bounds["xmin"], bounds["xmax"], grid_size + 1)
    y_edges = np.linspace(bounds["ymin"], bounds["ymax"], grid_size + 1)
    x = transactions["x"].to_numpy(dtype=float)
    y = transactions["y"].to_numpy(dtype=float)
    values = transactions["log_price"].to_numpy(dtype=float)
    medians, _, _, _ = binned_statistic_2d(
        x, y, values, statistic="median", bins=(x_edges, y_edges),
    )
    counts, _, _ = np.histogram2d(x, y, bins=(x_edges, y_edges))
    medians[counts < min_count] = np.nan
    return x_edges, y_edges, medians.T


def transaction_plot_title(transactions: pd.DataFrame, segment: str) -> str:
    years = sorted(transactions["date"].dt.year.dropna().astype(int).unique())
    year_text = ", ".join(str(year) for year in years)
    group = "leasehold flat" if segment == "existing-leasehold-flats" else "residential"
    suffix = f" {year_text}" if year_text else ""
    return f"Greater London {group} transaction prices{suffix}: excursion boundaries"


def report_exact_gp_size(n: int) -> None:
    matrix_gib = 8.0 * n * n / 1024**3
    print(f"GP training records: {n:,} individual transactions; no aggregation or subsampling.")
    print(
        f"Exact dense GP: one float64 n-by-n matrix alone needs {matrix_gib:.2f} GiB; "
        "factorisation and predictions require additional memory. Fitting scales cubically in n.",
        flush=True,
    )


def normalise_xy(X: np.ndarray, bounds: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
    if bounds is None:
        xmin, ymin = X.min(axis=0)
        xmax, ymax = X.max(axis=0)
        bounds = {"xmin": float(xmin), "xmax": float(xmax), "ymin": float(ymin), "ymax": float(ymax)}
    scale_x = bounds["xmax"] - bounds["xmin"]
    scale_y = bounds["ymax"] - bounds["ymin"]
    if scale_x <= 0 or scale_y <= 0:
        raise ValueError("Degenerate coordinate range; cannot normalise coordinates.")
    Xn = np.empty_like(X, dtype=float)
    Xn[:, 0] = (X[:, 0] - bounds["xmin"]) / scale_x
    Xn[:, 1] = (X[:, 1] - bounds["ymin"]) / scale_y
    return Xn, bounds


def exp_kernel(X: np.ndarray, Z: np.ndarray, ell: float) -> np.ndarray:
    """Exact exponential kernel with in-place distance conversion to save memory."""
    if not np.isfinite(ell) or ell <= 0:
        raise ValueError("Kernel lengthscale must be finite and positive.")
    distances = cdist(X, Z, metric="euclidean")
    distances *= -1.0 / ell
    np.exp(distances, out=distances)
    return distances


def se_kernel(X: np.ndarray, Z: np.ndarray, ell: float) -> np.ndarray:
    """Squared-exponential kernel with Euclidean lengthscale ell."""
    if not np.isfinite(ell) or ell <= 0:
        raise ValueError("Kernel lengthscale must be finite and positive.")
    squared_distances = cdist(X, Z, metric="sqeuclidean")
    # Divide twice so ell**2 need not be representable.
    with np.errstate(over="ignore"):
        squared_distances /= ell
        squared_distances /= ell
    squared_distances *= -0.5
    return np.exp(squared_distances, out=squared_distances)


GP_KERNELS = {"exp": exp_kernel, "se": se_kernel}


# ---------------------------------------------------------------------
# Batched exact dense-GP computations (optional PyTorch MPS/CUDA backend)
# ---------------------------------------------------------------------
_GP_CONFIG = {"kernel": "exp", "backend": "scipy", "dtype": "float64", "block_size": 256,
              "prediction_batch_size": 256, "compress_duplicates": False, "threads": None}
_GP_TORCH = None
_GP_LAST_FIT = None
_GP_LAST_KEY = None
_GP_FIT_COUNT = 0
_GP_FIT_HITS = 0
_GP_PATH_HITS = 0
_GP_THREAD_LIMITER = None


def clear_gp_cache() -> None:
    global _GP_LAST_FIT, _GP_LAST_KEY
    _GP_LAST_FIT = None
    _GP_LAST_KEY = None
    if _GP_TORCH is not None:
        if _GP_CONFIG["backend"] == "mps":
            _GP_TORCH.mps.empty_cache()
        elif _GP_CONFIG["backend"] == "cuda":
            _GP_TORCH.cuda.empty_cache()


def gp_array_key(*arrays: np.ndarray) -> str:
    digest = hashlib.blake2b(digest_size=16)
    for array in arrays:
        array = np.ascontiguousarray(array, dtype=np.float64)
        digest.update(str(array.shape).encode("ascii"))
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def add_gp_computation_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--gp-kernel", choices=tuple(GP_KERNELS), default=None,
        help=("Exponential (exp) or squared-exponential (se) kernel. "
              "Defaults to the calibration kernel or exp for older summaries."),
    )
    parser.add_argument(
        "--gp-backend", choices=["scipy", "mps", "cuda", "torch-cpu"], default="scipy",
        help="scipy: CPU LAPACK; mps: Apple GPU; cuda: NVIDIA GPU. Torch backends require PyTorch.",
    )
    parser.add_argument(
        "--gp-dtype", choices=["float64", "float32"], default=None,
        help="Default float64 on CPU/CUDA; float32 on MPS, which cannot use float64.",
    )
    parser.add_argument(
        "--kernel-block-size", type=int, default=256,
        help="Columns per training-kernel construction block; controls temporary memory, not training size.",
    )
    parser.add_argument(
        "--gp-compress-duplicates", action="store_true", default=True,
        help=("Opt-in exact algebraic reduction of identical coordinates: use their mean and noise "
              "variance (r^2+jitter)/multiplicity. Same posterior; all transactions still count for DP and IoU."),
    )
    parser.add_argument("--gp-threads", type=int, default=None, help="Optional CPU BLAS/PyTorch thread limit.")


def configure_gp_computation(args) -> None:
    global _GP_TORCH, _GP_THREAD_LIMITER, _GP_FIT_COUNT, _GP_FIT_HITS, _GP_PATH_HITS
    clear_gp_cache()
    _GP_TORCH = None
    kernel = getattr(args, "gp_kernel", None) or "exp"
    backend = args.gp_backend
    dtype = args.gp_dtype or ("float32" if backend == "mps" else "float64")
    if args.kernel_block_size < 1 or args.chunk_size < 1:
        raise ValueError("Kernel and prediction batch sizes must be positive.")
    if args.gp_threads is not None and args.gp_threads < 1:
        raise ValueError("--gp-threads must be positive.")
    if backend == "mps" and dtype != "float32":
        raise ValueError("Apple MPS does not support float64. Use --gp-dtype float32 or --gp-backend scipy.")
    _GP_CONFIG.update(kernel=kernel, backend=backend, dtype=dtype, block_size=args.kernel_block_size,
                      prediction_batch_size=args.chunk_size, compress_duplicates=args.gp_compress_duplicates,
                      threads=args.gp_threads)
    _GP_FIT_COUNT = _GP_FIT_HITS = _GP_PATH_HITS = 0
    if _GP_THREAD_LIMITER is not None:
        _GP_THREAD_LIMITER.restore_original_limits()
        _GP_THREAD_LIMITER = None
    if args.gp_threads is not None:
        try:
            from threadpoolctl import threadpool_limits
            _GP_THREAD_LIMITER = threadpool_limits(limits=args.gp_threads)
        except ImportError:
            raise ImportError("Install threadpoolctl to use --gp-threads.") from None
    if backend != "scipy":
        try:
            import torch
        except ImportError:
            raise ImportError("Install PyTorch with 'python -m pip install torch' for --gp-backend " + backend) from None
        if backend == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("Apple MPS is unavailable in this Python/macOS installation. Use --gp-backend scipy.")
        if backend == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use --gp-backend scipy, or mps on Apple Silicon.")
        if args.gp_threads is not None:
            torch.set_num_threads(args.gp_threads)
        _GP_TORCH = torch
        device = "cpu" if backend == "torch-cpu" else backend
        tdtype = torch.float32 if dtype == "float32" else torch.float64
        # Probe the actual operators on this hardware/version before reading data.
        try:
            with torch.no_grad():
                a = torch.tensor([[2.0, .2], [.2, 1.0]], dtype=tdtype, device=device)
                b = torch.tensor([[1.0], [-.5]], dtype=tdtype, device=device)
                factor = torch.linalg.cholesky(a)
                v = torch.linalg.solve_triangular(factor, b, upper=False)
                solution = torch.linalg.solve_triangular(factor.T, v, upper=True)
                residual = float(torch.max(torch.abs(a @ solution - b)).cpu())
                if not math.isfinite(residual) or residual > (1e-5 if dtype == "float32" else 1e-11):
                    raise RuntimeError(f"Linear-algebra self-test residual {residual:g}")
            del a, b, factor, v, solution
        except Exception as exc:
            raise RuntimeError(
                f"{backend} Cholesky/triangular-solve startup test failed: {exc}. "
                "Update PyTorch/macOS or use --gp-backend scipy; no silent CPU fallback is performed."
            ) from exc
    print(
        f"GP computation: backend={backend}, dtype={dtype}, kernel={kernel}, kernel blocks={args.kernel_block_size}, "
        f"prediction batches={args.chunk_size}, exact repeated-location reduction={args.gp_compress_duplicates}",
        flush=True,
    )
    if backend == "mps":
        print("Apple GPU computation uses float32; small numerical differences from CPU float64 are expected.", flush=True)


def gp_computation_metadata() -> dict:
    return dict(_GP_CONFIG, numerical_method="dense_cholesky_no_kernel_approximation",
                original_transaction_records_retained=True,
                fits=_GP_FIT_COUNT, fit_cache_hits=_GP_FIT_HITS, path_factor_cache_hits=_GP_PATH_HITS,
                torch_version=None if _GP_TORCH is None else _GP_TORCH.__version__)


class DenseGPFit:
    """One reusable factorisation of the original GP posterior.

    Optional repeated-location compression is an exact likelihood identity:
    m independent observations at x are equivalent for this posterior to their
    mean with observation variance (r^2+jitter)/m. No spatial binning is done.
    """
    def __init__(self, X, y, ell, r, jitter):
        self.ell = float(ell)
        self.kernel = GP_KERNELS[_GP_CONFIG["kernel"]]
        self.dtype = np.dtype(_GP_CONFIG["dtype"])
        self.backend = _GP_CONFIG["backend"]
        self.device = "cpu" if self.backend == "torch-cpu" else self.backend
        self.torch = _GP_TORCH
        self.n_records = len(X)
        self.X = np.asarray(X, dtype=float)
        response = np.asarray(y, dtype=float)
        if self.X.ndim != 2 or response.shape != (len(self.X),) or len(response) == 0:
            raise ValueError("Expected non-empty coordinates and one response per transaction.")
        if not np.all(np.isfinite(self.X)) or not np.all(np.isfinite(response)):
            raise ValueError("GP coordinates/responses must be finite.")
        if r <= 0 or not np.isfinite(r) or jitter <= 0 or not np.isfinite(jitter):
            raise ValueError("GP regularisation and numerical jitter must be positive and finite.")
        counts = np.ones(len(self.X), dtype=float)
        if _GP_CONFIG["compress_duplicates"]:
            self.X, inverse, counts = np.unique(self.X, axis=0, return_inverse=True, return_counts=True)
            response = np.bincount(inverse, weights=response) / counts
        self.noise_diag = (r*r + jitter) / counts
        n = len(self.X)
        self.path_key = self.path_value = None
        started = time.perf_counter()
        print(
            f"[GP fit] {self.n_records:,} transactions -> {n:,} factor rows; "
            f"ell={ell:g}, r={r:g}; matrix {n*n*self.dtype.itemsize/1024**3:.2f} GiB ({self.backend}).",
            flush=True,
        )
        block_size = _GP_CONFIG["block_size"]
        if self.backend == "scipy":
            # Column-major allocation lets LAPACK factor this same buffer in place.
            matrix = np.empty((n, n), dtype=self.dtype, order="F")
            for start in range(0, n, block_size):
                stop = min(start + block_size, n)
                matrix[:, start:stop] = self.kernel(self.X, self.X[start:stop], self.ell)
            matrix[np.diag_indices(n)] += self.noise_diag
            print("[GP fit] kernel ready; starting CPU Cholesky...", flush=True)
            self.factor, self.lower = cho_factor(matrix, lower=True, overwrite_a=True, check_finite=False)
            self.alpha = cho_solve((self.factor, True), np.asarray(response, dtype=self.dtype), check_finite=False)
        else:
            torch = self.torch
            tdtype = torch.float32 if self.dtype == np.float32 else torch.float64
            matrix = torch.empty((n, n), dtype=tdtype, device=self.device)
            with torch.no_grad():
                for start in range(0, n, block_size):
                    stop = min(start + block_size, n)
                    matrix[:, start:stop] = self.tensor(self.kernel(self.X, self.X[start:stop], self.ell))
                matrix.diagonal().add_(self.tensor(self.noise_diag))
                print(f"[GP fit] kernel ready; starting {self.backend} Cholesky...", flush=True)
                self.factor = torch.linalg.cholesky(matrix)
                del matrix
                v = torch.linalg.solve_triangular(self.factor, self.tensor(response[:, None]), upper=False)
                self.alpha = torch.linalg.solve_triangular(self.factor.T, v, upper=True)[:, 0]
            self.lower = True
        if self.backend == "mps":
            self.torch.mps.synchronize()
            self.torch.mps.empty_cache()
        elif self.backend == "cuda":
            self.torch.cuda.synchronize()
            self.torch.cuda.empty_cache()
        print(f"[GP fit] factorisation complete in {time.perf_counter()-started:.1f}s.", flush=True)

    def __iter__(self):
        # Compatibility for callers inspecting a CPU fit; internal predictions
        # always use self.X so the optional exact compression stays consistent.
        yield (self.factor, self.lower)
        yield self.alpha

    def tensor(self, value):
        torch = self.torch
        tdtype = torch.float32 if self.dtype == np.float32 else torch.float64
        return torch.as_tensor(np.ascontiguousarray(value), dtype=tdtype, device=self.device)

    def numpy(self, value):
        if self.backend == "scipy":
            return np.asarray(value, dtype=float)
        return value.detach().cpu().numpy().astype(float, copy=False)

    def solve_cross(self, X_test):
        """Return mean and L^{-1} k(X_train,X_test) for one test batch."""
        cross = self.kernel(self.X, np.asarray(X_test, dtype=float), self.ell)
        if self.backend == "scipy":
            cross = np.asarray(cross, dtype=self.dtype, order="F")
            mean = cross.T @ self.alpha
            solved = solve_triangular(self.factor, cross, lower=True, overwrite_b=True, check_finite=False)
        else:
            with self.torch.no_grad():
                cross = self.tensor(cross)
                mean = cross.T @ self.alpha
                solved = self.torch.linalg.solve_triangular(self.factor, cross, upper=False)
        return mean, solved

    def moments(self, X_test, chunk_size):
        X_test = np.asarray(X_test, dtype=float)
        if chunk_size < 1:
            raise ValueError("Prediction batch size must be positive.")
        mean, variance = np.empty(len(X_test)), np.empty(len(X_test))
        for start in range(0, len(X_test), chunk_size):
            stop = min(start + chunk_size, len(X_test))
            mu, v = self.solve_cross(X_test[start:stop])
            if self.backend == "scipy":
                var = 1.0 - np.einsum("ij,ij->j", v, v, dtype=np.float64)
            else:
                with self.torch.no_grad():
                    var = self.numpy(1.0 - self.torch.sum(v*v, dim=0))
            if np.min(var) < (-2e-4 if self.dtype == np.float32 else -1e-9):
                raise FloatingPointError("Materially negative posterior variance; try --gp-backend scipy --gp-dtype float64.")
            mean[start:stop] = self.numpy(mu)
            variance[start:stop] = np.maximum(var, 1e-12)
            del mu, v, var
        return mean, variance

    def sample_paths(self, X_test, sigma, n_samples, seed, jitter):
        global _GP_PATH_HITS
        if n_samples < 0:
            raise ValueError("Posterior path count cannot be negative.")
        X_test = np.asarray(X_test, dtype=float)
        if n_samples == 0:
            return np.empty((len(X_test), 0))
        key = (gp_array_key(X_test), float(jitter))
        if key == self.path_key:
            _GP_PATH_HITS += 1
            mean, chol = self.path_value
        else:
            n_test = len(X_test)
            mean = np.empty(n_test)
            if self.backend == "scipy":
                solved = np.empty((len(self.X), n_test), dtype=self.dtype, order="F")
            else:
                tdtype = self.torch.float32 if self.dtype == np.float32 else self.torch.float64
                solved = self.torch.empty((len(self.X), n_test), dtype=tdtype, device=self.device)
            for start in range(0, n_test, _GP_CONFIG["prediction_batch_size"]):
                stop = min(start + _GP_CONFIG["prediction_batch_size"], n_test)
                mu, v = self.solve_cross(X_test[start:stop])
                mean[start:stop] = self.numpy(mu)
                solved[:, start:stop] = v
                del mu, v
            prior = self.kernel(X_test, X_test, self.ell)
            if self.backend == "scipy":
                covariance = np.asarray(prior, dtype=self.dtype) - solved.T @ solved
            else:
                with self.torch.no_grad():
                    covariance = self.tensor(prior) - solved.T @ solved
            del prior, solved
            covariance = .5 * (covariance + covariance.T)
            chol = None
            current_jitter = float(jitter)
            for _ in range(8):
                try:
                    if self.backend == "scipy":
                        work = np.array(covariance, dtype=self.dtype, order="F", copy=True)
                        work[np.diag_indices(n_test)] += current_jitter
                        chol = scipy_cholesky(work, lower=True, overwrite_a=True, check_finite=False)
                    else:
                        with self.torch.no_grad():
                            work = covariance.clone()
                            work.diagonal().add_(current_jitter)
                            chol = self.numpy(self.torch.linalg.cholesky(work))
                    del work
                    break
                except (np.linalg.LinAlgError, RuntimeError) as exc:
                    message = str(exc).lower()
                    if isinstance(exc, RuntimeError) and (
                        any(s in message for s in ["out of memory", "not implemented", "invalid buffer"])
                        or not any(s in message for s in ["positive-definite", "positive definite", "cholesky"])
                    ):
                        raise
                    current_jitter *= 10.0
            if chol is None:
                raise np.linalg.LinAlgError("Posterior covariance Cholesky failed; use CPU float64.")
            if current_jitter > jitter:
                print(f"[GP paths] numerical covariance jitter increased to {current_jitter:g}.", flush=True)
            chol = np.asarray(chol, dtype=float)
            self.path_key, self.path_value = key, (mean, chol)
            del covariance
        # NumPy RNG preserves the previous separate plot/evaluation random streams.
        z = np.random.default_rng(seed).standard_normal((len(X_test), n_samples))
        return mean[:, None] + sigma * (chol @ z)


def gp_fit(X: np.ndarray, y: np.ndarray, ell: float, r: float, jitter: float = 1e-8):
    """Cache at most one fit; evict it before allocating a new dense kernel."""
    global _GP_LAST_KEY, _GP_LAST_FIT, _GP_FIT_COUNT, _GP_FIT_HITS
    key = (gp_array_key(X, y), float(ell), float(r), float(jitter), tuple(_GP_CONFIG.items()))
    if key == _GP_LAST_KEY and _GP_LAST_FIT is not None:
        _GP_FIT_HITS += 1
        return _GP_LAST_FIT
    clear_gp_cache()
    result = DenseGPFit(X, y, ell, r, jitter)
    _GP_LAST_KEY, _GP_LAST_FIT = key, result
    _GP_FIT_COUNT += 1
    return result


def gp_predict_moments(X_train, y_train, X_test, ell, r, chunk_size=256):
    return gp_fit(X_train, y_train, ell, r).moments(X_test, chunk_size)


def gp_predict_prob(
    X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray,
    ell: float, r: float, sigma: float, chunk_size: int = 256,
    *, response_transform: ResponseTransform | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Original-response excursion probabilities and means; unit-kernel variance."""
    transform = response_transform or ResponseTransform()
    mean, variance = gp_predict_moments(X_train, y_train, X_test, ell, r, chunk_size)
    mean = transform.to_response_units(mean)
    raw_sigma = transform.prediction_sigma(sigma)
    return ndtr(mean / (raw_sigma * np.sqrt(variance))), mean, variance


def gp_sample_paths(
    X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray,
    ell: float, r: float, sigma: float, n_samples: int, seed: int, jitter: float = 1e-8,
    *, response_transform: ResponseTransform | None = None,
) -> np.ndarray:
    """Draw in fitting units and restore the entire path before thresholding."""
    transform = response_transform or ResponseTransform()
    draws = gp_fit(X_train, y_train, ell, r, jitter).sample_paths(
        X_test, transform.fitting_sigma(sigma), n_samples, seed, jitter,
    )
    return transform.to_response_units(draws)



def iou_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.astype(bool)
    y_pred = y_pred.astype(bool)
    inter = np.logical_and(y_true, y_pred).sum()
    union = np.logical_or(y_true, y_pred).sum()
    if union == 0:
        return 1.0
    return float(inter / union)


def evaluate_grid_excursion_iou(
    X_grid: np.ndarray,
    grid_shape: Tuple[int, int],
    fields: np.ndarray,
    X_locations: np.ndarray,
    original_labels: np.ndarray,
    *,
    cutoff: float = 0.0,
    inclusive: bool = False,
) -> dict:
    """Score each transaction, interpolating at its model location before thresholding."""
    centres = np.asarray(X_locations, dtype=float)
    truth = np.asarray(original_labels, dtype=bool)
    if centres.ndim != 2 or centres.shape[1] != 2:
        raise ValueError("Expected two model coordinates per transaction")
    if truth.shape != (len(centres),) or len(truth) == 0:
        raise ValueError("Expected one original excursion label per transaction")
    ny, nx = grid_shape
    if ny < 2 or nx < 2 or np.shape(X_grid) != (ny * nx, 2):
        raise ValueError("IoU needs a regular grid with at least two points on each axis")
    grid_coordinates = np.asarray(X_grid, dtype=float).reshape(ny, nx, 2)
    grid_x = grid_coordinates[0, :, 0]
    grid_y = grid_coordinates[:, 0, 1]
    if (not np.all(np.diff(grid_x) > 0) or not np.all(np.diff(grid_y) > 0)
            or not np.allclose(grid_coordinates[:, :, 0], grid_x[None, :])
            or not np.allclose(grid_coordinates[:, :, 1], grid_y[:, None])):
        raise ValueError("IoU grid must be an increasing Cartesian xy grid")
    fields = np.asarray(fields, dtype=float)
    if fields.ndim == 2:
        fields = fields[:, :, None]
    if fields.ndim != 3 or fields.shape[:2] != (ny, nx) or fields.shape[2] < 1:
        raise ValueError("Expected grid fields of shape (ny, nx, n_fields), n_fields >= 1")
    interpolator = RegularGridInterpolator(
        (grid_y, grid_x), fields, method="linear", bounds_error=True,
    )
    values_at_locations = interpolator(centres[:, [1, 0]])
    predicted = values_at_locations >= cutoff if inclusive else values_at_locations > cutoff
    tp = np.count_nonzero(predicted & truth[:, None], axis=0)
    fp = np.count_nonzero(predicted & ~truth[:, None], axis=0)
    fn = np.count_nonzero(~predicted & truth[:, None], axis=0)
    union = tp + fp + fn
    ious = np.divide(tp, union, out=np.ones(fields.shape[2], dtype=float), where=union > 0)
    return {
        "diagnostic_only_not_dp": True,
        "evaluation_unit": "individual_transactions_at_public_bound_model_locations",
        "reference": "original_transaction_log_price > threshold",
        "score_interpolation": "bilinear_values_before_thresholding",
        "support_mask_interpolated": False,
        "n_transactions": int(len(truth)),
        "n_positive_reference": int(np.count_nonzero(truth)),
        "cutoff": float(cutoff),
        "threshold_inclusive": bool(inclusive),
        "iou_per_field": ious.tolist(),
        "true_positive_per_field": tp.tolist(),
        "false_positive_per_field": fp.tolist(),
        "false_negative_per_field": fn.tolist(),
        "empty_union_iou_convention": 1.0,
    }


def evaluate_private_sample_path_iou(
    X_train: np.ndarray,
    y_train: np.ndarray,
    original_labels: np.ndarray,
    ell: float,
    r: float,
    sigma: float,
    n_paths: int,
    seed: int,
    *,
    X_grid: np.ndarray,
    grid_shape: Tuple[int, int],
    smooth_sigma: float,
    X_locations: Optional[np.ndarray] = None,
    response_transform: ResponseTransform | None = None,
) -> dict:
    """Score plot-grid-smoothed paths at original transaction locations.

    The joint posterior covariance is factored once for the entire batch.
    Use the same grid and smooth_path_grids filter as the displayed paths,
    then bilinearly interpolate the smoothed VALUES at the supplied X_locations
    (after public-bound coordinate clipping), before thresholding. These may be
    a regional subset; original_labels must match that subset. If X_locations
    is omitted, score all X_train locations. Training always uses all X_train.
    Score each path separately, counting each transaction at repeated coordinates.
    Scoring uses the posterior field before the display-only public support mask.
    These IoUs use private ground truth and are non-private diagnostics.
    """
    if n_paths < 1:
        raise ValueError("n_paths must be positive for sample-path IoU evaluation")
    if not np.isfinite(smooth_sigma) or smooth_sigma < 0:
        raise ValueError("Sample-path smoothing sigma must be finite and nonnegative")
    ny, nx = grid_shape
    paths = gp_sample_paths(
        X_train=X_train, y_train=y_train, X_test=X_grid,
        ell=ell, r=r, sigma=sigma, n_samples=n_paths, seed=seed, response_transform=response_transform,
    ).reshape(ny, nx, n_paths)
    paths = smooth_path_grids(paths, sigma=smooth_sigma)
    scores = evaluate_grid_excursion_iou(
        X_grid, grid_shape, paths,
        X_train if X_locations is None else X_locations, original_labels,
    )
    ious = np.asarray(scores["iou_per_field"], dtype=float)
    sd_ddof = 1 if n_paths > 1 else 0
    return {
        "diagnostic_only_not_dp": True,
        "evaluation_unit": scores["evaluation_unit"],
        "reference": "original_transaction_log_price > threshold",
        "posterior_sample_threshold": 0.0,
        "plot_smoothing_applied": bool(smooth_sigma > 0),
        "smooth_path_sigma": float(smooth_sigma),
        "sampling_grid_shape": [int(ny), int(nx)],
        "score_interpolation": "bilinear_values_after_plot_grid_smoothing",
        "support_mask_interpolated": False,
        "n_transactions": scores["n_transactions"],
        "n_positive_reference": scores["n_positive_reference"],
        "n_paths": int(n_paths),
        "seed": int(seed),
        "iou_mean": float(np.mean(ious)),
        "iou_sd": float(np.std(ious, ddof=sd_ddof)),
        "sd_ddof": sd_ddof,
        "empty_union_iou_convention": 1.0,
        "iou_per_path": ious.tolist(),
        "true_positive_per_path": scores["true_positive_per_field"],
        "false_positive_per_path": scores["false_positive_per_field"],
        "false_negative_per_path": scores["false_negative_per_field"],
    }


def kernel_unit_square_kappa(ell: float, kernel: str) -> float:
    """Return the minimum kernel value, attained at opposite unit-square corners."""
    ell = float(ell)
    if not math.isfinite(ell) or ell <= 0.0:
        raise ValueError("ell must be finite and positive for DP accounting.")
    if kernel == "exp":
        return math.exp(-math.sqrt(2.0) / ell)
    if kernel == "se":
        return math.exp(-1.0 / ell / ell)
    raise ValueError(f"Unsupported GP kernel {kernel!r}.")


@lru_cache(maxsize=None)
def _generic_sensitivity_components_cached(
    n: int,
    r: float,
    kappa: float,
    M_Y: float,
) -> tuple[float, float, float, float]:
    """Cache the sigma-independent tightened generic sensitivities."""
    components = dp_utils.generic_sensitivity_components(
        n=int(n),
        r=float(r),
        kappa=kappa,
        M_Y=float(M_Y),
    )
    return (
        float(components["coupled"]),
        float(components["operator"]),
        float(components["spectral"]),
        float(components["minimum"]),
    )


def dp_epsilon_details_for_params(n, ell, r, sigma, M_Y, L, delta, alpha_grid_size,
                                  *, normalisation=None):
    return joint_privacy_details(n=n, ell=ell, r=r, sigma=sigma, M_Y=M_Y, L=L,
                                 delta=delta, alpha_grid_size=alpha_grid_size,
                                 normalisation=normalisation, kernel=_GP_CONFIG["kernel"])


def make_prediction_grid(
    X_orig: np.ndarray,
    grid_size: int,
    margin_frac: float,
    *,
    bounds: Optional[dict] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Make a fixed output grid; private evaluation reuses public calibration bounds."""
    if grid_size < 2 or not np.isfinite(margin_frac) or margin_frac < 0:
        raise ValueError("Prediction grids need size >= 2 and a finite nonnegative margin.")
    if bounds is None:
        xmin, ymin = X_orig.min(axis=0)
        xmax, ymax = X_orig.max(axis=0)
    else:
        xmin, xmax = bounds["xmin"], bounds["xmax"]
        ymin, ymax = bounds["ymin"], bounds["ymax"]
    dx, dy = xmax - xmin, ymax - ymin
    if dx <= 0 or dy <= 0:
        raise ValueError("Prediction bounds must have positive width and height.")
    gx = np.linspace(xmin - margin_frac * dx, xmax + margin_frac * dx, grid_size)
    gy = np.linspace(ymin - margin_frac * dy, ymax + margin_frac * dy, grid_size)
    XX, YY = np.meshgrid(gx, gy, indexing="xy")
    return XX, YY, np.column_stack([XX.ravel(), YY.ravel()])


def estimate_point_support_radius(
    X_points_orig: np.ndarray,
    user_radius: Optional[float],
    radius_factor: float,
) -> float:
    """Estimate display support from distinct PUBLIC calibration locations only.

    Deduplication here estimates geometric spacing; it never changes GP records.
    """
    if user_radius is not None:
        if not np.isfinite(user_radius) or user_radius <= 0:
            raise ValueError("--support-radius must be finite and positive.")
        return float(user_radius)
    if not np.isfinite(radius_factor) or radius_factor <= 0:
        raise ValueError("--support-radius-factor must be finite and positive.")
    points = np.unique(np.asarray(X_points_orig, dtype=float), axis=0)
    if len(points) < 2:
        raise ValueError("At least two distinct public locations are needed to estimate support.")
    distances, _ = cKDTree(points).query(points, k=2)
    return float(radius_factor * np.median(distances[:, 1]))


def mask_grid_to_point_support(
    X_grid_orig: np.ndarray,
    X_points_orig: np.ndarray,
    support_radius: float,
) -> np.ndarray:
    """Return True near at least one public calibration transaction location."""
    tree = cKDTree(X_points_orig)
    dists, _ = tree.query(X_grid_orig, k=1)
    return dists <= support_radius


def mask_grid_to_public_outer_support(
    X_grid_orig: np.ndarray,
    X_public_orig: np.ndarray,
) -> np.ndarray:
    """Apply public density support only in two western corners and the east strip.

    Selected regions are (x < 515000 AND y < 170000), (x < 515000 AND y > 190000),
    OR x > 545000 (strict comparisons). There, require five DISTINCT public
    locations within 500 m, including locations exactly 500 m away. Everywhere
    else is kept, regardless of density. Private evaluation locations are never
    used to construct the support mask.
    """
    grid = np.asarray(X_grid_orig, dtype=float)
    public = np.asarray(X_public_orig, dtype=float)
    if grid.ndim != 2 or grid.shape[1] != 2 or not np.isfinite(grid).all():
        raise ValueError("Expected finite original BNG grid coordinates of shape (n, 2).")
    if public.ndim != 2 or public.shape[1] != 2 or not np.isfinite(public).all():
        raise ValueError("Expected finite PUBLIC calibration coordinates of shape (n, 2).")
    public = np.unique(public, axis=0)
    rule = OUTER_PUBLIC_SUPPORT_RULE
    outer = (
        ((grid[:, 0] < rule["easting_below"]) & (grid[:, 1] < rule["northing_below"]))
        | ((grid[:, 0] < rule["easting_below"]) & (grid[:, 1] > rule["northing_above"]))
        | (grid[:, 0] > rule["easting_above"])
    )
    keep = np.ones(len(grid), dtype=bool)
    if np.any(outer):
        keep[outer] = False
        if len(public) >= rule["min_distinct_locations"]:
            fifth_distance, _ = cKDTree(public).query(
                grid[outer], k=[rule["min_distinct_locations"]],
            )
            keep[outer] = fifth_distance[:, 0] <= rule["radius_metres"]
    return keep


def apply_support_mask_2d(Z: np.ndarray, mask_flat: np.ndarray) -> np.ndarray:
    """Set values outside the observed-transaction support to NaN for plotting/contours."""
    out = np.asarray(Z, dtype=float).copy()
    mask = mask_flat.reshape(out.shape)
    out[~mask] = np.nan
    return out


def apply_support_mask_3d(Z: np.ndarray, mask_flat: np.ndarray) -> np.ndarray:
    """Set values outside support to NaN for an array of path grids (..., n_paths)."""
    out = np.asarray(Z, dtype=float).copy()
    mask = mask_flat.reshape(out.shape[:2])
    out[~mask, :] = np.nan
    return out


def smooth_path_grids(path_grids: np.ndarray, sigma: float) -> np.ndarray:
    """
    Smooth posterior sample-path grids before extracting zero-contours.

    Parameters
    ----------
    path_grids:
        Array of shape (ny, nx, n_paths).
    sigma:
        Gaussian smoothing bandwidth in grid-cell units. Use sigma=0 to disable.

    Notes
    -----
    Smoothing is applied before the observed-support mask is imposed, so the
    Gaussian filter does not interact with NaNs. This is a visual post-processing
    step for the displayed paths and their IoU scores; it does not change the
    fitted GP, the probability boundary, the hyperparameters, or the DP accounting.
    """
    if sigma <= 0:
        return np.asarray(path_grids, dtype=float).copy()
    out = np.asarray(path_grids, dtype=float).copy()
    for j in range(out.shape[-1]):
        out[:, :, j] = gaussian_filter(out[:, :, j], sigma=float(sigma), mode="nearest")
    return out


def extract_contours(XX: np.ndarray, YY: np.ndarray, Z: np.ndarray, level: float) -> list[pd.DataFrame]:
    fig, ax = plt.subplots()
    Z_plot = np.ma.masked_invalid(Z)
    if Z_plot.count() == 0 or not (np.nanmin(Z) < level < np.nanmax(Z)):
        plt.close(fig)
        return []
    cs = ax.contour(XX, YY, Z_plot, levels=[level])
    contour_dfs = []
    # Matplotlib exposes all contour segments through allsegs.
    for seg_id, seg in enumerate(cs.allsegs[0]):
        if len(seg) == 0:
            continue
        contour_dfs.append(pd.DataFrame({
            "segment": seg_id,
            "x": seg[:, 0],
            "y": seg[:, 1],
        }))
    plt.close(fig)
    return contour_dfs



def plot_region_bounds(coord_type: str, XX: np.ndarray, YY: np.ndarray) -> dict:
    """Use the same original-coordinate rectangle for plotting and IoU selection."""
    if coord_type == "bng":
        return {"xmin": 510000.0, "xmax": 550000.0, "ymin": 165000.0, "ymax": 192500.0}
    return {"xmin": float(XX.min()), "xmax": float(XX.max()),
            "ymin": float(YY.min()), "ymax": float(YY.max())}


def plot_minimal_comparison(
    transactions: pd.DataFrame,
    XX: np.ndarray,
    YY: np.ndarray,
    P_public: np.ndarray,
    C_public: float,
    threshold: float,
    coord_type: str,
    out_figure: str,
    title: str,
    sample_XX: Optional[np.ndarray] = None,
    sample_YY: Optional[np.ndarray] = None,
    sample_paths: Optional[np.ndarray] = None,
    sample_level: float = 0.0,
    heatmap_grid_size: int = 100,
    heatmap_min_count: int = 1,
    background: str = "dots",
    dot_size: float = 4.0,
    dot_alpha: float = 0.40,
    blue_dot_alpha: Optional[float] = None,
    blue_triangle_size: Optional[float] = None,
) -> None:
    """
    Minimal paper-style plot:
      - above-threshold original transaction locations as grey dots by default;
      - at/below-threshold transactions as filled blue downward-pointing triangles;
      - optional greyscale display-only heatmap of transaction log prices;
      - the non-private posterior-probability excursion boundary p_D(x)=C;
      - optional single posterior sample-path boundaries f_D^{(j)}(x)=0.

    The posterior probability field itself is not plotted. Points use original
    log-price labels and coordinates; their size/opacity affect only display.
    """
    if background not in {"dots", "heatmap"}:
        raise ValueError("Plot background must be dots or heatmap.")
    if not np.isfinite(dot_size) or dot_size <= 0:
        raise ValueError("--dot-size must be finite and positive.")
    if not np.isfinite(dot_alpha) or not 0 <= dot_alpha <= 1:
        raise ValueError("--dot-alpha must be between 0 and 1.")
    blue_dot_alpha = dot_alpha if blue_dot_alpha is None else blue_dot_alpha
    if not np.isfinite(blue_dot_alpha) or not 0 <= blue_dot_alpha <= 1:
        raise ValueError("--blue-dot-alpha must be between 0 and 1.")
    blue_triangle_size = dot_size if blue_triangle_size is None else blue_triangle_size
    if not np.isfinite(blue_triangle_size) or blue_triangle_size <= 0:
        raise ValueError("--blue-triangle-size must be finite and positive.")
    fig, ax = plt.subplots(figsize=(8.4, 8.0))

    display_bounds = {
        "xmin": float(XX.min()), "xmax": float(XX.max()),
        "ymin": float(YY.min()), "ymax": float(YY.max()),
    }
    if background == "dots":
        above_threshold = transactions["log_price"].to_numpy(dtype=float) > threshold
        negative_transactions = transactions.loc[~above_threshold]
        positive_transactions = transactions.loc[above_threshold]
        ax.scatter(
            negative_transactions["x"].to_numpy(dtype=float),
            negative_transactions["y"].to_numpy(dtype=float),
            s=blue_triangle_size, facecolors="tab:blue",
            marker=MarkerStyle("v", fillstyle="full"), alpha=blue_dot_alpha,
            linewidths=0, edgecolors="none", zorder=1, rasterized=False,
        )
        ax.scatter(
            positive_transactions["x"].to_numpy(dtype=float),
            positive_transactions["y"].to_numpy(dtype=float),
            s=dot_size, c="tab:orange", marker=".", alpha=dot_alpha,
            linewidths=0, edgecolors="none", zorder=1, rasterized=False,
        )
    else:
        x_edges, y_edges, heatmap = transaction_heatmap(
            transactions, heatmap_grid_size, heatmap_min_count, display_bounds,
        )
        image = ax.pcolormesh(
            x_edges, y_edges, np.ma.masked_invalid(heatmap),
            cmap="Greys", shading="flat", alpha=0.90, rasterized=True,
        )
        cb = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("median transaction log sale price")

    P_plot = np.ma.masked_invalid(P_public)
    if P_plot.count() > 0 and np.nanmin(P_public) < C_public < np.nanmax(P_public):
        ax.contour(
            XX,
            YY,
            P_plot,
            levels=[C_public],
            colors=["black"],
            linewidths=1.5,
            zorder=3,
        )

    if sample_paths is not None and sample_XX is not None and sample_YY is not None:
        path_colors = ["#C00080", "tab:green", "tab:orange", "tab:purple", "tab:brown"]
        n_paths = sample_paths.shape[-1]
        for j in range(n_paths):
            path_grid = np.ma.masked_invalid(sample_paths[:, :, j])
            if path_grid.count() == 0:
                continue
            path_min = float(np.nanmin(sample_paths[:, :, j]))
            path_max = float(np.nanmax(sample_paths[:, :, j]))
            if path_min < sample_level < path_max:
                ax.contour(
                    sample_XX,
                    sample_YY,
                    path_grid,
                    levels=[sample_level],
                    colors=[path_colors[j % len(path_colors)]],
                    linewidths=2.5,
                    linestyles="--",
                    zorder=4,
                )

    legend_handles = [
        Line2D([0], [0], color="black", lw=2., label=r"non-private boundary"),
    ]
    if background == "dots":
        legend_handles.append(
            Line2D(
                [], [], color="tab:orange", marker=".", linestyle="None",
                markersize=6, alpha=dot_alpha,
                label=f"transactions above £442k",
            )
        )
        legend_handles.append(
            Line2D(
                [], [], color="tab:blue", marker="v", linestyle="None",
                markersize=6, alpha=blue_dot_alpha,
                fillstyle="full", markerfacecolor="tab:blue", markeredgecolor="tab:blue",
                label="transactions below £442k",
            )
        )
    if sample_paths is not None and sample_XX is not None and sample_YY is not None:
        legend_handles.append(
            Line2D([0], [0], color="#C00080", lw=2.2, ls="--", label="private 1-path boundary")
        )

    #ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    plot_bounds = plot_region_bounds(coord_type, XX, YY)
    ax.set_xlim(plot_bounds["xmin"], plot_bounds["xmax"])
    ax.set_ylim(plot_bounds["ymin"], plot_bounds["ymax"])
    if coord_type == "bng":
        ax.set_xlabel("British National Grid easting", fontsize=15)
        ax.set_ylabel("British National Grid northing", fontsize=15)
    else:
        ax.set_xlabel("longitude")
        ax.set_ylabel("latitude")
    ax.legend(handles=legend_handles, loc="upper right", fontsize=12,framealpha=1.0)
    ax.grid(alpha=0.18)
    fig.tight_layout()
    fig.savefig(out_figure, dpi=250, bbox_inches="tight")
    print(f"Saved minimal comparison figure to {out_figure}")
    plt.show()



def _get_nested(d: dict, path: list[str]):
    cur = d
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def _first_present(d: dict, paths: list[list[str]], name: str):
    for path in paths:
        val = _get_nested(d, path)
        if val is not None:
            return val
    raise KeyError(
        f"Could not find {name} in hyperparameter JSON. Tried paths: "
        + ", ".join(".".join(p) for p in paths)
    )


def _first_optional(d: dict, paths: list[list[str]], default=None):
    """Return the first non-None value at the supplied nested paths."""
    for path in paths:
        value = _get_nested(d, path)
        if value is not None:
            return value
    return default


def load_hyperparameters_from_summary(path: str | Path) -> dict:
    """
    Read public/private GP hyperparameters and probability thresholds from a
    previous london_transactions_gp_summary.json file.

    Expected keys are those produced by fit_transactions_gp_excursion_london_private_*.py:
      public_best_hyperparameters_by_nll: {ell, r, sigma, epsilon, val_nll}
      public_selected_probability_threshold: {C, ...}
      private_best_hyperparameters_by_nll: {ell, r, sigma, epsilon, val_nll}
      private_selected_probability_threshold: {C, ...}

    Older BCE keys and nested summaries are accepted for existing calibrations.
    """
    with open(path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    if summary.get("data_mode") != "transactions":
        raise ValueError(
            "This script needs transaction-level calibration. First run "
            "fit_transactions_gp_excursion_london_private.py on public 2017 data, "
            "then pass its summary with --hyperparams-json."
        )

    public_hp = _first_present(
        summary,
        [
            ["public_best_hyperparameters_by_nll"],
            ["public", "best_hyperparameters_by_nll"],
            ["public_best_hyperparameters_by_bce"],
            ["public", "best_hyperparameters"],
            ["public", "best_hyperparameters_by_bce"],
        ],
        "public hyperparameters",
    )
    public_C = _first_present(
        summary,
        [
            ["public_selected_probability_threshold", "C"],
            ["public", "population_threshold", "C"],
            ["public", "selected_probability_threshold", "C"],
        ],
        "public probability threshold C",
    )

    private_hp = _first_present(
        summary,
        [
            ["private_best_hyperparameters_by_nll"],
            ["private", "best_hyperparameters_by_nll"],
            ["private_best_hyperparameters_by_bce"],
            ["private", "best_hyperparameters"],
            ["private", "refined_best"],
        ],
        "private hyperparameters",
    )
    private_C = _first_present(
        summary,
        [
            ["private_selected_probability_threshold", "C"],
            ["private", "population_threshold", "C"],
            ["private", "selected_probability_threshold", "C"],
        ],
        "private probability threshold C",
    )

    def hp_to_float_dict(hp, label):
        out = {}
        for key in ["ell", "r", "sigma"]:
            if key not in hp:
                raise KeyError(f"Missing {key!r} in {label} hyperparameters.")
            out[key] = float(hp[key])
        for key in ("epsilon", "val_nll", "val_nll_rounded"):
            if hp.get(key) is not None:
                out[key] = float(hp[key])
        return out

    loaded = {
        "summary_raw": summary,
        "public_hp": hp_to_float_dict(public_hp, "public"),
        "public_C": float(public_C),
        "private_hp": hp_to_float_dict(private_hp, "private"),
        "private_C": float(private_C),
    }

    # Optional experiment settings stored in the previous summary.
    for key in [
        "segment",
        "threshold",
        "gridsize",
        "mincnt",
        "heatmap_grid_size",
        "heatmap_min_count",
        "response_scale_B",
        "response_bound_M_Y",
        "support_radius",
        "support_radius_factor",
        "normalisation_bounds",
        "public_support_coordinates",
        "coordinate_type",
    ]:
        if key in summary:
            loaded[key] = summary[key]

    return loaded


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Recreate the minimal London transaction GP excursion plot using "
            "hyperparameters and probability thresholds read from a previous "
            "london_transactions_gp_summary.json, with no grid search."
        )
    )
    parser.add_argument("--ppd", required=True, help="Path to pp-2018.csv Price Paid Data file.")
    parser.add_argument("--postcode-lookup", required=True, help="Path to ONSPD or Code-Point Open CSV with coordinates.")
    parser.add_argument(
        "--hyperparams-json",
        default="london_transactions_gp_summary_norm.json",
        help="2017 calibration JSON containing selected hyperparameters and C thresholds.",
    )
    parser.add_argument(
        "--segment",
        choices=["existing-leasehold-flats", "all-standard-residential"],
        default=None,
        help="Override segment stored in the JSON. Default: use JSON value or existing-leasehold-flats.",
    )
    parser.add_argument("--threshold", type=float, default=None, help="Override log-price threshold stored in the JSON.")
    parser.add_argument("--background", choices=["dots", "heatmap"], default="dots",
                        help="Display original transactions as grey above-threshold dots and blue below-threshold downward triangles (default), or the median-price heatmap.")
    parser.add_argument("--dot-size", type=float, default=15,
                        help="Marker size in points squared; also applies to blue triangles unless --blue-triangle-size is given; display only.")
    parser.add_argument("--dot-alpha", type=float, default=0.2,
                        help="Dot opacity between 0 and 1; also applies to blue triangles unless --blue-dot-alpha is given; display only.")
    parser.add_argument("--blue-dot-alpha", type=float, default=0.15,
                        help="Separate blue-triangle opacity between 0 and 1; default: use --dot-alpha; display only.")
    parser.add_argument("--blue-triangle-size", type=float, default=5,
                        help="Filled blue-triangle size in points squared; default: use --dot-size; display only.")
    parser.add_argument("--heatmap-grid-size", "--gridsize", dest="gridsize", type=int, default=None, help="Display-only resolution used with --background heatmap.")
    parser.add_argument("--heatmap-min-count", "--mincnt", dest="mincnt", type=int, default=None, help="Display-only minimum sales per pixel used with --background heatmap.")
    parser.add_argument(
        "--response-scale",
        type=float,
        choices=(TRAIN_RESPONSE_BOUND,),
        default=TRAIN_RESPONSE_BOUND,
        help="Training-response clipping amplitude in GP fitting units.",
    )
    parser.add_argument(
        "--delta",
        type=float,
        default=None,
        help=(
            "DP delta. Default: recompute from the complete evaluation dataset as "
            "n_transactions**(-1.1)."
        ),
    )
    parser.add_argument("--epsilon0", "--epsilon-threshold", type=float,
                        help="strict combined-DP epsilon cap (default calibration JSON's epsilon0, when present)")
    parser.add_argument(
        "--L",
        type=int,
        default=None,
        help="Number of composed releases. Default: reuse the source JSON value, or 1.",
    )
    parser.add_argument(
        "--alpha-grid-size",
        type=int,
        default=None,
        help=(
            "Initial beta-grid size for tightened epsilon optimization. Default: "
            "reuse the source JSON optimizer size, or 81. The option name is "
            "retained for compatibility."
        ),
    )
    parser.add_argument("--pred-grid-size", type=int, default=160, help="Resolution of prediction grid for the public boundary.")
    parser.add_argument("--path-grid-size", type=int, default=60, help="Resolution of the path grid used for posterior drawing, smoothing, plotting, and IoU scoring.")
    parser.add_argument("--n-sample-paths", type=int, default=3, help="Number of private posterior sample-path boundaries to overlay.")
    parser.add_argument("--path-seed", type=int, default=123, help="Random seed for private posterior path sampling.")
    parser.add_argument(
        "--n-iou-paths", type=int, default=50,
        help=("Number of independent one-path posterior draws used to report mean IoU "
              "and IoU SD after plot-grid smoothing. Score each transaction inside the "
              "plot rectangle, including repeated locations. Set to 0 to skip scoring. "
              "Separate from the displayed paths and --L."),
    )
    parser.add_argument(
        "--iou-seed", type=int, default=None,
        help="Seed for the separate IoU evaluation draws; default --path-seed + 1000003.",
    )
    parser.add_argument(
        "--smooth-nonprivate-sigma",
        type=float,
        default=0.5,
        help=(
            "Gaussian smoothing bandwidth, in prediction-grid cells (--pred-grid-size), "
            "applied to non-private excursion probabilities before the black C-contour, "
            "boundary CSV export and IoU scoring. Default 0 disables it; independent of --smooth-path-sigma."
        ),
    )
    parser.add_argument(
        "--smooth-path-sigma",
        type=float,
        default=0.75,
        help=(
            "Gaussian smoothing bandwidth, in path-grid cells, applied to posterior "
            "sample paths before plotting zero-contour boundaries and scoring IoU. Use 0 to disable."
        ),
    )
    parser.add_argument("--pred-margin-frac", type=float, default=0.02)
    parser.add_argument(
        "--support-radius",
        type=float,
        default=None,
        help=(
            "With the nearest-point --mask-outside-point-support mode, radius in original coordinate units "
            "used to mask contours to PUBLIC calibration-location support. If omitted, "
            "uses the public JSON radius or estimates it from public calibration locations."
        ),
    )
    parser.add_argument(
        "--support-radius-factor",
        type=float,
        default=None,
        help="Multiplier for automatically estimated support radius. Default: JSON value or 1.35.",
    )
    support_group = parser.add_mutually_exclusive_group()
    support_group.add_argument(
        "--mask-sparse-outer-region",
        action="store_true",
        default=True
    )
    support_group.add_argument(
        "--mask-outside-point-support", "--mask-outside-hex-support", dest="no_mask_outside_point_support",
        action="store_false",
        help="Optionally restrict contours to public calibration location support; default: draw full contours.",
    )
    support_group.add_argument(
        "--no-mask-outside-point-support", "--no-mask-outside-hex-support", dest="no_mask_outside_point_support",
        action="store_true",
        help="Draw full probability/sample-path contours across the public plotting domain (default).",
    )
    parser.set_defaults(no_mask_outside_point_support=True)
    parser.add_argument("--chunk-size", type=int, default=256, help="Prediction and validation batch size; all training records are still used.")
    parser.add_argument("--out-figure", default="london_transactions_gp_minimal_from_json_norm.png")
    parser.add_argument("--out-boundary", default="london_transactions_gp_boundary_from_json_norm.csv")
    parser.add_argument("--out-private-boundary", default="london_transactions_gp_private_boundary_from_json_norm.csv")
    parser.add_argument("--out-transactions", "--out-hexagons", dest="out_transactions", default="london_transactions_gp_transactions_from_json_norm.csv")
    parser.add_argument("--out-summary", default="london_transactions_gp_from_json_summary_norm.json")
    parser.add_argument("--no-show", action="store_true", help="Use a non-interactive backend and do not display the figure.")
    add_response_normalisation_arguments(parser)
    add_gp_computation_arguments(parser)
    args = parser.parse_args()
    if not np.isfinite(args.dot_size) or args.dot_size <= 0:
        parser.error("--dot-size must be finite and positive.")
    if not np.isfinite(args.dot_alpha) or not 0 <= args.dot_alpha <= 1:
        parser.error("--dot-alpha must be between 0 and 1.")
    blue_dot_alpha = args.dot_alpha if args.blue_dot_alpha is None else args.blue_dot_alpha
    if not np.isfinite(blue_dot_alpha) or not 0 <= blue_dot_alpha <= 1:
        parser.error("--blue-dot-alpha must be between 0 and 1.")
    blue_triangle_size = args.dot_size if args.blue_triangle_size is None else args.blue_triangle_size
    if not np.isfinite(blue_triangle_size) or blue_triangle_size <= 0:
        parser.error("--blue-triangle-size must be finite and positive.")
    if not np.isfinite(args.smooth_nonprivate_sigma) or args.smooth_nonprivate_sigma < 0:
        parser.error("--smooth-nonprivate-sigma must be finite and nonnegative.")
    support_mask_enabled = args.mask_sparse_outer_region or not args.no_mask_outside_point_support
    support_mask_mode = (
        "public_outer_density" if args.mask_sparse_outer_region else
        "nearest_public_location" if support_mask_enabled else "none"
    )

    if args.no_show:
        plt.switch_backend("Agg")
    if args.n_sample_paths < 0 or args.chunk_size < 1:
        parser.error("Path count must be nonnegative and chunk size must be positive.")

    if not np.isfinite(args.smooth_path_sigma) or args.smooth_path_sigma < 0:
        raise ValueError("--smooth-path-sigma must be finite and nonnegative.")
    if args.n_iou_paths < 0:
        raise ValueError("--n-iou-paths must be nonnegative.")
    iou_seed = int(args.iou_seed if args.iou_seed is not None else args.path_seed + 1000003)
    if iou_seed < 0:
        raise ValueError("--iou-seed must be nonnegative.")

    loaded = load_hyperparameters_from_summary(args.hyperparams_json)
    summary_raw = loaded["summary_raw"]
    normalisation = response_normalisation_from_args(
        args, saved_settings=summary_raw.get("response_normalisation"),
    )
    source_kernel = _first_optional(summary_raw, [["gp_computation", "kernel"]], default="exp")
    if args.gp_kernel is None:
        if source_kernel not in tuple(GP_KERNELS):
            parser.error(f"Unsupported GP kernel {source_kernel!r} in the calibration JSON.")
        args.gp_kernel = source_kernel
    elif args.gp_kernel != source_kernel:
        print(
            f"Calibration used kernel={source_kernel}. "
            f"Fitting kernel={args.gp_kernel} with the saved hyperparameters."
        )
    configure_gp_computation(args)

    segment = args.segment or loaded.get("segment") or "existing-leasehold-flats"
    threshold = float(args.threshold if args.threshold is not None else loaded.get("threshold", 13.5))
    gridsize = int(args.gridsize if args.gridsize is not None else loaded.get("heatmap_grid_size", loaded.get("gridsize", 100)))
    mincnt = int(args.mincnt if args.mincnt is not None else loaded.get("heatmap_min_count", loaded.get("mincnt", 1)))
    response_scale = args.response_scale
    source_response_scale = loaded.get("response_scale_B")
    support_radius_factor = float(
        args.support_radius_factor
        if args.support_radius_factor is not None
        else loaded.get("support_radius_factor", 1.35)
    )

    # If --support-radius was not supplied, reuse a stored radius if present;
    # otherwise estimate it later from public calibration locations.
    support_radius_arg = args.support_radius
    if support_radius_arg is None and loaded.get("support_radius") is not None:
        support_radius_arg = float(loaded["support_radius"])

    public_hp = loaded["public_hp"]
    private_hp = loaded["private_hp"]
    C_public = float(loaded["public_C"])
    C_private = float(loaded["private_C"])
    source_private_epsilon = private_hp.get("epsilon", None)

    print(f"Loaded hyperparameters from {args.hyperparams_json}")
    print(
        "  public:  "
        f"ell={public_hp['ell']:.6g}, r={public_hp['r']:.6g}, "
        f"sigma={public_hp['sigma']:.6g}, C={C_public:.6g}"
    )
    eps_msg = (
        ""
        if source_private_epsilon is None
        else f", stored epsilon={source_private_epsilon:.6g}"
    )
    print(
        "  private: "
        f"ell={private_hp['ell']:.6g}, r={private_hp['r']:.6g}, "
        f"sigma={private_hp['sigma']:.6g}, C={C_private:.6g}{eps_msg}"
    )
    for branch, settings in (("unconstrained", public_hp), ("constrained", private_hp)):
        if "val_nll" in settings:
            print(f"  2017 validation predictive NLL, {branch} = {settings['val_nll']:.6f}")
    if source_response_scale is not None and float(source_response_scale) != response_scale:
        print(f"Calibration used response scale B={float(source_response_scale):g}. This fit clips at ±{response_scale:g}.")
    print(
        f"Using segment={segment}, threshold={threshold:g}, gridsize={gridsize}, "
        f"mincnt={mincnt}, training clip amplitude={response_scale:g}"
    )

    london = read_ppd_london(args.ppd, segment=segment)
    segment_desc = SEGMENT_DESCRIPTIONS[segment]
    print(f"Selected segment: {segment_desc}")
    print(f"Selected transactions before geocoding: {len(london):,}")
    print(f"Distinct transaction postcodes before geocoding: {london['postcode_key'].nunique():,}")

    lookup, _, _, coord_type = read_postcode_lookup(args.postcode_lookup)
    if args.mask_sparse_outer_region and coord_type != "bng":
        raise ValueError("--mask-sparse-outer-region requires British National Grid coordinates in metres.")
    mapped = join_coordinates(london, lookup)
    print(f"Matched transactions: {len(mapped):,}")
    print(f"Distinct matched postcodes: {mapped['postcode_key'].nunique():,}")

    transactions = make_transaction_dataset(mapped)
    transactions["response"] = transactions["log_price"] - threshold
    transactions["label"] = (transactions["response"] > 0.0).astype(int)
    pos_frac = float(transactions["label"].mean())
    report_exact_gp_size(len(transactions))
    if args.gp_compress_duplicates:
        unique_n = len(np.unique(transactions[["x", "y"]].to_numpy(dtype=float), axis=0))
        print(f"Exact repeated-location reduction enabled: {len(transactions):,} records, {unique_n:,} distinct locations.")
    print(f"Individual training transactions: {len(transactions):,}")
    print(f"Positive transactions above threshold {threshold:g}: {transactions['label'].sum():,} ({pos_frac:.3f})")
    print(f"Median transaction log price: {transactions['log_price'].median():.4f}")

    X_orig = transactions[["x", "y"]].to_numpy(dtype=float)
    if loaded.get("coordinate_type") not in (None, coord_type):
        raise ValueError("Postcode lookup coordinate type differs from public calibration.")
    if "normalisation_bounds" not in loaded:
        raise ValueError("Transaction calibration summary is missing public coordinate bounds.")
    bounds = loaded["normalisation_bounds"]
    X_unclipped, _ = normalise_xy(X_orig, bounds=bounds)
    outside = np.any((X_unclipped < 0.0) | (X_unclipped > 1.0), axis=1)
    X = np.clip(X_unclipped, 0.0, 1.0)
    print(
        f"Using fixed public calibration coordinate bounds; "
        f"{np.count_nonzero(outside):,} transaction locations clipped to that box."
    )
    public_support_coordinates = np.asarray(loaded.get("public_support_coordinates", []), dtype=float)
    if support_mask_enabled and (
        public_support_coordinates.ndim != 2 or public_support_coordinates.shape[1] != 2
        or len(public_support_coordinates) < (1 if args.mask_sparse_outer_region else 2)
        or not np.isfinite(public_support_coordinates).all()
    ):
        raise ValueError("Calibration summary is missing public support coordinates; rerun calibration.")

    y_raw = transactions["response"].to_numpy(dtype=float)
    # Moment budgets are calibrated below for the complete evaluation dataset.
    # The moments and transform are drawn only after that calibration.
    labels = transactions["label"].to_numpy(dtype=int)
    max_abs_raw = float(np.max(np.abs(y_raw)))

    # Recompute privacy from the loaded hyperparameters. In particular, do not
    # trust an epsilon stored by a source JSON that may use an older accountant.
    source_delta = _first_optional(
        summary_raw,
        [
            ["dp_accounting", "delta"],
            ["privacy_accountant", "delta"],
            ["args", "delta"],
            ["delta"],
        ],
    )
    source_L = _first_optional(
        summary_raw,
        [
            ["dp_accounting", "L"],
            ["privacy_accountant", "L"],
            ["args", "L"],
            ["L"],
        ],
        default=1,
    )
    source_optimizer_grid_size = _first_optional(
        summary_raw,
        [
            ["dp_accounting", "optimizer_grid_size"],
            ["dp_accounting", "alpha_grid_size"],
            ["args", "alpha_grid_size"],
        ],
        default=81,
    )
    delta = float(
        args.delta
        if args.delta is not None
        else len(transactions) ** (-1.1)
    )
    release_count = int(args.L if args.L is not None else source_L)
    optimizer_grid_size = int(
        args.alpha_grid_size
        if args.alpha_grid_size is not None
        else source_optimizer_grid_size
    )
    if not (0.0 < delta < 1.0):
        raise ValueError("DP delta must satisfy 0 < delta < 1.")
    if release_count < 1:
        raise ValueError("The DP release count L must be positive.")
    if optimizer_grid_size < 12:
        raise ValueError("--alpha-grid-size must be at least 12.")

    M_Y_DP = TRAIN_RESPONSE_BOUND
    epsilon0 = args.epsilon0 if args.epsilon0 is not None else _first_optional(
        summary_raw, [["dp_accounting", "epsilon0"], ["args", "epsilon0"], ["epsilon0"]],
    )
    normalisation, normalisation_budget_reference = optimise_response_normalisation(
        normalisation, n=len(transactions), ell=private_hp["ell"], r=private_hp["r"],
        sigma=private_hp["sigma"], M_Y=M_Y_DP, L=release_count, delta=delta,
        alpha_grid_size=optimizer_grid_size, kernel=args.gp_kernel,
        epsilon_1=args.norm_epsilon_1, epsilon_2=args.norm_epsilon_2,
        epsilon0=epsilon0,
    )
    # Use fresh private randomness; never reuse the public calibration moments.
    y, response_transform = prepare_gp_responses(y_raw, normalisation)
    print_response_normalisation("Full evaluation dataset", normalisation, response_transform, len(transactions))
    clipped_fraction = float(np.mean(np.abs(response_transform.to_gp_units(y_raw)) > response_scale))
    max_abs_used = float(np.max(np.abs(y)))
    print(f"Training responses clipped at ±{response_scale:g} in fitting units; "
          f"clipped fraction={clipped_fraction:.2%}")
    public_dp_details = dp_epsilon_details_for_params(
        n=len(transactions),
        ell=public_hp["ell"],
        r=public_hp["r"],
        sigma=public_hp["sigma"],
        M_Y=M_Y_DP,
        L=release_count,
        delta=delta,
        alpha_grid_size=optimizer_grid_size, normalisation=normalisation,
    )
    private_dp_details = dp_epsilon_details_for_params(
        n=len(transactions),
        ell=private_hp["ell"],
        r=private_hp["r"],
        sigma=private_hp["sigma"],
        M_Y=M_Y_DP,
        L=release_count,
        delta=delta,
        alpha_grid_size=optimizer_grid_size, normalisation=normalisation,
    )
    private_epsilon = float(private_dp_details["Epsilon"])

    print("DP accounting:")
    print(f"  accountant = {dp_utils.ACCOUNTANT_VERSION}")
    print(f"  model = {DP_MODEL} (unit-diagonal mean refinement)")
    print(f"  domain = [0,1]^2")
    print(f"  kappa(ell) = {DP_KAPPA_FORMULAS[args.gp_kernel]}")
    print(f"  eta = {DP_ETA:g}")
    print(f"  n = {len(transactions):,}, M_Y = {M_Y_DP:g}, L = {release_count}")
    print(f"  delta = {delta:.6g}")
    print(
        "  epsilon public/unconstrained = "
        f"{public_dp_details['Epsilon']:.6f}; sensitivity = "
        f"{public_dp_details['DeltaN']:.6f} "
        f"({public_dp_details['SensitivitySource']})"
    )
    print(
        f"  epsilon private = {private_epsilon:.6f}; sensitivity = "
        f"{private_dp_details['DeltaN']:.6f} "
        f"({private_dp_details['SensitivitySource']})"
    )
    print(f"  sampling-only private epsilon={private_dp_details['SamplingOnlyEpsilon']:.9g}, "
          f"normalisation increase={private_dp_details['EpsilonIncrease']:.9g}")
    if source_private_epsilon is not None:
        print(f"  epsilon stored in source JSON = {source_private_epsilon:.6f}")

    transactions["x_normalised"] = X[:, 0]
    transactions["y_normalised"] = X[:, 1]
    transactions["response_raw"] = y_raw
    transactions["response_scaled"] = y
    transactions["response_used"] = y
    transactions["response_scale_B"] = response_scale
    transactions.to_csv(args.out_transactions, index=False)
    print(f"Saved transaction dataset to {args.out_transactions}")

    # ------------------------------------------------------------------
    # Refit using the hyperparameters read from JSON; no grid search and no
    # validation C-selection are performed here.
    # ------------------------------------------------------------------
    XX, YY, Xgrid_orig = make_prediction_grid(X_orig, args.pred_grid_size, args.pred_margin_frac, bounds=bounds)
    Xgrid, _ = normalise_xy(Xgrid_orig, bounds=bounds)
    plot_bounds = plot_region_bounds(coord_type, XX, YY)
    # Select transactions by their original coordinates, before public-bound clipping.
    iou_in_plot = (
        (X_orig[:, 0] >= plot_bounds["xmin"]) & (X_orig[:, 0] <= plot_bounds["xmax"])
        & (X_orig[:, 1] >= plot_bounds["ymin"]) & (X_orig[:, 1] <= plot_bounds["ymax"])
    )
    X_iou, labels_iou = X[iou_in_plot], labels[iou_in_plot]
    iou_region = {
        "bounds": plot_bounds,
        "bounds_inclusive": True,
        "selection_coordinates": "original_before_public_bound_clipping",
        "n_transactions": int(np.count_nonzero(iou_in_plot)),
        "n_positive_reference": int(np.count_nonzero(labels_iou)),
        "n_transactions_excluded": int(np.count_nonzero(~iou_in_plot)),
    }
    if args.n_iou_paths > 0:
        if len(X_iou) == 0:
            print("No transactions inside the plot rectangle; IoU is undefined and will be skipped.")

    p_public_grid, _, _ = gp_predict_prob(
        X_train=X,
        y_train=y,
        X_test=Xgrid,
        ell=public_hp["ell"],
        r=public_hp["r"],
        sigma=public_hp["sigma"],
        chunk_size=args.chunk_size, response_transform=response_transform,
    )
    # Keep the (optionally smoothed) complete field for IoU. Apply any display
    # support mask only afterwards, so Gaussian filtering never sees mask NaNs.
    P_public_unmasked = p_public_grid.reshape(XX.shape)
    if args.smooth_nonprivate_sigma > 0:
        P_public_unmasked = gaussian_filter(
            np.asarray(P_public_unmasked, dtype=float),
            sigma=float(args.smooth_nonprivate_sigma), mode="nearest",
        )
        print(
            "Smoothed non-private posterior excursion probabilities before contouring and IoU: "
            f"Gaussian sigma={args.smooth_nonprivate_sigma:g} prediction-grid cells"
        )
    else:
        print("Non-private boundary smoothing is disabled (--smooth-nonprivate-sigma=0).")
    P_public = P_public_unmasked

    p_private_grid, _, _ = gp_predict_prob(
        X_train=X,
        y_train=y,
        X_test=Xgrid,
        ell=private_hp["ell"],
        r=private_hp["r"],
        sigma=private_hp["sigma"],
        chunk_size=args.chunk_size, response_transform=response_transform,
    )
    P_private = p_private_grid.reshape(XX.shape)

    support_radius = None
    support_mask = np.ones(Xgrid_orig.shape[0], dtype=bool)
    if support_mask_enabled:
        if args.mask_sparse_outer_region:
            support_radius = OUTER_PUBLIC_SUPPORT_RULE["radius_metres"]
            support_mask = mask_grid_to_public_outer_support(Xgrid_orig, public_support_coordinates)
        else:
            support_radius = estimate_point_support_radius(
                X_points_orig=public_support_coordinates,
                user_radius=support_radius_arg,
                radius_factor=support_radius_factor,
            )
            support_mask = mask_grid_to_point_support(
                X_grid_orig=Xgrid_orig,
                X_points_orig=public_support_coordinates,
                support_radius=support_radius,
            )
        P_public = apply_support_mask_2d(P_public, support_mask)
        P_private = apply_support_mask_2d(P_private, support_mask)
        print(
            f"Masked posterior probability fields ({support_mask_mode}): "
            f"radius={support_radius:.6g}, kept {support_mask.mean():.3f} of prediction-grid points"
        )
    else:
        print("Drawing full GP boundaries across the public plotting domain; no location-support mask.")

    XX_path, YY_path, Xpath_orig = make_prediction_grid(X_orig, args.path_grid_size, args.pred_margin_frac, bounds=bounds)
    Xpath, _ = normalise_xy(Xpath_orig, bounds=bounds)

    private_path_samples = gp_sample_paths(
        X_train=X,
        y_train=y,
        X_test=Xpath,
        ell=private_hp["ell"],
        r=private_hp["r"],
        sigma=private_hp["sigma"],
        n_samples=args.n_sample_paths,
        seed=args.path_seed, response_transform=response_transform,
    ).reshape(XX_path.shape + (args.n_sample_paths,))

    private_sample_path_iou = None
    non_private_boundary_iou = None
    displayed_private_path_iou = None
    if args.n_iou_paths > 0 and len(X_iou) > 0:
        print(
            f"Evaluating {args.n_iou_paths} private posterior sample paths at "
            f"transaction locations inside the plot (plot-grid smoothing sigma="
            f"{args.smooth_path_sigma:g}, threshold zero)...",
            flush=True,
        )
        private_sample_path_iou = evaluate_private_sample_path_iou(
            X_train=X, y_train=y, original_labels=labels_iou, X_locations=X_iou,
            ell=private_hp["ell"], r=private_hp["r"], sigma=private_hp["sigma"],
            n_paths=args.n_iou_paths, seed=iou_seed,
            X_grid=Xpath, grid_shape=XX_path.shape, smooth_sigma=args.smooth_path_sigma,
            response_transform=response_transform,
        )
        private_sample_path_iou["evaluation_region"] = iou_region
        print("Private one-path IoU on individual transactions inside the plot:")
        print(f"  Transactions scored: {private_sample_path_iou['n_transactions']:,}")
        print(f"  Mean IoU: {private_sample_path_iou['iou_mean']:.6f}")
        print(f"  IoU SD:   {private_sample_path_iou['iou_sd']:.6f}")
        print(f"  Number of paths: {args.n_iou_paths}")

    if args.smooth_path_sigma > 0:
        private_path_samples = smooth_path_grids(
            private_path_samples,
            sigma=args.smooth_path_sigma,
        )
        print(
            "Smoothed posterior sample paths before contouring: "
            f"Gaussian sigma={args.smooth_path_sigma:g} path-grid cells"
        )
    else:
        print("Posterior sample paths are not smoothed (--smooth-path-sigma=0).")

    if args.n_iou_paths > 0 and len(X_iou) > 0:
        # Score only transactions in the plot rectangle, before any optional
        # display-support mask. Reuse existing predictions and displayed draws.
        non_private_boundary_iou = evaluate_grid_excursion_iou(
            Xgrid, XX.shape, P_public_unmasked, X_iou, labels_iou,
            cutoff=C_public, inclusive=True,
        )
        non_private_boundary_iou["field"] = "non_private_probability_boundary_shown_in_black"
        non_private_boundary_iou["evaluation_region"] = iou_region
        non_private_boundary_iou.update({
            "plot_smoothing_applied": bool(args.smooth_nonprivate_sigma > 0),
            "smooth_nonprivate_sigma": float(args.smooth_nonprivate_sigma),
            "smoothing_target": "posterior_excursion_probability_grid_before_thresholding",
            "prediction_grid_shape": [int(XX.shape[0]), int(XX.shape[1])],
        })
        print("IoU checks on the same transactions inside the plot:")
        print(
            "  Non-private black boundary IoU: "
            f"{non_private_boundary_iou['iou_per_field'][0]:.6f}"
        )
        if args.n_sample_paths > 0:
            displayed_private_path_iou = evaluate_grid_excursion_iou(
                Xpath, XX_path.shape, private_path_samples, X_iou, labels_iou,
            )
            displayed_private_path_iou.update({
                "path_seed": int(args.path_seed),
                "smooth_path_sigma": float(args.smooth_path_sigma),
                "field": "displayed_private_paths_after_smoothing",
                "evaluation_region": iou_region,
            })
            for j, value in enumerate(displayed_private_path_iou["iou_per_field"], start=1):
                print(f"  Displayed private path {j} IoU: {value:.6f}")
        print("  The black boundary is a fitted estimate, not the reference labels.")

    path_support_mask = np.ones(Xpath_orig.shape[0], dtype=bool)
    if support_mask_enabled:
        assert support_radius is not None
        if args.mask_sparse_outer_region:
            path_support_mask = mask_grid_to_public_outer_support(Xpath_orig, public_support_coordinates)
        else:
            path_support_mask = mask_grid_to_point_support(
                X_grid_orig=Xpath_orig,
                X_points_orig=public_support_coordinates,
                support_radius=support_radius,
            )
        private_path_samples = apply_support_mask_3d(private_path_samples, path_support_mask)

    contour_dfs = extract_contours(XX, YY, P_public, level=C_public)
    if contour_dfs:
        boundary_df = pd.concat(contour_dfs, ignore_index=True)
    else:
        boundary_df = pd.DataFrame(columns=["segment", "x", "y"])
    boundary_df.to_csv(args.out_boundary, index=False)
    print(f"Saved public boundary coordinates to {args.out_boundary}")

    private_contour_dfs = extract_contours(XX, YY, P_private, level=C_private)
    if private_contour_dfs:
        private_boundary_df = pd.concat(private_contour_dfs, ignore_index=True)
    else:
        private_boundary_df = pd.DataFrame(columns=["segment", "x", "y"])
    private_boundary_df.to_csv(args.out_private_boundary, index=False)
    print(f"Saved private boundary coordinates to {args.out_private_boundary}")

    minimal_title = transaction_plot_title(transactions, segment)
    plot_minimal_comparison(
        transactions=transactions,
        XX=XX,
        YY=YY,
        P_public=P_public,
        C_public=C_public,
        threshold=threshold,
        coord_type=coord_type,
        out_figure=args.out_figure,
        title=None,
        sample_XX=XX_path,
        sample_YY=YY_path,
        sample_paths=private_path_samples,
        sample_level=0.0,
        heatmap_grid_size=gridsize,
        heatmap_min_count=mincnt,
        background=args.background,
        dot_size=args.dot_size,
        dot_alpha=args.dot_alpha,
        blue_dot_alpha=blue_dot_alpha,
        blue_triangle_size=blue_triangle_size,
    )

    out_summary = {
        "data_mode": "transactions",
        "gp_computation": gp_computation_metadata(),
        "privacy_record_unit": "one_original_transaction_location_and_response",
        "training_aggregation": "none",
        "n_training_records": int(len(transactions)),
        "plot_background": args.background,
        "plot_bounds": plot_bounds,
        "positive_dot_size": float(args.dot_size),
        "positive_dot_alpha": float(args.dot_alpha),
        "negative_dot_size": float(blue_triangle_size),
        "negative_dot_alpha": float(blue_dot_alpha),
        "dot_reference": "original_transaction_log_price > threshold" if args.background == "dots" else None,
        "negative_dot_reference": "original_transaction_log_price <= threshold" if args.background == "dots" else None,
        "heatmap_statistic": "median_original_transaction_log_price_display_only" if args.background == "heatmap" else None,
        "diagnostic_plot_contains_original_data": True,
        "source_hyperparams_json": str(args.hyperparams_json),
        "source_selection_objective": summary_raw.get("selection_objective"),
        "source_gp_kernel": source_kernel,
        "segment": segment,
        "segment_description": segment_desc,
        "threshold": threshold,
        "gridsize": gridsize,
        "heatmap_grid_size": gridsize,
        "heatmap_min_count": mincnt,
        "mincnt": mincnt,
        "n_transactions_matched": int(len(mapped)),
        "n_transactions": int(len(transactions)),
        "n_positive_transactions": int(transactions["label"].sum()),
        "positive_fraction": pos_frac,
        "coordinate_type": coord_type,
        "normalisation_bounds": bounds,
        "coordinate_bounds_source": "public_calibration_summary",
        "n_transaction_locations_clipped_to_public_bounds": int(np.count_nonzero(outside)),
        "support_mask_source": "public_calibration_coordinates" if support_mask_enabled else None,
        "support_mask_mode": support_mask_mode,
        "contour_extent": "public_outer_density_support" if args.mask_sparse_outer_region else ("public_calibration_location_support" if support_mask_enabled else "full_public_plotting_domain"),
        "response_scale_B": float(response_scale),
        "response_transform": "clip((log_price - threshold - a_private)/s_private, -1, 1)",
        "response_normalisation": None if normalisation is None else asdict(normalisation),
        "private_response_transform": asdict(response_transform),
        "normalisation_budget_reference": normalisation_budget_reference,
        "normalisation_noise_scales": None if normalisation is None else normalisation.accounting(len(transactions)),
        "prediction_units": "original_centered_log_price",
        "max_abs_raw_response": max_abs_raw,
        "max_abs_used_response": max_abs_used,
        "clipped_fraction": clipped_fraction,
        "public_hyperparameters_from_json": public_hp,
        "public_C_from_json": C_public,
        "private_hyperparameters_from_json": private_hp,
        "private_C_from_json": C_private,
        "source_private_epsilon": source_private_epsilon,
        "privacy_accountant": {
            "accountant_version": dp_utils.ACCOUNTANT_VERSION,
            "model": DP_MODEL,
            "eta": DP_ETA,
            "domain": "[0,1]^2",
            "kappa_formula": DP_KAPPA_FORMULAS[args.gp_kernel],
            "covariance_bound": "signed rank-two",
            "sensitivity_bound": "min(coupled, operator, spectral)",
            "unit_diagonal_mean_refinement": True,
            "conversion": "improved RDP-to-DP",
            "delta": delta,
            "epsilon0": epsilon0,
            "M_Y": M_Y_DP,
            "L": release_count,
            "optimizer_grid_size": optimizer_grid_size,
            "epsilon_function": "joint_privacy_details (sampling plus one private moment release)",
            "delta_source": "explicit" if args.delta is not None else "full_evaluation_n^(-1.1)",
            "source_calibration_delta": source_delta,
            "n_for_epsilon": int(len(transactions)),
        },
        "dp_public": public_dp_details,
        "dp_private": private_dp_details,
        "n_sample_paths": int(args.n_sample_paths),
        "pred_grid_size": int(args.pred_grid_size),
        "path_grid_size": int(args.path_grid_size),
        "path_seed": int(args.path_seed),
        "n_iou_paths": int(args.n_iou_paths),
        "iou_seed": iou_seed,
        "private_sample_path_iou": private_sample_path_iou,
        "non_private_boundary_iou": non_private_boundary_iou,
        "displayed_private_path_iou": displayed_private_path_iou,
        "smooth_path_sigma": float(args.smooth_path_sigma),
        "smooth_nonprivate_sigma": float(args.smooth_nonprivate_sigma),
        "iou_support_rule": "transactions_in_plot_rectangle_before_display_only_support_mask",
        "iou_region": iou_region,
        "iou_evaluation_status": "disabled" if args.n_iou_paths == 0 else ("completed" if len(X_iou) > 0 else "no_transactions_in_plot"),
        "mask_outside_point_support": bool(support_mask_enabled),
        "mask_sparse_outer_region": bool(args.mask_sparse_outer_region),
        "public_outer_density_mask": {
            **OUTER_PUBLIC_SUPPORT_RULE,
            "region_rule": "(easting < easting_below AND northing < northing_below) OR (easting < easting_below AND northing > northing_above) OR easting > easting_above",
            "central_region_always_kept": True,
            "outside_selected_regions_always_kept": True,
            "radius_inclusive": True,
            "source": "public_calibration_coordinates",
            "iou_affected": False,
        } if args.mask_sparse_outer_region else None,
        "support_radius": None if support_radius is None else float(support_radius),
        "support_radius_factor": float(support_radius_factor),
        "prediction_grid_kept_fraction": float(support_mask.mean()),
        "path_grid_kept_fraction": float(path_support_mask.mean()),
        "outputs": {
            "minimal_comparison_figure": args.out_figure,
            "public_boundary": args.out_boundary,
            "private_boundary": args.out_private_boundary,
            "transactions": args.out_transactions,
        },
        "source_summary_args": summary_raw.get("args", None),
    }
    with open(args.out_summary, "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)
    print(f"Saved from-json summary to {args.out_summary}")


if __name__ == "__main__":
    main()
