#!/usr/bin/env python3
"""Exact GP excursion maps from individual London property transactions.

Calibrate on public 2017 transactions. Select hyperparameters by mean posterior
predictive NLL and probability cutoffs by validation IoU. Each held-out
transaction counts once, including transactions at the same coordinates.
The two London coarse grids share one candidate pool, with a local refinement
of privacy-feasible anchors. Ties at the best three-decimal NLL are ranked
by increasing epsilon in the unconstrained search and decreasing epsilon
below the budget in the constrained search.

Responses are privately normalised separately for the calibration-training
split and each full-data refit. --centre-only (also --center) subtracts only
the private mean. Full normalisation uses a public SD multiplier C_s=2,
SD floor 0.001, and final denominator ceiling s_max=1 by default.
The GP covariance scale is fixed in original response units by default.
Probabilities, predictive NLL and sample paths restore original centred
log-price units before scoring or thresholding at zero.

Moment budgets minimise the geometric mean of the two Laplace scales
subject to --norm-max-increase=0.5. A public coarse GP reference fixes
these budgets before drawing one common calibration-training transform.
The constrained search uses the combined sampling-and-moments bound,
and also enforces the requested maximum normalisation increase.
Both n and default delta=n**(-1.1) use the complete target release dataset,
never the calibration-training split. --n-for-epsilon can set the full
2018 target count explicitly. Laplace noise always uses the actual number
of responses in the dataset being normalised.

Every matched transaction is a separate GP observation at its postcode-lookup
location. Repeated postcodes/coordinates are retained. No spatial training aggregation,
subsampling, or inducing-point approximation is performed. The optional
--gp-compress-duplicates flag uses an exact repeated-location likelihood
identity. Both GP fits clip their privately transformed training responses
to [-1, 1]. Predictive NLL scores the original centred responses on the
validation split. Excursion labels are 1{log(price_i) > threshold}.

The greyscale background is a rectangular heatmap of median ORIGINAL log sale
prices, computed for DISPLAY ONLY. --heatmap-grid-size/--gridsize and
--heatmap-min-count/--mincnt affect only that display, never the training data.
Original-data figures, transaction CSVs and utility statistics are non-private
research diagnostics. The accountant's n is the number of transaction records.

Coordinates use public calibration bounds. The evaluation script clips each
normalised location to [0,1]^2, retains every transaction, and uses the public
calibration bounds and location support for output grids and support masks.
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
from functools import cache, lru_cache
from dataclasses import asdict, dataclass, replace
from decimal import Decimal, ROUND_DOWN
from collections.abc import Callable
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.linalg import cho_factor, cho_solve, solve_triangular, cholesky as scipy_cholesky
from scipy.special import ndtr
from scipy.optimize import brentq, minimize_scalar
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import binned_statistic_2d

try:
    import dp_utils
except ImportError as exc:
    raise ImportError(
        "Could not import dp_utils.py. Put the updated dp_utils.py beside "
        "this script (or on PYTHONPATH)."
    ) from exc


REQUIRED_DP_ACCOUNTANT_VERSION = "tight-rdp-2026-11-spectral"
DP_MODEL = "generic"
DP_ETA = 0.0
DP_KAPPA_FORMULAS = {"exp": "exp(-sqrt(2)/ell)", "se": "exp(-1/ell^2)"}
TRAIN_RESPONSE_BOUND = 1.0
NLL_TIE_DECIMALS = 3
SELECTION_OBJECTIVE = "mean_validation_posterior_predictive_nll"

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
        "--gp-kernel", choices=tuple(GP_KERNELS), default="exp",
        help="Exponential (exp) or squared-exponential (se) kernel. Default is exp.",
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
        "--gp-compress-duplicates", action="store_true",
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


def laplace_rdp(alpha: float, shift: float | np.ndarray) -> float | np.ndarray:
    """Scalar Laplace RDP for shifts measured in units of the noise scale."""
    order_minus_one = alpha - 1.0
    twice_order_minus_one = 2.0 * alpha - 1.0
    weight = order_minus_one / twice_order_minus_one
    correction = np.log1p(weight * np.expm1(-twice_order_minus_one * shift))
    return shift + correction / order_minus_one


def normalisation_rdp_upper(
    alpha: float,
    mean_shifts: np.ndarray,
    second_moment_shifts: np.ndarray,
    epsilon_2: float,
) -> float:
    """Upper bound the exact joint Laplace maximum over replacement distance."""
    grid_rdp = laplace_rdp(alpha, mean_shifts) + laplace_rdp(alpha, second_moment_shifts)
    # For the joint objective F(d), L''(t) >= 0 and
    # L'(t) <= min(1, alpha*t) give F''(d) >= -8*epsilon_2*min(1, alpha*epsilon_2).
    # If F'' >= -C, its two endpoint values bound each cell maximum up to C*h^2/8.
    intervals = len(mean_shifts) - 1
    padding = epsilon_2 * min(1.0, alpha * epsilon_2) / intervals**2
    return float(np.max(grid_rdp)) + padding


def budget_limit(
    excess: Callable[[float], float], upper: float = 1.0
) -> tuple[float, float]:
    """Bracket the largest budget with nonpositive excess."""
    feasible, infeasible = 0.0, math.inf

    def check(budget: float) -> float:
        nonlocal feasible, infeasible
        residual = excess(budget)
        if residual <= 0.0:
            feasible = max(feasible, budget)
        else:
            infeasible = min(infeasible, budget)
        return residual

    at_zero = check(0.0)
    if at_zero > 0.0:
        raise ValueError("The other budget already exceeds the privacy cap.")
    while check(upper) <= 0.0:
        upper *= 2.0
        if not math.isfinite(upper):
            raise ValueError("Could not bracket a finite budget limit.")
    if at_zero < 0.0:
        brentq(check, 0.0, infeasible, xtol=1e-12, rtol=1e-10)

    # Keep the feasible side of the bracket, including if the excess is flat.
    while infeasible - feasible > max(1e-12, 1e-9 * infeasible):
        check(feasible + (infeasible - feasible) / 2.0)
    return feasible, infeasible


def optimise_budgets(
    combined_epsilon: Callable[[float, float], float],
    sampling_epsilon: float,
    max_increase: float,
    mean_weight: float,
    frontier_points: int,
) -> list[tuple[str, float, float]]:
    def excess(epsilon_1: float, epsilon_2: float) -> float:
        return combined_epsilon(epsilon_1, epsilon_2) - sampling_epsilon - max_increase

    mean_limit, _ = budget_limit(lambda epsilon_1: excess(epsilon_1, 0.0))
    _, second_upper = budget_limit(lambda epsilon_2: excess(0.0, epsilon_2))

    @cache
    def frontier(fraction: float) -> tuple[float, float]:
        epsilon_1 = fraction * mean_limit
        epsilon_2, _ = budget_limit(lambda e: excess(epsilon_1, e), second_upper)
        return epsilon_1, epsilon_2

    def objective(fraction: float) -> float:
        if fraction == 0.0:
            return math.inf
        epsilon_1, epsilon_2 = frontier(fraction)
        if min(epsilon_1, epsilon_2) <= 0.0:
            return math.inf
        # The sensitivity factors in the two noise scales are fixed.
        return -mean_weight * math.log(epsilon_1) - (1.0 - mean_weight) * math.log(epsilon_2)

    fractions = np.linspace(0.0, 1.0, 17).tolist()
    losses = [objective(fraction) for fraction in fractions]
    best_index = min(range(len(fractions)), key=losses.__getitem__)
    best_fraction, best_loss = fractions[best_index], losses[best_index]
    for i in range(1, len(fractions)):
        left, right = i - 1, min(i + 1, len(fractions) - 1)
        if math.isfinite(losses[i]) and losses[i] <= min(losses[left], losses[right]):
            refinement = minimize_scalar(
                objective,
                bounds=(fractions[left], fractions[right]),
                method="bounded",
                options={"xatol": 1e-8},
            )
            if refinement.success and refinement.fun < best_loss:
                best_fraction, best_loss = float(refinement.x), float(refinement.fun)
    if not math.isfinite(best_loss):
        raise ValueError("Could not find positive budgets satisfying the cap.")

    return [
        ("selected", *frontier(best_fraction)),
        *(
            ("frontier", *frontier(i / (frontier_points + 1)))
            for i in range(1, frontier_points + 1)
        ),
    ]


def round_budget_down(budget: float) -> float:
    """Round to nine significant digits while preserving feasibility."""
    exact = Decimal.from_float(budget)
    precision = Decimal(1).scaleb(exact.adjusted() - 8)
    return float(exact.quantize(precision, rounding=ROUND_DOWN))


@dataclass(frozen=True)
class ResponseTransform:
    """One fitted private affine map, shared by every prediction for this dataset."""

    location: float = 0.0
    scale: float = 1.0
    sigma_units: str = "original"
    private_second_moment: float | None = None
    private_variance: float | None = None

    def to_gp_units(self, values):
        return (values - self.location) / self.scale

    def to_response_units(self, values):
        return self.location + self.scale * values

    def fitting_sigma(self, sigma):
        return sigma / self.scale if self.sigma_units == "original" else sigma

    def prediction_sigma(self, sigma):
        return sigma if self.sigma_units == "original" else self.scale * sigma


@dataclass(frozen=True)
class ResponseNormalisation:
    """Public settings and moment budgets, independent of any realised noisy moments."""

    auxiliary_bound: float
    epsilon_1: float = 0.1
    epsilon_2: float | None = 0.1
    scale_floor: float = 0.001
    sd_multiplier: float = 2.0
    scale_max: float = 1.0
    sigma_units: str = "original"
    max_increase: float = 0.5
    mean_weight: float = 0.5

    def __post_init__(self):
        values = (self.auxiliary_bound, self.scale_floor, self.sd_multiplier, self.scale_max, self.max_increase)
        if any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError("Normalisation bounds, floors, scale factors and increase cap must be positive and finite.")
        if any(not math.isfinite(value) or value < 0 for value in (self.epsilon_1, self.epsilon_2) if value is not None):
            raise ValueError("Moment budgets must be finite and nonnegative.")
        if self.sigma_units not in ("original", "normalised") or not 0 < self.mean_weight < 1:
            raise ValueError("Use original or normalised GP scale units and a mean weight in (0, 1).")

    @property
    def centre_only(self):
        return self.epsilon_2 is None

    def sampling_sigma(self, sigma):
        upper = 1.0 if self.centre_only else self.scale_max
        return sigma / upper if self.sigma_units == "original" else sigma

    def accounting(self, n):
        if n < 1 or self.epsilon_1 <= 0 or (self.epsilon_2 is not None and self.epsilon_2 <= 0):
            raise ValueError("Drawing private moments requires positive n and positive moment budgets.")
        return {
            "n": int(n), "epsilon_1": self.epsilon_1, "epsilon_2": self.epsilon_2,
            "mean_laplace_scale": 2 * self.auxiliary_bound / (n * self.epsilon_1),
            "second_moment_laplace_scale": None if self.centre_only else self.auxiliary_bound**2 / (n * self.epsilon_2),
        }


def add_response_normalisation_arguments(parser, *, calibration=False):
    parser.add_argument("--normalise", action=argparse.BooleanOptionalAction, default=None,
                        help="privately center and rescale each training dataset (enabled by default)")
    parser.add_argument("--centre-only", "--center-only", "--center", action="store_true",
                        help="privately center each training dataset without rescaling")
    parser.add_argument("--norm-aux-bound", type=float,
                        help="public auxiliary clipping bound; default public 2017 95th percentile of absolute centred responses")
    parser.add_argument("--norm-scale-floor", type=float, help="public SD floor before multiplying by C_s (default 0.001)")
    parser.add_argument("--norm-scale-factor", "--norm-sd-multiplier", type=float, default=1.0,
                        help="public C_s in min(C_s*sqrt(max(s_min^2, private variance)), s_max)")
    parser.add_argument("--norm-scale-max", "--norm-scale-ceiling", type=float,
                        help="public ceiling on the final denominator (default 1)")
    parser.add_argument("--gp-scale-units", choices=("original", "normalised"),
                        help="units of the selected GP covariance scale (default original)")
    parser.add_argument("--norm-max-increase", "--norm-budget", type=float,
                        help="maximum increase in approximate-DP epsilon due to private moments (default 0.5)")
    parser.add_argument("--norm-mean-weight", type=float,
                        help="weight on log(mean Laplace scale) when optimising both budgets (default 0.5)")
    parser.add_argument("--norm-epsilon-1", type=float, help="hold the mean's Laplace epsilon fixed during budget optimisation")
    parser.add_argument("--norm-epsilon-2", type=float, help="hold the second moment's Laplace epsilon fixed during budget optimisation")
    if calibration:
        parser.add_argument("--n-for-epsilon", "--privacy-n", type=int,
                            help="full target release dataset size, e.g. the full 2018 record count; default all calibration transactions")


def response_normalisation_from_args(args, *, public_responses=None, saved_settings=None):
    if args.normalise is False:
        if args.centre_only:
            raise ValueError("--centre-only cannot be combined with --no-normalise.")
        return None
    saved = saved_settings or {}
    centre_only = args.centre_only or (args.normalise is None and saved.get("epsilon_2", 0.1) is None)
    if centre_only and args.norm_epsilon_2 is not None:
        raise ValueError("--norm-epsilon-2 applies only to normalisation with rescaling.")
    for value in (args.norm_epsilon_1, args.norm_epsilon_2):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError("Explicit --norm-epsilon-1 and --norm-epsilon-2 must be positive and finite.")
    bound = args.norm_aux_bound if args.norm_aux_bound is not None else saved.get("auxiliary_bound")
    if bound is None:
        # Only calibration may use its public responses to set this bound.
        bound = max(0.1, float(np.quantile(np.abs(public_responses), 0.95))) if public_responses is not None else 1.0
    defaults = dict(scale_floor=0.001, sd_multiplier=2.0, scale_max=1.0,
                    sigma_units="original", max_increase=0.5, mean_weight=0.5)
    options = ("scale_floor", "scale_factor", "scale_max", "max_increase", "mean_weight")
    targets = ("scale_floor", "sd_multiplier", "scale_max", "max_increase", "mean_weight")
    resolved = {}
    for option, target in zip(options, targets):
        value = getattr(args, f"norm_{option}")
        resolved[target] = value if value is not None else saved.get(target, defaults[target])
    resolved["sigma_units"] = args.gp_scale_units or saved.get("sigma_units", "original")
    return ResponseNormalisation(
        auxiliary_bound=bound,
        epsilon_1=args.norm_epsilon_1 if args.norm_epsilon_1 is not None else 0.1,
        epsilon_2=None if centre_only else args.norm_epsilon_2 if args.norm_epsilon_2 is not None else 0.1,
        **resolved,
    )


def prepare_gp_responses(y_raw, normalisation=None, rng=None):
    """Draw moments once at the actual fitting n, then clip in fitting units."""
    transform = ResponseTransform()
    if normalisation is not None:
        rng = np.random.default_rng() if rng is None else rng
        calibration = normalisation.accounting(len(y_raw))
        auxiliary = np.clip(y_raw, -normalisation.auxiliary_bound, normalisation.auxiliary_bound)
        mean = float(np.mean(auxiliary) + rng.laplace(scale=calibration["mean_laplace_scale"]))
        second, variance, scale = None, None, 1.0
        if not normalisation.centre_only:
            second = float(np.mean(auxiliary**2) + rng.laplace(scale=calibration["second_moment_laplace_scale"]))
            variance = second - mean**2
            scale = min(normalisation.sd_multiplier * math.sqrt(max(normalisation.scale_floor**2, variance)),
                        normalisation.scale_max)
        transform = ResponseTransform(mean, scale, normalisation.sigma_units, second, variance)
    return np.clip(transform.to_gp_units(y_raw), -TRAIN_RESPONSE_BOUND, TRAIN_RESPONSE_BOUND), transform


def print_response_normalisation(label, normalisation, transform, n):
    if normalisation is None:
        return
    settings = normalisation.accounting(n)
    print(f"{label} private {'centering' if normalisation.centre_only else 'normalisation'}: "
          f"n_moments={n:,}, M_aux={normalisation.auxiliary_bound:.6g}, "
          f"m1_private={transform.location:.6g}, denominator={transform.scale:.6g}")
    if transform.private_second_moment is not None:
        print(f"  m2_private={transform.private_second_moment:.6g}, "
              f"private variance before floor={transform.private_variance:.6g}")
    print(f"  Laplace scale m1={settings['mean_laplace_scale']:.9g}" +
          ("" if normalisation.centre_only else f", m2={settings['second_moment_laplace_scale']:.9g}"), flush=True)


def joint_privacy_details(*, n, ell, r, sigma, M_Y, L, delta, alpha_grid_size,
                          normalisation=None, kernel="exp"):
    sampling_sigma = sigma if normalisation is None else normalisation.sampling_sigma(sigma)
    details = dict(_sampling_dp_epsilon_details_for_params(
        n=n, ell=ell, r=r, sigma=sampling_sigma, M_Y=M_Y, L=L, delta=delta,
        alpha_grid_size=alpha_grid_size, kernel=kernel,
    ))
    baseline = details["Epsilon"]
    details.update(SamplingOnlyEpsilon=baseline, EpsilonIncrease=0.0,
                   SamplingSigmaLowerBound=sampling_sigma, NominalSigma=sigma,
                   SigmaUnits="original" if normalisation is None else normalisation.sigma_units,
                   NormalisationScaleUpperBound=1.0 if normalisation is None or normalisation.centre_only else normalisation.scale_max)
    if normalisation is None or (normalisation.epsilon_1 == 0 and normalisation.epsilon_2 in (None, 0)):
        return details
    tau = details["Tau"]
    if not math.isfinite(baseline) or not math.isfinite(tau) or tau <= 0:
        raise ValueError("The GP parameters need a finite sampling epsilon and positive finite Tau.")
    distances = np.linspace(0.0, 1.0, 4097)
    mean_shifts = normalisation.epsilon_1 * distances
    second_shifts = None if normalisation.centre_only else 4 * normalisation.epsilon_2 * distances * (1 - distances)

    def terms(beta):
        alpha = 1 + beta / tau
        path_rdp = dp_utils.rdp_bound_tight(alpha=alpha, v=details["Vn"], r=r,
                                          sigma=sampling_sigma, sensitivity=details["DeltaN"], eta=DP_ETA,
                                          tau=tau, n=n, kappa=details["Kappa"], model=DP_MODEL, M_Y=M_Y)
        norm_rdp = (float(laplace_rdp(alpha, normalisation.epsilon_1)) if normalisation.centre_only
                    else normalisation_rdp_upper(alpha, mean_shifts, second_shifts, normalisation.epsilon_2))
        return alpha, path_rdp, norm_rdp

    def objective(beta):
        alpha, path_rdp, norm_rdp = terms(beta)
        return dp_utils.improved_rdp_to_dp(alpha=alpha, rdp_epsilon=L * path_rdp + norm_rdp, L=1, delta=delta)

    total, beta = dp_utils._minimize_over_beta(objective, beta_safety=1e-8, grid_size=alpha_grid_size, xatol=1e-9)
    at_sampling_beta = objective(details["OptimalBeta"])
    if at_sampling_beta < total:
        total, beta = at_sampling_beta, details["OptimalBeta"]
    alpha, path_rdp, norm_rdp = terms(beta)
    total = max(baseline, total)
    details.update(SamplingOnlyOptimalAlpha=details["OptimalAlpha"], Epsilon=total,
                   EpsilonIncrease=total - baseline, OptimalAlpha=alpha, OptimalBeta=beta,
                   RDPAtOptimalAlpha=path_rdp, NormalisationRDPAtOptimalAlpha=norm_rdp,
                   ComposedRDPAtOptimalAlpha=L * path_rdp + norm_rdp,
                   NormalisationComposedOnce=True,
                   MomentBudgets={"epsilon_1": normalisation.epsilon_1, "epsilon_2": normalisation.epsilon_2})
    return details


def optimise_response_normalisation(normalisation, *, n, ell, r, sigma, M_Y, L, delta,
                                    alpha_grid_size, kernel, epsilon_1=None, epsilon_2=None,
                                    epsilon0=None):
    """Optimise both Laplace scales under a cap on the composed DP increase."""
    if normalisation is None:
        return None, None
    sampling_args = dict(n=n, ell=ell, r=r, sigma=sigma, M_Y=M_Y, L=L, delta=delta,
                         alpha_grid_size=alpha_grid_size, kernel=kernel)
    zero = replace(normalisation, epsilon_1=0.0, epsilon_2=None if normalisation.centre_only else 0.0)
    baseline = joint_privacy_details(**sampling_args, normalisation=zero)["Epsilon"]

    @cache
    def combined(first, second):
        if first == second == 0:
            return baseline
        trial = replace(normalisation, epsilon_1=first, epsilon_2=None if normalisation.centre_only else second)
        return joint_privacy_details(**sampling_args, normalisation=trial)["Epsilon"]

    cap = normalisation.max_increase
    if epsilon0 is not None:
        if not math.isfinite(epsilon0) or epsilon0 <= 0:
            raise ValueError("The total epsilon threshold must be positive and finite.")
        headroom = math.nextafter(epsilon0, -math.inf) - baseline
        if headroom <= 0:
            raise ValueError("The loaded GP's sampling bound already reaches the total privacy threshold. Recalibrate its hyperparameters.")
        cap = min(cap, headroom)
    first_fixed, second_fixed = epsilon_1 is not None, epsilon_2 is not None
    if normalisation.centre_only:
        if epsilon_1 is None:
            epsilon_1, _ = budget_limit(lambda first: combined(first, 0.0) - baseline - cap)
        epsilon_2 = None
    elif epsilon_1 is None and epsilon_2 is None:
        _, epsilon_1, epsilon_2 = optimise_budgets(combined, baseline, cap, normalisation.mean_weight, 0)[0]
    elif epsilon_1 is None:
        epsilon_1, _ = budget_limit(lambda first: combined(first, epsilon_2) - baseline - cap)
    elif epsilon_2 is None:
        epsilon_2, _ = budget_limit(lambda second: combined(epsilon_1, second) - baseline - cap)
    if not first_fixed:
        epsilon_1 = round_budget_down(epsilon_1)
    if epsilon_2 is not None and not second_fixed:
        epsilon_2 = round_budget_down(epsilon_2)
    resolved = replace(normalisation, epsilon_1=epsilon_1, epsilon_2=epsilon_2)
    details = joint_privacy_details(**sampling_args, normalisation=resolved)
    if details["EpsilonIncrease"] > cap or epsilon_1 <= 0 or (epsilon_2 is not None and epsilon_2 <= 0):
        raise ValueError("The requested moment budgets exceed --norm-max-increase or leave no positive budgets.")
    if epsilon0 is not None and details["Epsilon"] >= epsilon0:
        raise ValueError("The moment budgets would exceed the total epsilon threshold.")
    details["NormalisationIncreaseCapUsed"] = cap
    details["TotalEpsilonThreshold"] = epsilon0
    print(f"Optimised moment budgets at full accounting n={n:,}: "
          f"epsilon_1={epsilon_1:.9g}" + ("" if epsilon_2 is None else f", epsilon_2={epsilon_2:.9g}") +
          f"; sampling epsilon={baseline:.9g}, combined={details['Epsilon']:.9g}, increase={details['EpsilonIncrease']:.9g}",
          flush=True)
    return resolved, details


def calibrate_normalisation_for_search(args, normalisation, candidates, *, n, delta):
    """Choose public moment budgets once, then hold the transform fixed in the search."""
    if normalisation is None:
        return None, None
    reference = None
    zero = replace(normalisation, epsilon_1=0.0, epsilon_2=None if normalisation.centre_only else 0.0)
    for ell, r, sigma in candidates:
        details = joint_privacy_details(n=n, ell=ell, r=r, sigma=sigma, M_Y=TRAIN_RESPONSE_BOUND,
                                        L=args.L, delta=delta, alpha_grid_size=args.alpha_grid_size,
                                        kernel=args.gp_kernel, normalisation=zero)
        if math.isfinite(details["Epsilon"]) and details["Epsilon"] + normalisation.max_increase < args.epsilon0:
            # Prefer a public reference close to the constrained budget boundary.
            if reference is None or details["Epsilon"] > reference[0]:
                reference = (details["Epsilon"], ell, r, sigma)
    if reference is None:
        raise ValueError("No private coarse reference leaves room for normalisation. Expand --private-r-grid or --private-sigma-grid.")
    _, ell, r, sigma = reference
    print(f"Public reference for moment-budget optimisation: ell={ell:g}, r={r:g}, sigma={sigma:g}", flush=True)
    resolved, details = optimise_response_normalisation(
        normalisation, n=n, ell=ell, r=r, sigma=sigma, M_Y=TRAIN_RESPONSE_BOUND,
        L=args.L, delta=delta, alpha_grid_size=args.alpha_grid_size, kernel=args.gp_kernel,
        epsilon_1=args.norm_epsilon_1, epsilon_2=args.norm_epsilon_2,
    )
    return resolved, {"ell": ell, "r": r, "sigma": sigma, "details": details}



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



def mean_predictive_nll(
    y_raw: np.ndarray, mean: np.ndarray, latent_variance: np.ndarray,
    r: float, sigma: float | np.ndarray,
) -> float | np.ndarray:
    """Average pointwise Gaussian NLL over held-out transactions."""
    base_variance = latent_variance + r**2
    mean_log_variance = np.mean(np.log(base_variance))
    mean_scaled_error = np.mean(np.square(y_raw - mean) / base_variance)
    return np.log(sigma) + 0.5 * (
        math.log(2.0 * math.pi) + mean_log_variance + mean_scaled_error / np.square(sigma)
    )


def iou_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.astype(bool)
    y_pred = y_pred.astype(bool)
    inter = np.logical_and(y_true, y_pred).sum()
    union = np.logical_or(y_true, y_pred).sum()
    if union == 0:
        return 1.0
    return float(inter / union)


def parse_grid(s: str) -> list[float]:
    vals = [float(v.strip()) for v in s.split(",") if v.strip()]
    if not vals or any(not math.isfinite(v) or v <= 0 for v in vals):
        raise ValueError("GP grids must contain finite positive values.")
    return sorted(set(vals))



# ---------------------------------------------------------------------
# DP-constrained hyperparameter search helpers
# ---------------------------------------------------------------------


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


def dp_epsilon_for_params(n, ell, r, sigma, M_Y, L, delta, alpha_grid_size,
                          *, normalisation=None):
    return dp_epsilon_details_for_params(n, ell, r, sigma, M_Y, L, delta,
                                         alpha_grid_size, normalisation=normalisation)["Epsilon"]


@lru_cache(maxsize=None)
def _sampling_dp_epsilon_details_for_params(
    n: int,
    ell: float,
    r: float,
    sigma: float,
    M_Y: float,
    L: int,
    delta: float,
    alpha_grid_size: int,
    *, kernel: str | None = None,
) -> dict:
    """Return epsilon and details for the unit-diagonal bounded-response bound."""
    kernel = _GP_CONFIG["kernel"] if kernel is None else kernel
    kappa = kernel_unit_square_kappa(ell, kernel)
    coupled, operator, spectral, sensitivity = _generic_sensitivity_components_cached(
        int(n), float(r), kappa, float(M_Y)
    )
    sensitivity_bounds = {"coupled": coupled, "operator": operator, "spectral": spectral}
    source = min(sensitivity_bounds, key=sensitivity_bounds.__getitem__)
    details = dict(
        dp_utils.epsilon_for_delta(
            n=int(n),
            r=float(r),
            kappa=kappa,
            sigma=float(sigma),
            M_Y=float(M_Y),
            L=int(L),
            delta=float(delta),
            model=DP_MODEL,
            eta=DP_ETA,
            sensitivity_override=sensitivity,
            grid_size=int(alpha_grid_size),
            return_details=True,
        )
    )
    details.update(
        {
            "AccountantVersion": dp_utils.ACCOUNTANT_VERSION,
            "UnitDiagonalMeanRefinement": True,
            "Domain": "[0,1]^2",
            "Kernel": kernel,
            "Kappa": kappa,
            "KappaFormula": DP_KAPPA_FORMULAS[kernel],
            "SensitivitySource": source,
            "SensitivityCoupled": coupled,
            "SensitivityOperator": operator,
            "SensitivitySpectral": spectral,
        }
    )
    return details


def dp_epsilon_details_for_params(n, ell, r, sigma, M_Y, L, delta, alpha_grid_size,
                                  *, normalisation=None):
    return joint_privacy_details(n=n, ell=ell, r=r, sigma=sigma, M_Y=M_Y, L=L,
                                 delta=delta, alpha_grid_size=alpha_grid_size,
                                 normalisation=normalisation, kernel=_GP_CONFIG["kernel"])


def make_candidate_grid(ell_grid, r_grid, sigma_grid) -> list[tuple[float, float, float]]:
    return [
        (float(ell), float(r), float(sigma))
        for ell in ell_grid
        for r in r_grid
        for sigma in sigma_grid
    ]


def make_refined_candidates_from_rows(
    rows: list[dict],
    ell_bounds=(0.02, 0.2),
    r_bounds=(0.2, 8.0),
    sigma_bounds=(0.02, 0.8),
    factors=(0.6, 0.75, 0.85, 0.925, 1.0, 1.075, 1.15, 1.25, 1.4),
    decimals: int = 8,
) -> list[tuple[float, float, float]]:
    """Multiplicative local refinement around the top coarse private candidates."""
    candidates = set()
    for row in rows:
        ell_vals = np.clip(np.array(factors) * float(row["ell"]), *ell_bounds)
        r_vals = np.clip(np.array(factors) * float(row["r"]), *r_bounds)
        sigma_vals = np.clip(np.array(factors) * float(row["sigma"]), *sigma_bounds)

        ell_vals = np.unique(np.round(ell_vals, decimals))
        r_vals = np.unique(np.round(r_vals, decimals))
        sigma_vals = np.unique(np.round(sigma_vals, decimals))

        for ell in ell_vals:
            for r in r_vals:
                for sigma in sigma_vals:
                    candidates.add((float(ell), float(r), float(sigma)))
    return sorted(candidates)


def rank_nll_candidates(
    results: pd.DataFrame, epsilon0: Optional[float] = None, max_norm_increase: Optional[float] = None,
) -> pd.DataFrame:
    """Order the three-decimal NLL groups, then apply the branch's epsilon rule."""
    valid = results.loc[np.isfinite(results["val_nll"])]
    if epsilon0 is not None:
        valid = valid.loc[np.isfinite(valid["epsilon"]) & (valid["epsilon"] < epsilon0)]
        if max_norm_increase is not None:
            valid = valid.loc[valid["epsilon_normalisation_increase"] <= max_norm_increase]
    return valid.sort_values(
        ["val_nll_rounded", "epsilon", "val_nll", "ell", "r", "sigma"],
        ascending=[True, epsilon0 is None, True, True, True, True],
    ).reset_index(drop=True)


def best_nll_group(ranked: pd.DataFrame, top_k: int) -> pd.DataFrame:
    """Take the first top_k entries from the best rounded-NLL group."""
    if ranked.empty:
        return ranked
    return ranked.loc[ranked["val_nll_rounded"] == ranked.iloc[0]["val_nll_rounded"]].head(top_k)


def evaluate_candidates_nll_on_split(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val_raw: np.ndarray,
    labels_val: np.ndarray,
    candidates: list[tuple[float, float, float]],
    chunk_size: int,
    n_for_epsilon: int,
    M_Y: float,
    L: int,
    delta: float,
    alpha_grid_size: int,
    epsilon0: Optional[float] = None,
    label: str = "coarse",
    response_transform: ResponseTransform | None = None,
    normalisation: ResponseNormalisation | None = None,
) -> pd.DataFrame:
    """Fit clipped training responses and score original validation responses."""
    grouped: dict[tuple[float, float], list[float]] = {}
    for ell, r, sigma in sorted(set(candidates)):
        grouped.setdefault((ell, r), []).append(sigma)

    print(
        f"[{label}] {len(grouped)} (ell, r) groups, "
        f"{sum(map(len, grouped.values()))} distinct candidates.", flush=True,
    )
    transform = response_transform or ResponseTransform()
    rows = []
    for counter, ((ell, r), sigmas) in enumerate(grouped.items(), start=1):
        eligible = []
        for sigma in sigmas:
            privacy = dp_epsilon_details_for_params(
                n=n_for_epsilon, ell=ell, r=r, sigma=sigma, M_Y=M_Y, L=L,
                delta=delta, alpha_grid_size=alpha_grid_size, normalisation=normalisation,
            )
            epsilon = privacy["Epsilon"]
            within_increase = normalisation is None or privacy["EpsilonIncrease"] <= normalisation.max_increase
            if epsilon0 is None or (math.isfinite(epsilon) and epsilon < epsilon0 and within_increase):
                eligible.append((sigma, epsilon, privacy["SamplingOnlyEpsilon"], privacy["EpsilonIncrease"]))

        progress = f"[{label} {counter}/{len(grouped)}] ell={ell:.4g}, r={r:.4g}"
        print(f"{progress}: scoring {len(eligible)}/{len(sigmas)} sigma values.", flush=True)
        if not eligible:
            continue

        try:
            mu_va, var_va = gp_predict_moments(
                X_train, y_train, X_val, ell, r, chunk_size=chunk_size,
            )
        except (MemoryError, NotImplementedError):
            raise
        except Exception as exc:
            if isinstance(exc, RuntimeError) and any(
                s in str(exc).lower() for s in ["out of memory", "not implemented", "invalid buffer", "mps backend"]
            ):
                raise
            print(f"{progress}: GP fit failed: {exc}", flush=True)
            continue

        mu_va = transform.to_response_units(mu_va)
        scales = np.array([row[0] for row in eligible])
        nlls = mean_predictive_nll(y_val_raw, mu_va, var_va, r, transform.prediction_sigma(scales))
        iou_at_half = iou_score(labels_val, mu_va >= 0.0)
        scored_nlls = []
        for (sigma, epsilon, sampling_epsilon, increase), nll in zip(eligible, nlls):
            if np.isfinite(nll):
                val_nll = float(nll)
                rows.append({
                    "ell": ell,
                    "r": r,
                    "sigma": sigma,
                    "epsilon": epsilon,
                    "epsilon_sampling_only": sampling_epsilon,
                    "epsilon_normalisation_increase": increase,
                    "val_nll": val_nll,
                    "val_nll_rounded": float(f"{val_nll:.{NLL_TIE_DECIMALS}f}"),
                    "val_iou_at_0p5": iou_at_half,
                    "stage": label,
                })
                scored_nlls.append(val_nll)
        if scored_nlls:
            print(f"{progress}: group minimum validation NLL={min(scored_nlls):.6f}.", flush=True)

    return pd.DataFrame(rows, columns=[
        "ell", "r", "sigma", "epsilon", "epsilon_sampling_only", "epsilon_normalisation_increase",
        "val_nll", "val_nll_rounded", "val_iou_at_0p5", "stage",
    ])


def validation_split(n: int, val_frac: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_val = max(1, int(round(val_frac * n)))
    n_val = min(n_val, n - 1)
    val_idx = np.sort(idx[:n_val])
    train_idx = np.sort(idx[n_val:])
    return train_idx, val_idx


def choose_C_by_validation_iou(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val_raw: np.ndarray,
    labels_val: np.ndarray,
    ell: float,
    r: float,
    sigma: float,
    C_grid: np.ndarray,
    chunk_size: int = 256,
    response_transform: ResponseTransform | None = None,
) -> Tuple[float, float, pd.DataFrame]:
    p_va, mu_va, var_va = gp_predict_prob(
        X_train, y_train, X_val, ell, r, sigma, chunk_size=chunk_size, response_transform=response_transform,
    )
    transform = response_transform or ResponseTransform()
    val_nll = float(mean_predictive_nll(y_val_raw, mu_va, var_va, r, transform.prediction_sigma(sigma)))
    rows = []
    for C in C_grid:
        pred = p_va >= C
        rows.append({
            "C": float(C),
            "val_iou": iou_score(labels_val, pred),
            "val_nll_fixed_hyperparams": val_nll,
            "pred_positive_fraction": float(pred.mean()),
        })
    df = pd.DataFrame(rows).sort_values(["val_iou", "C"], ascending=[False, True]).reset_index(drop=True)
    return float(df.loc[0, "C"]), float(df.loc[0, "val_iou"]), df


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
) -> None:
    """
    Minimal paper-style plot:
      - greyscale display-only heatmap of original transaction log prices;
      - the non-private posterior-probability excursion boundary p_D(x)=C;
      - optional single posterior sample-path boundaries f_D^{(j)}(x)=0.

    The posterior probability field itself is not plotted.
    """
    fig, ax = plt.subplots(figsize=(8.4, 8.0))

    display_bounds = {
        "xmin": float(XX.min()), "xmax": float(XX.max()),
        "ymin": float(YY.min()), "ymax": float(YY.max()),
    }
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
            linewidths=2.4,
        )

    if sample_paths is not None and sample_XX is not None and sample_YY is not None:
        path_colors = ["tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]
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
                )

    legend_handles = [
        Line2D([0], [0], color="black", lw=2.4, label=r"non-private boundary"),
    ]
    if sample_paths is not None and sample_XX is not None and sample_YY is not None:
        legend_handles.append(
            Line2D([0], [0], color="tab:orange", lw=2.5, ls="--", label="private 1-path boundaries")
        )

    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    if coord_type == "bng":
        ax.set_xlabel("British National Grid easting", fontsize=15)
        ax.set_ylabel("British National Grid northing", fontsize=15)
    else:
        ax.set_xlabel("longitude")
        ax.set_ylabel("latitude")
    ax.legend(handles=legend_handles, loc="best", fontsize=15)
    ax.grid(alpha=0.18)
    fig.tight_layout()
    fig.savefig(out_figure, dpi=250, bbox_inches="tight")
    print(f"Saved minimal comparison figure to {out_figure}")
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit a 2D GP to individual transaction log sale prices and release an excursion boundary."
    )
    parser.add_argument("--ppd", required=True, help="Path to PUBLIC calibration Price Paid Data, e.g. pp-2017.csv.")
    parser.add_argument("--postcode-lookup", required=True, help="Path to ONSPD or Code-Point Open CSV with coordinates.")
    parser.add_argument(
        "--segment",
        choices=["existing-leasehold-flats", "all-standard-residential"],
        default="existing-leasehold-flats",
    )
    parser.add_argument("--threshold", type=float, default=13.5, help="Excursion threshold for individual log sale prices.")
    parser.add_argument("--heatmap-grid-size", "--gridsize", dest="gridsize", type=int, default=100, help="Display-only rectangular heatmap resolution along each axis; never changes GP training records.")
    parser.add_argument("--heatmap-min-count", "--mincnt", dest="mincnt", type=int, default=1, help="Minimum sales per display pixel; never filters GP training records.")
    parser.add_argument("--val-frac", type=float, default=0.5, help="Fraction of transactions used for validation.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--ell-grid",
        #default="0.001,0.005,0.01,0.05,1",
        default="0.03,0.05,0.08,0.12,0.18,0.27",
        help="Comma-separated lengthscale grid in normalised-coordinate units.",
    )
    parser.add_argument(
        "--r-grid",
        default="0.40,0.5,0.60,0.7,0.90",
        #default="0.5,0.7,0.90,1,1.25,1.5,2",
        help="Comma-separated ridge/noise-ratio grid.",
    )
    parser.add_argument(
        "--sigma-grid",
        #default="0.50,0.75,1.,1.25,1.5, 2.",
        default="0.27,0.40,0.60,0.90,1.",
        help="Comma-separated posterior-scale grid used in p_D(x).",
    )
    parser.add_argument("--epsilon0", type=float, default=10.0, help="Private search constraint: keep only triples with epsilon < epsilon0.")
    parser.add_argument("--delta", type=float, default=None, help="DP delta. Default n_for_epsilon**(-1.1) for the complete target release dataset, never the training split.")
    parser.add_argument(
        "--response-scale",
        type=float,
        choices=(TRAIN_RESPONSE_BOUND,),
        default=TRAIN_RESPONSE_BOUND,
        help="Training-response clipping amplitude in GP fitting units.",
    )
    parser.add_argument(
        "--M-Y",
        type=float,
        default=1.0,
        help="Compatibility option. DP accounting uses the training clip bound of 1.",
    )
    parser.add_argument("--L", type=int, default=1, help="Number of released posterior draws/sets in the DP accounting.")
    parser.add_argument(
        "--alpha-grid-size",
        type=int,
        default=81,
        help=(
            "Initial beta-grid size used by the tightened epsilon optimizer "
            "(option name retained for command-line compatibility)."
        ),
    )
    parser.add_argument(
        "--private-ell-grid",
        default="0.04,0.05,0.10,0.14,0.18,0.24",
        help="Comma-separated private coarse lengthscale grid.",
    )
    parser.add_argument(
        "--private-r-grid",
        default="5.0,5.2,5.5,5.7,6.0,6.2,6.5,7.0",
        help="Comma-separated private coarse ridge/noise-ratio grid.",
    )
    parser.add_argument(
        "--private-sigma-grid",
        default="0.01,0.05,0.08,0.12,0.18,0.27,0.5",
        help="Comma-separated private coarse posterior-scale grid.",
    )
    parser.add_argument("--private-top-k", type=int, default=3, help="Maximum refinement anchors in the best rounded-NLL group below the epsilon budget.")
    parser.add_argument("--out-private-gridsearch", default="london_transactions_gp_private_gridsearch_norm.csv")
    parser.add_argument("--out-private-coarse-gridsearch", default="london_transactions_gp_private_coarse_gridsearch_norm.csv")
    parser.add_argument("--out-private-C-search", default="london_transactions_gp_private_C_search_norm.csv")
    parser.add_argument("--out-private-boundary", default="london_transactions_gp_private_boundary_norm.csv")
    parser.add_argument("--out-private-figure", default="london_transactions_gp_private_excursion_norm.png")
    parser.add_argument("--C-grid-size", type=int, default=181, help="Number of C values in [0.05,0.95] for IoU validation.")
    parser.add_argument("--pred-grid-size", type=int, default=160, help="Resolution of prediction grid for the released boundary.")
    parser.add_argument("--path-grid-size", type=int, default=60, help="Resolution of the grid used for posterior path sampling and path-boundary contours.")
    parser.add_argument("--n-sample-paths", type=int, default=3, help="Number of single posterior sample-path boundaries to overlay in each plot.")
    parser.add_argument("--path-seed", type=int, default=123, help="Random seed for posterior path sampling.")
    parser.add_argument("--pred-margin-frac", type=float, default=0.02)
    parser.add_argument(
        "--support-radius",
        type=float,
        default=None,
        help=(
            "Radius in original coordinate units used to mask posterior fields/path "
            "contours to the observed transaction support. If omitted, it is estimated "
            "from distinct public calibration locations."
        ),
    )
    parser.add_argument(
        "--support-radius-factor",
        type=float,
        default=1.35,
        help="Multiplier for the automatically estimated support radius.",
    )
    parser.add_argument(
        "--no-mask-outside-point-support", "--no-mask-outside-hex-support", dest="no_mask_outside_point_support",
        action="store_true",
        help="Disable masking of posterior fields/path contours outside observed transaction support.",
    )
    parser.add_argument("--chunk-size", type=int, default=256, help="Prediction and validation batch size; all training records are still used.")
    parser.add_argument("--out-figure", default="london_transactions_gp_minimal_comparison_norm.png")
    parser.add_argument("--out-boundary", default="london_transactions_gp_boundary_norm.csv")
    parser.add_argument("--out-transactions", "--out-hexagons", dest="out_transactions", default="london_transactions_gp_transactions_norm.csv")
    parser.add_argument("--out-gridsearch", default="london_transactions_gp_gridsearch_norm.csv")
    parser.add_argument("--out-C-search", default="london_transactions_gp_C_search_norm.csv")
    parser.add_argument("--out-summary", default="london_transactions_gp_summary_norm.json")
    parser.add_argument("--no-show", action="store_true", help="Use a non-interactive backend and do not display the figure.")
    parser.add_argument(
        "--skip-calibration-plots", action="store_true",
        help="Save calibrated settings/CSVs without expensive full-data 2017 refits and figures. The 2018 script still fits every transaction.",
    )
    add_response_normalisation_arguments(parser, calibration=True)
    add_gp_computation_arguments(parser)
    args = parser.parse_args()
    configure_gp_computation(args)

    if args.no_show:
        plt.switch_backend("Agg")
    if args.n_sample_paths < 0 or args.chunk_size < 1:
        parser.error("Path count must be nonnegative and chunk size must be positive.")
    if not np.isfinite(args.threshold) or not np.isfinite(args.val_frac):
        parser.error("--threshold and --val-frac must be finite.")
    if not np.isfinite(args.epsilon0) or args.epsilon0 <= 0:
        parser.error("--epsilon0 must be finite and positive.")
    if args.L < 1 or args.alpha_grid_size < 12 or args.private_top_k < 1:
        parser.error("Require --L >= 1, --alpha-grid-size >= 12 and --private-top-k >= 1.")

    ell_grid = parse_grid(args.ell_grid)
    r_grid = parse_grid(args.r_grid)
    sigma_grid = parse_grid(args.sigma_grid)

    london = read_ppd_london(args.ppd, segment=args.segment)
    segment_desc = SEGMENT_DESCRIPTIONS[args.segment]
    print(f"Selected segment: {segment_desc}")
    print(f"Selected transactions before geocoding: {len(london):,}")
    print(f"Distinct transaction postcodes before geocoding: {london['postcode_key'].nunique():,}")

    lookup, _, _, coord_type = read_postcode_lookup(args.postcode_lookup)
    mapped = join_coordinates(london, lookup)
    print(f"Matched transactions: {len(mapped):,}")
    print(f"Distinct matched postcodes: {mapped['postcode_key'].nunique():,}")

    transactions = make_transaction_dataset(mapped)
    transactions["response"] = transactions["log_price"] - args.threshold
    transactions["label"] = (transactions["response"] > 0.0).astype(int)
    pos_frac = float(transactions["label"].mean())
    report_exact_gp_size(len(transactions))
    if args.gp_compress_duplicates:
        unique_n = len(np.unique(transactions[["x", "y"]].to_numpy(dtype=float), axis=0))
        print(f"Exact repeated-location reduction enabled: {len(transactions):,} records, {unique_n:,} distinct locations.")
    print(f"Individual training transactions: {len(transactions):,}")
    print(f"Positive transactions above threshold {args.threshold:g}: {transactions['label'].sum():,} ({pos_frac:.3f})")
    print(f"Median transaction log price: {transactions['log_price'].median():.4f}")
    X_orig = transactions[["x", "y"]].to_numpy(dtype=float)
    X, bounds = normalise_xy(X_orig)
    public_support_coordinates = np.unique(X_orig, axis=0)

    y_raw = transactions["response"].to_numpy(dtype=float)
    labels = transactions["label"].to_numpy(dtype=int)

    # Hold out the original centred responses before forming any training inputs.
    n_transactions = len(transactions)
    if n_transactions < 2:
        raise ValueError("At least two matched transactions are required for calibration.")
    train_idx, val_idx = validation_split(n_transactions, args.val_frac, args.seed)
    B = args.response_scale
    M_Y_DP = TRAIN_RESPONSE_BOUND
    y_train_raw = y_raw[train_idx]
    n_for_epsilon = n_transactions if args.n_for_epsilon is None else args.n_for_epsilon
    if n_for_epsilon < 2:
        raise ValueError("--n-for-epsilon must be the full target release count, at least 2.")
    delta = args.delta if args.delta is not None else n_for_epsilon ** (-1.1)
    if not math.isfinite(delta) or not 0 < delta < 1:
        raise ValueError("--delta must lie in (0, 1).")
    private_ell_grid = parse_grid(args.private_ell_grid)
    private_r_grid = parse_grid(args.private_r_grid)
    private_sigma_grid = parse_grid(args.private_sigma_grid)
    normalisation = response_normalisation_from_args(args, public_responses=y_train_raw)
    normalisation, normalisation_budget_reference = calibrate_normalisation_for_search(
        args, normalisation, make_candidate_grid(private_ell_grid, private_r_grid, private_sigma_grid),
        n=n_for_epsilon, delta=delta,
    )
    norm_rng = np.random.default_rng(np.random.SeedSequence(args.seed, spawn_key=(8,)))
    y_train, response_transform = prepare_gp_responses(y_train_raw, normalisation, norm_rng)
    print_response_normalisation("Calibration training", normalisation, response_transform, len(train_idx))
    split = dict(
        X_train=X[train_idx],
        y_train=y_train,
        X_val=X[val_idx],
        y_val_raw=y_raw[val_idx],
        labels_val=labels[val_idx],
        chunk_size=args.chunk_size,
        response_transform=response_transform,
    )
    max_abs_raw = float(np.max(np.abs(y_raw)))
    max_abs_used = float(np.max(np.abs(y_train)))
    clipped_fraction = float(np.mean(np.abs(response_transform.to_gp_units(y_train_raw)) > B))
    print(
        f"Validation split: {len(train_idx):,} training transactions, "
        f"{len(val_idx):,} validation transactions. Training clipped at ±{B:g} in fitting units, "
        f"clipped fraction {clipped_fraction:.3f}. Validation uses raw centred responses.",
        flush=True,
    )
    if args.M_Y != M_Y_DP:
        print(f"Using M_Y={M_Y_DP:g}, the bound for the clipped training responses.")

    used_for_calibration = y_raw.copy()
    used_for_calibration[train_idx] = y_train
    transactions["x_normalised"] = X[:, 0]
    transactions["y_normalised"] = X[:, 1]
    transactions["response_raw"] = y_raw
    transactions["response_scaled"] = used_for_calibration
    transactions["response_used"] = used_for_calibration
    transactions["response_scale_B"] = B
    transactions["calibration_split"] = "validation"
    transactions.loc[train_idx, "calibration_split"] = "training"
    transactions.to_csv(args.out_transactions, index=False)
    print(f"Saved transaction dataset to {args.out_transactions}")

    # Use the same accountant settings for both epsilon tie rules.
    # delta and the full release accounting count were resolved before normalisation.
    if not (0.0 < delta < 1.0):
        raise ValueError("--delta must satisfy 0 < delta < 1.")
    print("Combined sampling + normalisation DP accounting for the full target dataset:")
    print(f"  accountant = {dp_utils.ACCOUNTANT_VERSION}")
    print(f"  model = {DP_MODEL} (unit-diagonal mean refinement)")
    print(f"  domain = [0,1]^2, kappa(ell) = {DP_KAPPA_FORMULAS[args.gp_kernel]}")
    print(f"  eta = {DP_ETA:g}, n = {n_for_epsilon:,} (full release), M_Y = {M_Y_DP:g}, L = {args.L}")
    print(f"  delta = {delta:.6g}, epsilon0 = {args.epsilon0:.6g}", flush=True)
    accounting = dict(
        n_for_epsilon=n_for_epsilon, M_Y=M_Y_DP, L=args.L, delta=delta, normalisation=normalisation,
        alpha_grid_size=args.alpha_grid_size,
    )

    private_ell_grid = parse_grid(args.private_ell_grid)
    private_r_grid = parse_grid(args.private_r_grid)
    private_sigma_grid = parse_grid(args.private_sigma_grid)
    coarse_candidates = set(make_candidate_grid(ell_grid, r_grid, sigma_grid))
    coarse_candidates.update(make_candidate_grid(private_ell_grid, private_r_grid, private_sigma_grid))
    coarse = evaluate_candidates_nll_on_split(
        candidates=sorted(coarse_candidates), label="coarse", **split, **accounting,
    )
    private_coarse_results = rank_nll_candidates(coarse, args.epsilon0, None if normalisation is None else normalisation.max_increase)
    if private_coarse_results.empty:
        raise RuntimeError(
            f"No coarse candidate with finite NLL and epsilon<{args.epsilon0:g}. "
            "Expand the ridge or posterior-scale grid for this budget."
        )
    anchors = best_nll_group(private_coarse_results, args.private_top_k)
    refined_candidates = make_refined_candidates_from_rows(
        anchors.to_dict(orient="records"),
        r_bounds=(min(0.25, min(private_r_grid) * 0.75), max(8.0, max(private_r_grid) * 1.25)),
    )
    refined = evaluate_candidates_nll_on_split(
        candidates=sorted(set(refined_candidates) - coarse_candidates),
        epsilon0=args.epsilon0, label=f"private refinement (epsilon<{args.epsilon0:g})",
        **split, **accounting,
    )

    searched = pd.concat([coarse, refined], ignore_index=True) if not refined.empty else coarse
    grid_results = rank_nll_candidates(searched)
    private_results = rank_nll_candidates(searched, args.epsilon0, None if normalisation is None else normalisation.max_increase)
    public_shortlist = best_nll_group(grid_results, 3)
    private_shortlist = best_nll_group(private_results, 3)
    best = public_shortlist.iloc[0].to_dict()
    private_best = private_shortlist.iloc[0].to_dict()
    for title, shortlist in (
        ("Unconstrained", public_shortlist),
        (f"Constrained (epsilon<{args.epsilon0:g})", private_shortlist),
    ):
        print(f"\n{title} shortlist at the best NLL rounded to {NLL_TIE_DECIMALS} decimals")
        columns = ["ell", "r", "sigma", "val_nll", "val_nll_rounded", "epsilon"]
        print(shortlist[columns].to_string(index=False, formatters={"epsilon": lambda value: repr(float(value))}))
        print("Selected the first row.", flush=True)

    grid_results.to_csv(args.out_gridsearch, index=False)
    private_coarse_results.to_csv(args.out_private_coarse_gridsearch, index=False)
    private_results.to_csv(args.out_private_gridsearch, index=False)
    print(f"Saved unconstrained grid-search table to {args.out_gridsearch}")
    print(f"Saved private coarse grid-search table to {args.out_private_coarse_gridsearch}")
    print(f"Saved privacy-feasible coarse and refined candidates to {args.out_private_gridsearch}")

    private_dp_details = dp_epsilon_details_for_params(
        n=n_for_epsilon, ell=private_best["ell"], r=private_best["r"], sigma=private_best["sigma"],
        M_Y=M_Y_DP, L=args.L, delta=delta, alpha_grid_size=args.alpha_grid_size, normalisation=normalisation,
    )
    print(f"Selected sampling-only epsilon={private_dp_details['SamplingOnlyEpsilon']:.9g}, "
          f"combined epsilon={private_dp_details['Epsilon']:.9g}, "
          f"normalisation increase={private_dp_details['EpsilonIncrease']:.9g}")
    print(
        f"Private sensitivity = {private_dp_details['DeltaN']:.6g} "
        f"({private_dp_details['SensitivitySource']}), "
        f"optimal alpha = {private_dp_details['OptimalAlpha']:.6g}"
    )

    C_grid = np.linspace(0.05, 0.95, args.C_grid_size)
    C_best, C_iou, C_results = choose_C_by_validation_iou(
        ell=best["ell"], r=best["r"], sigma=best["sigma"], C_grid=C_grid, **split,
    )
    C_private, C_private_iou, C_private_results = choose_C_by_validation_iou(
        ell=private_best["ell"], r=private_best["r"], sigma=private_best["sigma"], C_grid=C_grid, **split,
    )
    C_results.to_csv(args.out_C_search, index=False)
    C_private_results.to_csv(args.out_private_C_search, index=False)
    print(f"Saved public C-search table to {args.out_C_search}")
    print(f"Saved private C-search table to {args.out_private_C_search}")
    print(f"Selected public C by validation IoU: C={C_best:.4f}, val_iou={C_iou:.4f}")
    print(f"Selected private C by validation IoU: C={C_private:.4f}, val_iou={C_private_iou:.4f}")

    # ------------------------------------------------------------------
    # Refit on all transactions and evaluate both public and private posterior
    # probabilities on a regular grid. Both probability boundaries are
    # diagnostics; DP accounting concerns the posterior sample-path release.
    # ------------------------------------------------------------------
    support_radius = None
    support_mask = path_support_mask = None
    if args.skip_calibration_plots:
        if not args.no_mask_outside_point_support:
            support_radius = estimate_point_support_radius(
                X_points_orig=public_support_coordinates, user_radius=args.support_radius,
                radius_factor=args.support_radius_factor,
            )
        print("Skipping calibration figures and full-data 2017 refits; saving transaction-calibrated settings.", flush=True)
    else:
        y_refit, refit_transform = prepare_gp_responses(y_raw, normalisation, norm_rng)
        print_response_normalisation("Full calibration refit", normalisation, refit_transform, n_transactions)
        XX, YY, Xgrid_orig = make_prediction_grid(X_orig, args.pred_grid_size, args.pred_margin_frac, bounds=bounds)
        Xgrid, _ = normalise_xy(Xgrid_orig, bounds=bounds)

        p_grid, mu_grid, var_grid = gp_predict_prob(
            X_train=X,
            y_train=y_refit,
            X_test=Xgrid,
            ell=best["ell"],
            r=best["r"],
            sigma=best["sigma"],
            chunk_size=args.chunk_size, response_transform=refit_transform,
        )
        P = p_grid.reshape(XX.shape)

        p_private_grid, mu_private_grid, var_private_grid = gp_predict_prob(
            X_train=X,
            y_train=y_refit,
            X_test=Xgrid,
            ell=private_best["ell"],
            r=private_best["r"],
            sigma=private_best["sigma"],
            chunk_size=args.chunk_size, response_transform=refit_transform,
        )
        P_private = p_private_grid.reshape(XX.shape)

        support_radius = None
        support_mask = np.ones(Xgrid_orig.shape[0], dtype=bool)
        if not args.no_mask_outside_point_support:
            support_radius = estimate_point_support_radius(
                X_points_orig=X_orig,
                user_radius=args.support_radius,
                radius_factor=args.support_radius_factor,
            )
            support_mask = mask_grid_to_point_support(
                X_grid_orig=Xgrid_orig,
                X_points_orig=X_orig,
                support_radius=support_radius,
            )
            P = apply_support_mask_2d(P, support_mask)
            P_private = apply_support_mask_2d(P_private, support_mask)
            print(
                "Masked posterior probability fields outside observed transaction support: "
                f"radius={support_radius:.6g}, kept {support_mask.mean():.3f} of prediction-grid points"
            )

        XX_path, YY_path, Xpath_orig = make_prediction_grid(X_orig, args.path_grid_size, args.pred_margin_frac, bounds=bounds)
        Xpath, _ = normalise_xy(Xpath_orig, bounds=bounds)

        private_path_samples = gp_sample_paths(
            X_train=X,
            y_train=y_refit,
            X_test=Xpath,
            ell=private_best["ell"],
            r=private_best["r"],
            sigma=private_best["sigma"],
            n_samples=args.n_sample_paths,
            seed=args.path_seed, response_transform=refit_transform,
        ).reshape(XX_path.shape + (args.n_sample_paths,))

        path_support_mask = np.ones(Xpath_orig.shape[0], dtype=bool)
        if not args.no_mask_outside_point_support:
            assert support_radius is not None
            path_support_mask = mask_grid_to_point_support(
                X_grid_orig=Xpath_orig,
                X_points_orig=X_orig,
                support_radius=support_radius,
            )
            private_path_samples = apply_support_mask_3d(private_path_samples, path_support_mask)
            print(
                "Masked posterior sample paths outside observed transaction support: "
                f"kept {path_support_mask.mean():.3f} of path-grid points"
            )

        contour_dfs = extract_contours(XX, YY, P, level=C_best)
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
        if private_boundary_df.empty:
            print("Warning: no private contour segment found at the selected C level. Try a different C grid or prediction grid.")

        minimal_title = transaction_plot_title(transactions, args.segment)
        plot_minimal_comparison(
            transactions=transactions,
            XX=XX,
            YY=YY,
            P_public=P,
            C_public=C_best,
            threshold=args.threshold,
            coord_type=coord_type,
            out_figure=args.out_figure,
            title=minimal_title,
            sample_XX=XX_path,
            sample_YY=YY_path,
            sample_paths=private_path_samples,
            sample_level=0.0,
            heatmap_grid_size=args.gridsize,
            heatmap_min_count=args.mincnt,
        )

    summary = {
        "data_mode": "transactions",
        "selection_objective": SELECTION_OBJECTIVE,
        "predictive_nll_target": "unclipped_centered_log_price",
        "predictive_variance": "prediction_sigma(sigma)^2 * (k_D(x,x) + r^2), in original response units",
        "nll_tie_decimals": NLL_TIE_DECIMALS,
        "selection_protocol": (
            "Rank rounded validation NLL first. Within a tie, prefer lower epsilon "
            "for the unconstrained branch. For the constrained branch, filter to "
            "epsilon strictly below the threshold and prefer higher epsilon within a tie."
        ),
        "gp_computation": gp_computation_metadata(),
        "calibration_plots_skipped": bool(args.skip_calibration_plots),
        "privacy_record_unit": "one_original_transaction_location_and_response",
        "training_aggregation": "none",
        "n_training_records": int(len(transactions)),
        "heatmap_statistic": "median_original_transaction_log_price_display_only",
        "diagnostic_plot_contains_original_data": True,
        "segment": args.segment,
        "segment_description": segment_desc,
        "threshold": args.threshold,
        "gridsize": args.gridsize,
        "heatmap_grid_size": args.gridsize,
        "heatmap_min_count": args.mincnt,
        "mincnt": args.mincnt,
        "n_transactions_matched": int(len(mapped)),
        "n_transactions": int(len(transactions)),
        "n_positive_transactions": int(transactions["label"].sum()),
        "positive_fraction": pos_frac,
        "coordinate_type": coord_type,
        "normalisation_bounds": bounds,
        "coordinate_bounds_source": "public_calibration_transactions",
        "public_support_coordinates": public_support_coordinates.tolist(),
        "response_scale_B": float(B),
        "response_bound_M_Y": float(M_Y_DP),
        "max_abs_raw_response": max_abs_raw,
        "max_abs_used_response": max_abs_used,
        "response_transform": "clip((log_price - threshold - a_private)/s_private, -1, 1)",
        "response_normalisation": None if normalisation is None else asdict(normalisation),
        "response_normalisation_budget_reference": normalisation_budget_reference,
        "calibration_response_transform": asdict(response_transform),
        "calibration_training_normalisation": None if normalisation is None else normalisation.accounting(len(train_idx)),
        "full_calibration_response_transform": None if args.skip_calibration_plots else asdict(refit_transform),
        "prediction_units": "original_centered_log_price",
        "public_response_transform": "clip((log_price - threshold - a_private)/s_private, -1, 1)",
        "response_clipped": True,
        "clipped_fraction": clipped_fraction,
        "validation_fraction": args.val_frac,
        "n_calibration_training_transactions": int(len(train_idx)),
        "n_validation_transactions": int(len(val_idx)),
        "seed": args.seed,
        "n_sample_paths": int(args.n_sample_paths),
        "path_grid_size": int(args.path_grid_size),
        "path_seed": int(args.path_seed),
        "mask_outside_point_support": not args.no_mask_outside_point_support,
        "support_radius": None if support_radius is None else float(support_radius),
        "support_radius_factor": float(args.support_radius_factor),
        "prediction_grid_kept_fraction": None if support_mask is None else float(support_mask.mean()),
        "path_grid_kept_fraction": None if path_support_mask is None else float(path_support_mask.mean()),
        "dp_accounting": {
            "accountant_version": dp_utils.ACCOUNTANT_VERSION,
            "model": DP_MODEL,
            "eta": DP_ETA,
            "domain": "[0,1]^2",
            "kappa_formula": DP_KAPPA_FORMULAS[args.gp_kernel],
            "covariance_bound": "signed rank-two",
            "sensitivity_bound": "min(coupled, operator, spectral)",
            "unit_diagonal_mean_refinement": True,
            "conversion": "improved RDP-to-DP",
            "epsilon0": float(args.epsilon0),
            "delta": float(delta),
            "M_Y": float(M_Y_DP),
            "L": int(args.L),
            "optimizer_grid_size": int(args.alpha_grid_size),
            "epsilon_function": "joint_privacy_details (sampling plus one private moment release)",
            "normalisation_included_in_search": normalisation is not None,
            "max_normalisation_increase": None if normalisation is None else normalisation.max_increase,
            "n_source": "full_calibration_dataset" if args.n_for_epsilon is None else "explicit_full_target_dataset",
            "n_for_epsilon": int(n_for_epsilon),
            "selected_private_details": private_dp_details,
        },
        "public_best_hyperparameters_by_nll": best,
        "public_nll_shortlist": public_shortlist.to_dict(orient="records"),
        "public_selected_probability_threshold": {
            "C": float(C_best),
            "val_iou": float(C_iou),
        },
        "private_best_hyperparameters_by_nll": private_best,
        "private_nll_shortlist": private_shortlist.to_dict(orient="records"),
        "private_selected_probability_threshold": {
            "C": float(C_private),
            "val_iou": float(C_private_iou),
        },
        "outputs": {
            "minimal_comparison_figure": None if args.skip_calibration_plots else args.out_figure,
            "public_boundary": None if args.skip_calibration_plots else args.out_boundary,
            "private_figure": None if args.skip_calibration_plots else args.out_private_figure,
            "private_boundary": None if args.skip_calibration_plots else args.out_private_boundary,
            "transactions": args.out_transactions,
            "public_gridsearch": args.out_gridsearch,
            "public_C_search": args.out_C_search,
            "private_coarse_gridsearch": args.out_private_coarse_gridsearch,
            "private_gridsearch": args.out_private_gridsearch,
            "private_C_search": args.out_private_C_search,
        },
    }
    with open(args.out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary to {args.out_summary}")


if __name__ == "__main__":
    main()
