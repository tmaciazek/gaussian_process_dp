#!/usr/bin/env python3
r"""Central-DP spatial-sum baseline using ORIGINAL individual London transactions.

Use either the per-sale CSV exported by the transaction GP experiment, or load
PPD/NSPL directly with the SAME London/leasehold filters as the GP scripts.
No private hexagon medians are used. Repeated postcodes and locations remain
separate records; each sale contributes its own clipped centred log price.

A fixed PUBLIC grid receives
    S[j] = sum(clip(log(price_i)-t,-B,B)/B for model_location_i in cell j).
The 2017 public summary supplies the domain, t and B. As in the transaction GP,
model locations are clipped to this public box; no matched transaction is
omitted for being outside it. Original coordinates remain private.

Replacing ONE transaction's location AND response changes this sum vector by
L1 distance at most 2. Independent Laplace(0,2/epsilon) noise is added to EVERY
public cell, including empty cells. The raw and Gaussian-smoothed excursion
maps are thresholded at zero and use the SAME noisy vector: together they
remain pure epsilon-DP. No true occupancy mask or counts are released.

IoU is a SEPARATE NON-PRIVATE diagnostic at every transaction's model location
against its ORIGINAL label 1{log(price_i)>t}, not a cell mean, cell median,
majority label, or hexagon label. Repeated locations are scored once PER SALE.
This matches the transaction GP's record-weighted evaluation domain. Unobserved
areas do not receive reference labels. IoU is not an area-overlap score.

The PNG/PDF, released grid CSV and mechanism summary contain DP outputs or
public settings. Evaluation counts and IoUs are saved only in the separate
*_evaluation.json file. --no-evaluate skips those diagnostics. There is ONE
noise array; no Monte Carlo repetitions are performed. --seed is for a
reproducible benchmark; omit it for fresh private randomness.

Example (GP-exported individual transactions):
    python plot_london_dp_transaction_sums.py \
        --transactions london_transactions_gp_transactions_from_json.csv \
        --public-summary london_transactions_gp_summary.json \
        --epsilon 9 --grid-size 200 --smooth-sigma 1 --seed 23 \
        --out-figure london_dp_transaction_sums.pdf --no-show

Direct loading instead:
    python plot_london_dp_transaction_sums.py \
        --ppd pp-2018.csv --postcode-lookup NSPL.csv \
        --public-summary london_transactions_gp_summary.json \
        --epsilon 9 --grid-size 200 --smooth-sigma 1 --no-show
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter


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


def public_grid(bounds: dict, grid_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Construct output edges from PUBLIC settings only."""
    if grid_size < 1:
        raise ValueError("--grid-size must be positive")
    numbers = [float(bounds[key]) for key in ("xmin", "xmax", "ymin", "ymax")]
    if not all(math.isfinite(value) for value in numbers):
        raise ValueError("Public bounds must be finite")
    xmin, xmax, ymin, ymax = numbers
    if xmax <= xmin or ymax <= ymin:
        raise ValueError("Public bounds must have positive width and height")
    return np.linspace(xmin, xmax, grid_size + 1), np.linspace(ymin, ymax, grid_size + 1)


def transaction_log_prices(frame: pd.DataFrame) -> np.ndarray:
    """Original per-sale log prices, never a previously aggregated response."""
    if "log_price" in frame:
        values = pd.to_numeric(frame["log_price"], errors="raise").to_numpy(dtype=float)
    elif "price" in frame:
        prices = pd.to_numeric(frame["price"], errors="raise").to_numpy(dtype=float)
        if not np.all(np.isfinite(prices)) or np.any(prices <= 0):
            raise ValueError("Individual sale prices must be positive and finite.")
        values = np.log(prices)
    else:
        raise ValueError(
            "Input must contain individual log_price or price, plus x,y. "
            "Use the transaction GP export, not the old hexagon/median_log_price CSV."
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("Individual transaction log prices must be finite.")
    return values


def clipped_responses(frame: pd.DataFrame, threshold: float, response_scale: float) -> np.ndarray:
    if not math.isfinite(threshold) or not math.isfinite(response_scale) or response_scale <= 0:
        raise ValueError("Threshold must be finite and response scale B must be finite and positive.")
    return np.clip(transaction_log_prices(frame) - threshold, -response_scale, response_scale) / response_scale


def model_locations(xy: np.ndarray, bounds: dict) -> tuple[np.ndarray, np.ndarray]:
    """Same public-bound coordinate clipping as the transaction GP, in map units."""
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.all(np.isfinite(xy)):
        raise ValueError("Expected finite original x,y coordinates for each transaction.")
    lower = np.array([bounds["xmin"], bounds["ymin"]], dtype=float)
    upper = np.array([bounds["xmax"], bounds["ymax"]], dtype=float)
    clipped = np.clip(xy, lower, upper)
    changed = np.any(clipped != xy, axis=1)
    return clipped, changed


def response_sums(xy: np.ndarray, responses: np.ndarray,
                  x_edges: np.ndarray, y_edges: np.ndarray) -> np.ndarray:
    """A weighted histogram of PRIVATE input locations; no occupancy output."""
    xy = np.asarray(xy, dtype=float)
    responses = np.asarray(responses, dtype=float)
    if xy.shape != (len(responses), 2):
        raise ValueError("Expected one 2D input location per response")
    if not np.all(np.isfinite(xy)) or not np.all(np.isfinite(responses)):
        raise ValueError("Input locations and responses must be finite")
    if np.any(np.abs(responses) > 1.0):
        raise ValueError("Responses entering the histogram must lie in [-1,1]")
    # Return (northing rows, easting columns), matching pcolormesh and CSV order.
    sums, _, _ = np.histogram2d(xy[:, 1], xy[:, 0], bins=(y_edges, x_edges), weights=responses)
    return sums


def noisy_maps(sums: np.ndarray, epsilon: float, smooth_sigma: float,
               rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("--epsilon must be finite and positive")
    if not math.isfinite(smooth_sigma) or smooth_sigma < 0:
        raise ValueError("--smooth-sigma must be finite and nonnegative")
    # One noise array for the WHOLE output grid, including its empty cells.
    noisy = sums + rng.laplace(0.0, 2.0 / epsilon, size=sums.shape)
    smoothed = (gaussian_filter(noisy, sigma=smooth_sigma, mode="reflect")
                if smooth_sigma > 0 else noisy.copy())
    return noisy, smoothed


def predictions_at_locations(values: np.ndarray, xy: np.ndarray,
                           x_edges: np.ndarray, y_edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Look up the plotted cell labels at transaction model locations; outside means false.

    Match numpy.histogram2d: internal edges belong to the bin on their right,
    and the final bin includes its rightmost boundary.
    """
    values = np.asarray(values)
    xy = np.asarray(xy, dtype=float)
    if values.shape != (len(y_edges)-1, len(x_edges)-1):
        raise ValueError("Map shape does not match its output-grid edges")
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.all(np.isfinite(xy)):
        raise ValueError("Evaluation locations must be finite 2D coordinates")
    inside = ((xy[:, 0] >= x_edges[0]) & (xy[:, 0] <= x_edges[-1])
              & (xy[:, 1] >= y_edges[0]) & (xy[:, 1] <= y_edges[-1]))
    columns = np.searchsorted(x_edges, xy[:, 0], side="right") - 1
    rows = np.searchsorted(y_edges, xy[:, 1], side="right") - 1
    columns = np.minimum(columns, len(x_edges)-2)
    rows = np.minimum(rows, len(y_edges)-2)
    prediction = np.zeros(len(xy), dtype=bool)
    prediction[inside] = values[rows[inside], columns[inside]] > 0
    return prediction, inside


def discrete_iou(truth: np.ndarray, prediction: np.ndarray) -> dict:
    """Discrete set IoU; two empty positive sets have IoU 1 by convention."""
    truth = np.asarray(truth, dtype=bool)
    prediction = np.asarray(prediction, dtype=bool)
    if truth.ndim != 1 or truth.shape != prediction.shape:
        raise ValueError("IoU needs matching one-dimensional truth and prediction arrays")
    intersection = int(np.count_nonzero(truth & prediction))
    union = int(np.count_nonzero(truth | prediction))
    return {"iou": intersection/union if union else 1.0,
            "intersection": intersection, "union": union,
            "n_positive_original": int(np.count_nonzero(truth)),
            "n_positive_prediction": int(np.count_nonzero(prediction))}


def evaluate_original_transactions(
    raw_xy: np.ndarray, truth: np.ndarray,
    noisy: np.ndarray, smoothed: np.ndarray,
    x_edges: np.ndarray, y_edges: np.ndarray, bounds: dict,
) -> dict:
    """Score each original sale independently, including repeated postcodes."""
    xy, clipped = model_locations(raw_xy, bounds)
    raw_prediction, inside = predictions_at_locations(noisy, xy, x_edges, y_edges)
    smooth_prediction, _ = predictions_at_locations(smoothed, xy, x_edges, y_edges)
    return {
        "diagnostic_only_not_dp": True,
        "evaluation_unit": "individual_transactions_at_public_bound_model_locations",
        "reference": "original_transaction_log_price > threshold",
        "prediction_rule": "piecewise_constant_output_cell_value_strictly_greater_than_zero",
        "coordinate_handling": "clip_each_location_to_public_domain_as_in_transaction_gp",
        "duplicate_location_handling": "one_score_per_original_transaction",
        "empty_union_iou_convention": 1.0,
        "n_original_transactions": int(len(xy)),
        "n_transactions_in_output_domain_after_clipping": int(np.count_nonzero(inside)),
        "n_transaction_locations_clipped_to_public_bounds": int(np.count_nonzero(clipped)),
        "noisy_sum_map": discrete_iou(truth, raw_prediction),
        "smoothed_noisy_sum_map": discrete_iou(truth, smooth_prediction),
    }


def plot_maps(x_edges: np.ndarray, y_edges: np.ndarray, noisy: np.ndarray,
              smoothed: np.ndarray, epsilon: float, smooth_sigma: float,
              output: Path, coordinate_type: str = "bng") -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)
    cmap = ListedColormap(["#e0e4e8", "#bd432c"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5], 2)
    for ax, values, title in zip(axes, (noisy, smoothed),
                                 ("Noisy response sums", "Smoothed noisy response sums")):
        ax.pcolormesh(x_edges, y_edges, (values > 0).astype(int),
                      cmap=cmap, norm=norm, shading="flat", rasterized=True)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlim(x_edges[0], x_edges[-1])
        ax.set_ylim(y_edges[0], y_edges[-1])
        ax.set_xlabel("British National Grid easting / x" if coordinate_type == "bng" else "longitude")
        ax.ticklabel_format(style="plain", useOffset=False)
    axes[0].set_ylabel("British National Grid northing / y" if coordinate_type == "bng" else "latitude")
    axes[1].legend(handles=[Patch(facecolor="#bd432c", label="Positive"),
                            Patch(facecolor="#e0e4e8", label="Non-positive")], loc="best")
    fig.suptitle(f"London DP transaction sums | epsilon={epsilon:g} | "
                 f"smoothing sigma={smooth_sigma:g} output cells")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=250, bbox_inches="tight")
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        "--transactions", default=None,
        help="One row PER SALE with x,y and log_price or price. Default: london_transactions_gp_transactions_from_json.csv.",
    )
    inputs.add_argument("--ppd", default=None, help="Alternatively read original PPD, e.g. pp-2018.csv.")
    parser.add_argument("--postcode-lookup", default=None, help="NSPL/ONSPD CSV; required with --ppd.")
    parser.add_argument("--segment", choices=list(SEGMENT_DESCRIPTIONS), default=None,
                        help="PPD filter: defaults to the public summary's segment, or existing-leasehold-flats.")
    parser.add_argument("--public-summary", default="london_transactions_gp_summary.json",
                        help="PUBLIC 2017 calibration JSON supplying bounds, threshold and B.")
    parser.add_argument("--bounds", type=float, nargs=4, metavar=("XMIN", "XMAX", "YMIN", "YMAX"),
                        help="Optional fixed PUBLIC bounds overriding the summary; never estimated from private inputs.")
    parser.add_argument("--epsilon", type=float, default=9.0)
    parser.add_argument("--grid-size", type=int, default=40, help="Number of public output cells along each axis.")
    parser.add_argument("--smooth-sigma", type=float, default=1.0,
                        help="Public smoothing width in output-grid cells; 0 disables smoothing.")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--response-scale", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None,
                        help="Optional reproducible benchmark seed; omit for fresh private randomness.")
    parser.add_argument("--out-figure", default="london_dp_transaction_sums.png",
                        help="Comparison figure; a .pdf filename produces PDF.")
    parser.add_argument("--out-csv", default="london_dp_transaction_sums.csv")
    parser.add_argument("--out-summary", default="london_dp_transaction_sums_summary.json")
    parser.add_argument("--out-evaluation", default=None,
                        help="Separate NON-PRIVATE IoU JSON; defaults beside the summary as *_evaluation.json.")
    parser.add_argument("--no-evaluate", action="store_true", help="Skip diagnostics that use original transaction labels.")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    if args.no_show:
        plt.switch_backend("Agg")
    if args.ppd and not args.postcode_lookup:
        parser.error("--postcode-lookup is required with --ppd.")
    if args.postcode_lookup and not args.ppd:
        parser.error("Use --postcode-lookup together with --ppd; exported transaction CSVs already contain coordinates.")
    if args.segment and not args.ppd:
        parser.error("--segment applies to direct --ppd loading; transaction CSVs must already contain the selected sales.")

    public = {}
    summary_path = Path(args.public_summary)
    if summary_path.is_file():
        with summary_path.open(encoding="utf-8") as stream:
            public = json.load(stream)
    elif args.bounds is None:
        parser.error("Supply the PUBLIC 2017 --public-summary JSON or fixed --bounds.")
    if args.bounds is not None:
        bounds = dict(zip(("xmin", "xmax", "ymin", "ymax"), args.bounds))
    elif "normalisation_bounds" in public:
        bounds = public["normalisation_bounds"]
    else:
        parser.error("Public summary needs normalisation_bounds; alternatively supply --bounds.")
    threshold = float(args.threshold if args.threshold is not None else public.get("threshold", 13.0))
    scale_B = float(args.response_scale if args.response_scale is not None else public.get("response_scale_B", 1.0))
    coordinate_type = public.get("coordinate_type", "bng")

    output_csv, output_summary = Path(args.out_csv), Path(args.out_summary)
    output_figure = Path(args.out_figure)
    evaluation_path = (Path(args.out_evaluation) if args.out_evaluation else
                       output_summary.with_name(output_summary.stem.removesuffix("_summary") + "_evaluation.json"))
    paths = [output_csv, output_summary, output_figure]
    if not args.no_evaluate:
        paths.append(evaluation_path)
    if len({path.resolve() for path in paths}) != len(paths):
        parser.error("Choose separate paths for the figure, released CSV, mechanism summary and non-private evaluation.")

    try:
        x_edges, y_edges = public_grid(bounds, args.grid_size)
        if args.ppd:
            segment = args.segment or public.get("segment", "existing-leasehold-flats")
            selected = read_ppd_london(args.ppd, segment)
            lookup, _, _, lookup_type = read_postcode_lookup(args.postcode_lookup)
            if public.get("coordinate_type") not in (None, lookup_type):
                raise ValueError("Postcode lookup coordinate type differs from the public calibration bounds.")
            coordinate_type = lookup_type
            frame = join_coordinates(selected, lookup)
            input_mode = "original_ppd_transactions"
        else:
            csv_path = args.transactions or "london_transactions_gp_transactions_from_json.csv"
            frame = pd.read_csv(csv_path)
            input_mode = "individual_transaction_csv"
        if not {"x", "y"}.issubset(frame.columns):
            raise ValueError("Transaction CSV must contain original x and y coordinates.")
        if frame.empty:
            raise ValueError("No individual transactions are available.")
        original_log_prices = transaction_log_prices(frame)
        responses = clipped_responses(frame, threshold, scale_B)
        raw_xy = frame[["x", "y"]].to_numpy(dtype=float)
        xy, _ = model_locations(raw_xy, bounds)
        sums = response_sums(xy, responses, x_edges, y_edges)
        noisy, smoothed = noisy_maps(sums, args.epsilon, args.smooth_sigma, np.random.default_rng(args.seed))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))

    x_centres = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centres = 0.5 * (y_edges[:-1] + y_edges[1:])
    xx, yy = np.meshgrid(x_centres, y_centres, indexing="xy")
    rows, columns = np.indices(noisy.shape)
    # PUBLIC OUTPUT-cell centres only; no private transaction coordinates/IDs/occupancy.
    released = pd.DataFrame({
        "output_row": rows.ravel(), "output_column": columns.ravel(),
        "x": xx.ravel(), "y": yy.ravel(),
        "noisy_response_sum": noisy.ravel(),
        "smoothed_noisy_response_sum": smoothed.ravel(),
        "noisy_excursion": (noisy.ravel() > 0).astype(int),
        "smoothed_excursion": (smoothed.ravel() > 0).astype(int),
    })
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    released.to_csv(output_csv, index=False)
    fig = plot_maps(x_edges, y_edges, noisy, smoothed, args.epsilon, args.smooth_sigma,
                    output_figure, coordinate_type=coordinate_type)
    metadata = {
        "mechanism": "central_laplace_spatial_transaction_response_sums",
        "privacy_record_unit": "one_individual_transaction_location_and_clipped_response",
        "adjacency": "replace_one_full_transaction_location_response_record",
        "input_mode": input_mode,
        "input_aggregation": "none_before_the_public_histogram_query",
        "epsilon": args.epsilon, "delta": 0.0,
        "l1_sensitivity": 2.0, "laplace_scale": 2.0/args.epsilon,
        "output_grid": {"bounds": {key: float(bounds[key]) for key in ("xmin", "xmax", "ymin", "ymax")},
                        "nx": args.grid_size, "ny": args.grid_size,
                        "n_public_output_cells": args.grid_size**2},
        "coordinate_type": coordinate_type,
        "threshold": threshold, "response_scale_B": scale_B,
        "response_preprocessing": "clip(original_transaction_log_price-threshold,-B,B)/B_per_sale",
        "coordinate_handling": "clip_each_location_to_fixed_public_bounds_as_in_transaction_gp",
        "empty_cell_sum_before_noise": 0.0,
        "smooth_sigma_output_cells": args.smooth_sigma,
        "smoothing_mode": "reflect",
        "smoothing_uses_only_noisy_sums": True,
        "both_maps_jointly_epsilon_dp": True,
        "noise_arrays_generated": 1,
        "reproducible_benchmark_mode": args.seed is not None,
        "outputs": {"figure": args.out_figure, "csv": args.out_csv},
    }
    output_summary.parent.mkdir(parents=True, exist_ok=True)
    with output_summary.open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, allow_nan=False)
    print(f"Central DP transaction sums: epsilon={args.epsilon:g}, Laplace scale={2/args.epsilon:.8g}")
    print(f"Public output grid: {args.grid_size} x {args.grid_size}; one noise array")
    print("Each original sale contributes separately; original locations and occupancy are not exported.")
    print("Both maps use the same DP vector; model locations use the GP's public-bound clipping.")
    if args.seed is not None:
        print("Reproducible benchmark mode (--seed supplied); omit --seed for private randomness.")
    print(f"Saved comparison figure: {output_figure}")
    print(f"Saved noisy output grid: {output_csv}")
    print(f"Saved summary: {output_summary}")
    if not args.no_evaluate:
        # Never use a stored label or aggregate label: recompute from each original sale.
        original_truth = original_log_prices > threshold
        evaluation = evaluate_original_transactions(raw_xy, original_truth, noisy, smoothed,
                                                    x_edges, y_edges, bounds)
        evaluation["threshold"] = threshold
        evaluation["response_scale_B"] = scale_B
        evaluation_path.parent.mkdir(parents=True, exist_ok=True)
        with evaluation_path.open("w", encoding="utf-8") as stream:
            json.dump(evaluation, stream, indent=2, allow_nan=False)
        print("IoU vs ORIGINAL INDIVIDUAL TRANSACTION labels (NON-PRIVATE evaluation diagnostics):")
        print(f"  noisy-sum map:          {evaluation['noisy_sum_map']['iou']:.6f}")
        print(f"  smoothed noisy-sum map: {evaluation['smoothed_noisy_sum_map']['iou']:.6f}")
        print(f"  original transactions scored: {evaluation['n_original_transactions']}")
        print("  transaction locations clipped to public bounds: "
              f"{evaluation['n_transaction_locations_clipped_to_public_bounds']}")
        print(f"Saved evaluation diagnostics: {evaluation_path}")
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
