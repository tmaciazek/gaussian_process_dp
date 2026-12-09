#!/usr/bin/env python3
"""Build the London DP tuner's calibration JSON from public 2017 transactions.

Inputs are HM Land Registry Price Paid Data (the headerless CSV) and a public
postcode lookup such as NSPL.csv. Only 2017 transfers enter the calibration.

Run:
    python public_calibration.py --ppd pp-2017.csv --postcode-lookup NSPL.csv

Pass london_public_calibration.json to the tuner with --public-calibration-json.
The script needs NumPy and pandas.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


YEAR = 2017
SEGMENTS = ("existing-leasehold-flats", "all-standard-residential")
PPD_FIELDS = {
    1: "price", 2: "transfer_date", 3: "postcode", 4: "property_type",
    5: "new_build", 6: "tenure", 13: "county", 14: "ppd_category", 15: "record_status",
}


def postcode_key(series):
    return series.astype("string").str.upper().str.replace(r"\s+", "", regex=True)


def read_postcode_lookup(path):
    columns = list(pd.read_csv(path, nrows=0).columns)
    by_lower = {column.lower(): column for column in columns}

    def find(names, pattern):
        for name in names:
            if name in by_lower:
                return by_lower[name]
        return next((name for name in columns if re.search(pattern, name, re.I)), None)

    postcode = find(("pcds", "pcd", "pcd2", "postcode"), r"^pcd|post")
    x = find(("oseast1m", "easting", "eastings", "x"), r"east")
    y = find(("osnrth1m", "northing", "northings", "y"), r"north")
    coordinate_type = "bng"
    if x is None or y is None:
        x = find(("long", "lon", "longitude"), r"lon|long")
        y = find(("lat", "latitude"), r"^lat")
        coordinate_type = "lonlat"
    if None in (postcode, x, y):
        raise ValueError("Postcode lookup needs postcode and easting/northing or longitude/latitude columns")

    lookup = pd.read_csv(path, usecols=[postcode, x, y], dtype="string")
    lookup = lookup.rename(columns={postcode: "postcode", x: "x", y: "y"})
    lookup["key"] = postcode_key(lookup["postcode"])
    for coordinate in ("x", "y"):
        lookup[coordinate] = pd.to_numeric(lookup[coordinate], errors="coerce")
    lookup = lookup.dropna(subset=["key", "x", "y"]).drop_duplicates("key")
    return lookup[["key", "x", "y"]], coordinate_type


def read_public_sales(path, segment):
    records = pd.read_csv(path, header=None, names=list(PPD_FIELDS.values()),
                          usecols=list(PPD_FIELDS), dtype="string", low_memory=False)
    transfer_dates = pd.to_datetime(records["transfer_date"].str.strip().str.slice(0, 10),
                                    format="%Y-%m-%d", errors="coerce")
    for column in ("property_type", "new_build", "tenure", "county", "ppd_category", "record_status"):
        records[column] = records[column].str.upper().str.strip()
    records["price"] = pd.to_numeric(records["price"], errors="coerce")
    keep = ((transfer_dates.dt.year == YEAR) & (records["county"] == "GREATER LONDON") &
            (records["record_status"] == "A") & (records["ppd_category"] == "A") &
            records["postcode"].notna() & (records["price"] > 0))
    if segment == "existing-leasehold-flats":
        keep &= ((records["property_type"] == "F") & (records["new_build"] == "N") &
                 (records["tenure"] == "L"))
    else:
        keep &= records["property_type"] != "O"
    sales = records.loc[keep, ["postcode", "price"]].copy()
    sales["key"] = postcode_key(sales["postcode"])
    return sales


def public_calibration(ppd, postcode_lookup, segment):
    sales = read_public_sales(ppd, segment)
    lookup, coordinate_type = read_postcode_lookup(postcode_lookup)
    matched = sales.merge(lookup, on="key", how="inner", sort=False, validate="many_to_one")
    if len(matched) < 2:
        raise ValueError("Calibration needs at least two eligible 2017 London sales with postcode matches")

    coordinates = matched[["x", "y"]].to_numpy(dtype=float)
    if not np.isfinite(coordinates).all() or not np.isfinite(matched["price"].to_numpy(dtype=float)).all():
        raise ValueError("The matched public sales must have finite coordinates and prices")
    lower, upper = coordinates.min(axis=0), coordinates.max(axis=0)
    widths = upper - lower
    if not np.all(np.isfinite(widths) & (widths > 0)):
        raise ValueError("Both public coordinate ranges must have finite, positive width")

    return {
        "calibration_year": YEAR,
        "segment": segment,
        "coordinate_type": coordinate_type,
        "normalisation_bounds": {
            "xmin": float(lower[0]), "xmax": float(upper[0]),
            "ymin": float(lower[1]), "ymax": float(upper[1]),
        },
        "n_public_eligible": len(sales),
        "n_public_matched": len(matched),
        "n_public_matched_postcodes": int(matched["key"].nunique()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ppd", type=Path, required=True, help="Price Paid Data CSV containing public 2017 sales")
    parser.add_argument("--postcode-lookup", type=Path, required=True, help="Public postcode lookup CSV")
    parser.add_argument("--segment", choices=SEGMENTS, default=SEGMENTS[0])
    parser.add_argument("--out", "--out-summary", type=Path, default=Path("public_calibration_data.json"))
    args = parser.parse_args()
    if args.out.resolve() in {args.ppd.resolve(), args.postcode_lookup.resolve()}:
        parser.error("The output JSON must be separate from the input CSVs")
    try:
        summary = public_calibration(args.ppd, args.postcode_lookup, args.segment)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Matched {summary['n_public_matched']:,} of {summary['n_public_eligible']:,} "
          f"eligible 2017 sales across {summary['n_public_matched_postcodes']:,} postcodes")
    print(f"Public coordinate bounds ({summary['coordinate_type']}) {summary['normalisation_bounds']}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
