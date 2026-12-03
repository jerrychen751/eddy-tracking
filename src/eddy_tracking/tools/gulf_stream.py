"""
Find the Gulf Stream jet-core axis per date from SWOT SSH, and classify each eddy track's movement relative to it.

The axis is the longest absolute dynamic topography contour at the level with the fastest mean flow along it, with that level smoothed over 15 days. Movement (NN/NS/SN/SS) compares an eddy's side of the axis at birth vs death: left of the flow is N, right is S.

Outputs to the --out folder:
  - streamline.parquet holds one row per ordered centerline point: date, point_idx, lon, lat, adt_level
  - eddy_movement.parquet holds one row per (polarity, track_id): movement class, sides, and signed axis distances in km
"""

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from eddy_tracking.preprocess.streamline import (
    GulfStreamCenterline,
    compute_signed_distance_km,
    find_fastest_adt_level,
    load_axis_fields,
    trace_adt_contour,
)
from eddy_tracking.preprocess.swot import index_swot_files_by_date
from eddy_tracking.preprocess.tracks import load_track_observations
from eddy_tracking.utils.cli import write_settings
from eddy_tracking.utils.files import write_parquet_atomically


def main(argv: list[str]) -> None:
    """Trace daily streamlines and write streamline and movement Parquet files."""
    parser = argparse.ArgumentParser(prog="eddy-tracking trace-axis")
    parser.add_argument("--ssh", type=Path, required=True, help="folder of daily SSH maps; the axis reads the unmasked adt_full, ugos_full and vgos_full")
    parser.add_argument("--tracks", type=Path, required=True, help="folder track-eddies wrote")
    parser.add_argument("--adt-levels", nargs=2, type=float, required=True, metavar=("LOW", "HIGH"), help="ADT range (m) searched for the fastest contour")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    write_settings(args.out, "trace-axis", args, operational=set())
    adt_level_range = tuple(args.adt_levels)
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    swot_files = index_swot_files_by_date(args.ssh)
    print(
        "status: computing_gulf_stream_streamline\n"
        f"swot_days: {len(swot_files)}"
    )
    adt_levels = pd.Series({
        date: find_fastest_adt_level(*load_axis_fields(fp), adt_level_range)
        for date, fp in sorted(swot_files.items())
    }).rolling(15, center=True, min_periods=1).median().to_dict()
    streamline_rows = []
    centerline_by_date: dict[dt.date, GulfStreamCenterline] = {}
    for date, fp in sorted(swot_files.items()):
        lon, lat, adt, _ = load_axis_fields(fp)
        adt_level = adt_levels[date]
        centerline = trace_adt_contour(lon, lat, adt, adt_level)
        centerline_by_date[date] = centerline
        streamline_rows.append(pd.DataFrame({
            "date": pd.Timestamp(date),
            "point_idx": np.arange(centerline.lon.size, dtype=int),
            "lon": centerline.lon,
            "lat": centerline.lat,
            "adt_level": adt_level,
        }))
    streamline_df = pd.concat(streamline_rows, ignore_index=True)
    streamline_df["date"] = pd.to_datetime(streamline_df["date"])
    write_parquet_atomically(streamline_df, out_dir / "streamline.parquet")
    print(
        "output_file: streamline.parquet\n"
        "median_centerline_latitude_degrees_north: "
        f"{streamline_df['lat'].median():.2f}"
    )

    obs = load_track_observations(args.tracks)
    movement_rows = []
    for (polarity, track_id), grp in obs.groupby(["polarity", "track_id"]):  # pyright: ignore[reportGeneralTypeIssues]
        grp = grp.sort_values("date")
        birth, death = grp.iloc[0], grp.iloc[-1]
        birth_distance_km, birth_side = _classify_streamline_side(centerline_by_date, birth)
        death_distance_km, death_side = _classify_streamline_side(centerline_by_date, death)
        movement_rows.append({
            "polarity": polarity,
            "track_id": track_id,
            "birth_date": birth["date"],
            "death_date": death["date"],
            "birth_side": birth_side,
            "death_side": death_side,
            "birth_distance_km": birth_distance_km,
            "death_distance_km": death_distance_km,
            "movement": (birth_side + death_side) if birth_side and death_side else "",
        })
    movement_df = pd.DataFrame(movement_rows)
    write_parquet_atomically(movement_df, out_dir / "eddy_movement.parquet")
    counts = movement_df["movement"].replace("", "unknown").value_counts().to_dict()
    print(
        "output_file: eddy_movement.parquet\n"
        f"tracks_written: {len(movement_df)}\n"
        f"movement_classes: {counts}"
    )


def _classify_streamline_side(centerline_by_date, row) -> tuple[float, str]:
    """Signed distance + side for one observation, using its date's streamline."""
    centerline = centerline_by_date.get(row["date"].date())
    if centerline is None:
        return np.nan, ""
    return compute_signed_distance_km(centerline.lon, centerline.lat, row["center_lon"], row["center_lat"])
