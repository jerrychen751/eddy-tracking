"""
Assemble the gold eddy-pigment table: one analysis-ready row per eddy-day.

Aggregates per-pixel pigments to eddy-interior means, joins track and environmental features, and writes the ``--out`` table.
"""

import argparse
import datetime as dt
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from eddy_tracking.packages.sdp import PIGMENTS
from eddy_tracking.preprocess.streamline import compute_signed_distance_km, index_centerlines_by_date
from eddy_tracking.preprocess.tracks import load_track_observations
from eddy_tracking.utils.cli import write_settings
from eddy_tracking.utils.files import write_parquet_atomically

POLARITY_VALUES = {"anticyclone": 0, "cyclone": 1}


def aggregate_eddy_days(pigments_dir: Path) -> pd.DataFrame:
    """Aggregate pigment files to one quality-control row per eddy-day."""
    rows = []
    for polarity, polarity_value in POLARITY_VALUES.items():
        pigment_dir = pigments_dir / polarity
        for pigment_path in sorted(pigment_dir.glob("*_pigments.parquet")):
            pigments = pd.read_parquet(pigment_path)
            pigments = pigments.loc[pigments["inside_contour"]]
            for date, group in pigments.groupby("date"):
                # SDP keeps negative predictions, so a pixel at or below zero marks an interior pixel where the Tchla retrieval fell to zero or below
                tchla_zero = group["T chla"].le(0)
                row = {
                    "track_id": int(group["track_id"].iloc[0]),
                    "date": pd.Timestamp(date),  # pyright: ignore[reportArgumentType]
                    "polarity": polarity_value,
                    "center_lon": float(group["center_lon"].mean()),
                    "center_lat": float(group["center_lat"].mean()),
                    "valid_frac": float(group["coverage"].iloc[0]),
                    "tchla_zero_frac": float(tchla_zero.mean()),
                    "n_tchla_zero": int(tchla_zero.sum()),
                    "n_eddy_pixels": int(len(group)),
                }
                for source_name, column_suffix in PIGMENTS.items():
                    # Clip once after averaging, so negative and positive pixel noise cancel first
                    row[f"eddy_mean_{column_suffix}"] = max(
                        float(group[source_name].mean()), 0.0
                    )
                rows.append(row)
    return pd.DataFrame(rows)


def build_track_features(track_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build observation features and birth/death dates for both polarities."""
    track_observations = load_track_observations(track_dir)
    track_observations["polarity"] = track_observations["polarity"].map(POLARITY_VALUES)  # pyright: ignore[reportArgumentType]
    track_observations = cast(pd.DataFrame, track_observations[
        ["polarity", "track_id", "date", "radius_km", "amplitude_cm"]
    ])
    track_lifetimes = (
        track_observations.groupby(["polarity", "track_id"])["date"]
        .agg(birth_date="min", death_date="max")
        .reset_index()
    )
    return track_observations, track_lifetimes


def load_eddy_dynamics(dynamics_dir: Path) -> pd.DataFrame:
    """Load available per-observation Rossby diagnostics for both polarities."""
    frames = []
    for polarity, polarity_value in POLARITY_VALUES.items():
        dynamics_path = dynamics_dir / polarity / "dynamics.parquet"
        if not dynamics_path.exists():
            continue
        dynamics = pd.read_parquet(dynamics_path)
        dynamics["polarity"] = polarity_value
        frames.append(
            dynamics[
                [
                    "polarity",
                    "track_id",
                    "date",
                    "rossby_center",
                    "rossby_mean",
                    "rossby_abs_mean",
                    "rossby_min",
                    "rossby_max",
                    "n_rossby_pixels",
                ]
            ]
        )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def compute_gs_distance(centerline_by_date, date, center_lon, center_lat) -> float:
    """Return signed distance in km to the nearest-date Gulf Stream line."""
    base = pd.Timestamp(date).date()
    centerline = next(
        (
            centerline_by_date[candidate_date]
            for delta in range(5)
            for candidate_date in (
                base - dt.timedelta(delta),
                base + dt.timedelta(delta),
            )
            if candidate_date in centerline_by_date
        ),
        None,
    )
    if centerline is None:
        return np.nan
    dist, _ = compute_signed_distance_km(
        centerline.lon, centerline.lat, center_lon, center_lat
    )
    return dist


def main(argv: list[str]) -> None:
    """Assemble and write the gold eddy-pigment table."""
    parser = argparse.ArgumentParser(prog="eddy-tracking build-gold-table")
    parser.add_argument("--pigments", type=Path, required=True, help="folder run-sdp wrote")
    parser.add_argument("--tracks", type=Path, required=True, help="folder track-eddies wrote")
    parser.add_argument("--dynamics", type=Path, required=True, help="folder measure-dynamics wrote; the Rossby columns are left out when it holds no files")
    parser.add_argument("--axis", type=Path, required=True, help="folder trace-axis wrote")
    parser.add_argument("--background", type=Path, required=True, help="folder sample-background wrote; the log-ratio columns are left out when it holds no bg_mean.parquet")
    parser.add_argument("--dates", nargs=2, required=True, metavar=("START", "END"), help="ISO dates the tracking covered, both inclusive; a birth or death on either end is not counted as observed")
    parser.add_argument("--out", type=Path, required=True, help="the .parquet table to write")
    args = parser.parse_args(argv)
    write_settings(args.out, "build-gold-table", args, operational=set())

    gulf_stream_dir = args.axis
    dynamics_dir = args.dynamics
    eddy_start = pd.Timestamp(args.dates[0])
    eddy_end = pd.Timestamp(args.dates[1])

    eddy_days = aggregate_eddy_days(args.pigments)
    if eddy_days.empty:
        print(
            "status: skipped\n"
            "reason: no_eddy_pigment_files"
        )
        return
    n_eddies = len(eddy_days[["polarity", "track_id"]].drop_duplicates())
    print(
        f"eddy_days_aggregated: {len(eddy_days)}\n"
        f"eddies: {n_eddies}"
    )

    min_eddy_pixels = 10
    n_before = len(eddy_days)
    eddy_days = eddy_days[
        eddy_days["n_eddy_pixels"] >= min_eddy_pixels
    ].reset_index(drop=True)
    n_dropped = n_before - len(eddy_days)
    if n_dropped:
        print(
            f"eddy_days_dropped: {n_dropped}\n"
            f"minimum_interior_pixels: {min_eddy_pixels}"
        )

    track_observations, track_lifetimes = build_track_features(args.tracks)
    eddy_days = pd.merge_asof(
        eddy_days.sort_values("date"),  # pyright: ignore[reportCallIssue]
        track_observations.sort_values("date"),
        on="date",
        by=["polarity", "track_id"],
        direction="nearest",
    ).merge(track_lifetimes, on=["polarity", "track_id"], how="left")

    lifetime_days = (eddy_days["death_date"] - eddy_days["birth_date"]).dt.days
    eddy_days["age_days"] = (
        eddy_days["date"] - eddy_days["birth_date"]
    ).dt.days
    eddy_days["age_frac"] = np.where(
        lifetime_days > 0,
        eddy_days["age_days"] / lifetime_days,
        np.nan,
    )
    # A composite date can fall just outside a track's daily detections; keep the life fraction within [0, 1].
    eddy_days["age_frac"] = eddy_days["age_frac"].clip(0, 1)
    eddy_days["birth_observed"] = eddy_days["birth_date"] > eddy_start
    eddy_days["death_observed"] = eddy_days["death_date"] < eddy_end
    # Cyclical yd/365 encoding; convention from Gregor et al. (2018)
    year_day = eddy_days["date"].dt.dayofyear - 1
    angle = 2 * np.pi * year_day / 365
    eddy_days["time_of_year_cos"] = np.cos(angle)
    eddy_days["time_of_year_sin"] = np.sin(angle)

    dynamics = load_eddy_dynamics(dynamics_dir)
    if not dynamics.empty:
        eddy_days = pd.merge_asof(
            eddy_days.sort_values("date"),
            dynamics.sort_values("date"),
            on="date",
            by=["polarity", "track_id"],
            direction="nearest",
        )
        print("rossby_diagnostics: joined")
    else:
        print(
            "rossby_diagnostics: skipped\n"
            "reason: no_eddy_dynamics_files\n"
            f"dynamics_dir: {dynamics_dir}"
        )

    movement = pd.read_parquet(gulf_stream_dir / "eddy_movement.parquet")
    movement["polarity"] = movement["polarity"].map(POLARITY_VALUES)  # pyright: ignore[reportArgumentType]
    eddy_days = eddy_days.merge(
        movement[["polarity", "track_id", "movement"]],
        on=["polarity", "track_id"],
        how="left",
    )
    streamline = pd.read_parquet(gulf_stream_dir / "streamline.parquet")
    centerline_by_date = index_centerlines_by_date(streamline)
    eddy_days["gs_dist_km"] = [
        compute_gs_distance(centerline_by_date, date, lon, lat)
        for date, lon, lat in zip(
            eddy_days["date"],
            eddy_days["center_lon"],
            eddy_days["center_lat"],
        )
    ]

    background_path = args.background / "bg_mean.parquet"
    if background_path.exists():
        eddy_days = eddy_days.merge(
            pd.read_parquet(background_path), on="date", how="left"
        )
        log_ratio_columns = []
        for column_suffix in PIGMENTS.values():
            if f"bg_mean_{column_suffix}" in eddy_days:
                log_ratio_column = f"log_ratio_{column_suffix}"
                with np.errstate(divide="ignore"):
                    eddy_days[log_ratio_column] = np.log(
                        eddy_days[f"eddy_mean_{column_suffix}"]
                        / eddy_days[f"bg_mean_{column_suffix}"]
                    )
                log_ratio_columns.append(log_ratio_column)
        # A zero eddy mean (pigment below detection) gives -inf; treat it as missing.
        n_nonfinite = int(
            np.isinf(eddy_days[log_ratio_columns].to_numpy()).sum()
        )
        eddy_days[log_ratio_columns] = eddy_days[log_ratio_columns].replace(
            [np.inf, -np.inf], np.nan
        )
        print(
            "background_means: joined\n"
            "log_ratio_targets: computed\n"
            f"nonfinite_values_set_to_nan: {n_nonfinite}"
        )
    else:
        print(
            "log_ratio_targets: skipped\n"
            "reason: no_background_means\n"
            f"background_path: {background_path}"
        )

    write_parquet_atomically(eddy_days, args.out)
    print(
        f"output_path: {args.out}\n"
        f"rows_written: {len(eddy_days)}\n"
        f"columns_written: {len(eddy_days.columns)}"
    )
