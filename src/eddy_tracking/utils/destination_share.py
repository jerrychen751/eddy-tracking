# Where the water of an Argo profile sits between the water of the two sides of the Gulf Stream, on density surfaces below the mixed layer: Figure 4 of 0_figures.ipynb and the destination-side water section of 4_physical.ipynb
from typing import cast

import numpy as np
import pandas as pd


def interpolate_to_density_surfaces(pressure: np.ndarray, absolute_salinity: np.ndarray, sigma0: np.ndarray, sigma_levels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Inputs are (n_profiles, n_levels). Returns salinity and pressure on each of sigma_levels below the mixed layer, (n_profiles, n_surfaces), and the mean salinity over the top 10 dbar, (n_profiles,)
    salinity_on_surfaces = np.full((len(pressure), len(sigma_levels)), np.nan)
    pressure_on_surfaces = np.full((len(pressure), len(sigma_levels)), np.nan)
    surface_salinity = np.full(len(pressure), np.nan)
    for index, (p, s, d) in enumerate(zip(pressure, absolute_salinity, sigma0)):
        keep = np.isfinite(p) & np.isfinite(d)
        order = np.argsort(p[keep])
        p, s, d = p[keep][order], s[keep][order], d[keep][order]
        if len(p) < 10 or p[0] > 20:
            continue
        if p[0] <= 10:
            surface_salinity[index] = s[p <= 10].mean()
        # The mixed layer ends at the first level 0.03 kg m-3 denser than the level nearest 10 dbar
        below = np.flatnonzero((d > d[np.abs(p - 10).argmin()] + 0.03) & (p > 10))
        if below.size == 0:
            continue
        p, s, d = p[below[0]:], s[below[0]:], d[below[0]:]
        # Interpolation in density needs density to rise, so a level counts only when it is denser than every level above it
        rising = np.concatenate([[True], d[1:] > np.maximum.accumulate(d)[:-1]])
        reached = (sigma_levels >= d[0]) & (sigma_levels <= d[rising][-1])
        salinity_on_surfaces[index, reached] = np.interp(sigma_levels[reached], d[rising], s[rising])
        pressure_on_surfaces[index, reached] = np.interp(sigma_levels[reached], d[rising], p[rising])
    return salinity_on_surfaces, pressure_on_surfaces, surface_salinity


def measure_destination_share(values: np.ndarray, origin: np.ndarray, destination: np.ndarray) -> np.ndarray:
    # Percent of the way along a straight line from the origin-side value (0) to the destination-side value (100); outside 0 to 100 when a profile lies beyond either median
    return 100 * (values - origin) / (destination - origin)


def average_layer(values: np.ndarray, in_layer: np.ndarray, min_surfaces: int) -> np.ndarray:
    # Mean over the surfaces of a layer, (n_profiles, n_surfaces) -> (n_profiles,), NaN for a profile that reaches fewer than min_surfaces of them
    layer = values[:, in_layer]
    reached = np.isfinite(layer).sum(axis=1)
    return np.where(reached >= min_surfaces, np.nansum(layer, axis=1) / np.maximum(reached, 1), np.nan)


def bin_days_and_radius(days: pd.Series, radius_fraction: pd.Series) -> tuple[pd.Series, pd.Series]:
    # Time bins in days from the crossing (or from first detection for an eddy that never crosses), and zones in speed radii from the center; a profile past 1.5 radii gets no zone
    time_bin = pd.cut(days, [-np.inf, 0, 60, 90, np.inf], right=False, labels=['Before', '0 to 60 d', '60 to 90 d', '90 d on'])
    zone = pd.cut(radius_fraction, [0, 0.5, 1, 1.5], right=False, labels=['core', 'edge', 'ring'])
    return cast(pd.Series, time_bin), cast(pd.Series, zone)


def summarize_by_eddy(table: pd.DataFrame, value: str, keys: list[str], n_bootstrap: int, seed: int, min_eddies: int) -> pd.DataFrame:
    # keys must include polarity, because track ids repeat across polarities. Each eddy is averaged once per group, the eddies then count equally, and the 95% interval comes from resampling whole eddies.
    # A group with fewer than min_eddies eddies keeps its count but no mean or interval
    eddy_means = cast(pd.Series, table.dropna(subset=[value]).groupby(keys + ['track_id'], observed=True)[value].mean())
    rng = np.random.default_rng(seed)
    rows = []
    for group, means in eddy_means.groupby(level=keys, observed=True):
        values = means.to_numpy()
        enough = len(values) >= min_eddies
        low, high = np.quantile(values[rng.integers(0, len(values), size=(n_bootstrap, len(values)))].mean(axis=1), [0.025, 0.975])
        rows.append({
            **dict(zip(keys, group if isinstance(group, tuple) else (group,))),
            'mean': values.mean() if enough else np.nan, 'ci_low': low if enough else np.nan, 'ci_high': high if enough else np.nan, 'n_eddies': len(values),
        })
    summary = pd.DataFrame(rows)
    # The loop turns a categorical key such as the time bin into plain labels, so its order is restored here
    for key in keys:
        if isinstance(table[key].dtype, pd.CategoricalDtype):
            summary[key] = summary[key].astype(table[key].dtype)
    return summary
