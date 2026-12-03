# The case study eddies of the paper figures: research_paper/0_figures.ipynb maps them in Figure 2, and the tracking map in research_paper/1_eddy_evolution.ipynb draws their contours
import numpy as np
import pandas as pd

# Figure 2 shows the case study eddies picked on 2026-11-04 (notes/eddy-tracking/case_study_eddies.md, kept outside this repository). Each is found by polarity and its
# center on the day of maximum amplitude, not by track id, so the picks survive a re-track that renumbers the tracks.
CASE_STUDY_PICKS = (
    ('cyclone', '2024-09-06', -65.47, 36.00),
    ('anticyclone', '2025-01-17', -64.17, 40.15),
)
MAX_PICK_OFFSET_DEG = 0.5


def find_track_id(track_observations: pd.DataFrame, eddy_tracks: pd.DataFrame, polarity: str, max_day: str, lon: float, lat: float) -> int:
    day = track_observations.loc[track_observations['polarity'].eq(polarity) & track_observations['date'].eq(pd.Timestamp(max_day))]
    # Distance in degrees of latitude, with longitude scaled by cos(latitude)
    offset = np.hypot((day['center_lon'].to_numpy() - lon) * np.cos(np.radians(lat)), day['center_lat'].to_numpy() - lat)
    if offset.size == 0 or offset.min() > MAX_PICK_OFFSET_DEG:
        raise ValueError(f'no {polarity} within {MAX_PICK_OFFSET_DEG} degrees of the pick on {max_day}')
    track_id = int(day['track_id'].to_numpy()[offset.argmin()])
    if not eddy_tracks.loc[eddy_tracks['polarity'].eq(polarity) & eddy_tracks['track_id'].eq(track_id), 'is_target'].any():
        raise ValueError(f'{polarity} {track_id} is not a target eddy')
    return track_id
