from typing import cast

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from eddy_tracking.utils.phase_position import add_phase_position
from eddy_tracking.utils.pigment_clusters import DIAGNOSTIC_PIGMENTS, RATIO_PIGMENTS

PHASE_BIN_WIDTH = 0.2


def bin_crossing_composites(composites: pd.DataFrame, tracks: pd.DataFrame, observations: pd.DataFrame, near_axis_km: float) -> pd.DataFrame:
    # The time axis splits at the first day farther than near_axis_km onto the destination side.
    phases = add_phase_position(composites, tracks, observations, near_axis_km)
    phases['phase_bin'] = np.minimum((phases['phase_position'] / PHASE_BIN_WIDTH).astype(int), round(2 / PHASE_BIN_WIDTH) - 1)
    return phases


def average_phase_bins(phases: pd.DataFrame, pixel_columns: dict[str, str]) -> pd.DataFrame:
    # The SDP pigments share a pixel count. Each Copernicus group has its own count of valid pixels.
    fields = list(pixel_columns)
    pixels = phases[list(pixel_columns.values())].set_axis(fields, axis=1)
    keys = phases[['polarity', 'phase_bin']]
    totals = cast(pd.DataFrame, phases[fields].mul(pixels).join(keys).groupby(['polarity', 'phase_bin']).sum())
    counts = cast(pd.DataFrame, pixels.join(keys).groupby(['polarity', 'phase_bin']).sum())
    return totals.div(counts)


def get_pigment_colors(leaves: list[int], leaf_colors: list[str]) -> dict[str, tuple[float, ...]]:
    marker_colors = {RATIO_PIGMENTS[leaf]: color for leaf, color in zip(leaves, leaf_colors) if RATIO_PIGMENTS[leaf] in DIAGNOSTIC_PIGMENTS}
    pigment_colors = {}
    for color in dict.fromkeys(marker_colors.values()):
        same_color = [pigment for pigment, leaf_color in marker_colors.items() if leaf_color == color]
        for pigment, paleness in zip(same_color, np.linspace(0, 0.6, len(same_color)) if len(same_color) > 1 else [0]):
            pigment_colors[pigment] = tuple((1 - paleness) * channel + paleness for channel in to_rgb(color))
    return {pigment: pigment_colors[pigment] for pigment in marker_colors}


def draw_dotted_bracket(ax: Axes, left: float, right: float, base: float, tip: float) -> None:
    # A bracket along the x-axis, with left and right in x-axis units and base and tip in axes heights. Each half is drawn from the middle outward, starting half a dot in, so both ends carry the same dots
    middle = (left + right) / 2
    for end in (left, right):
        ax.add_artist(Line2D([middle, end, end], [base, base, tip], transform=ax.get_xaxis_transform(), color='#222222', linewidth=0.8, linestyle=(0.5, (1, 1.5)), clip_on=False))


def draw_stacked_bars(figure: Figure, block_bottom: float, letters: str, bin_means: pd.DataFrame, bar_colors: dict[str, tuple[float, ...]], bar_labels: dict[str, str], title: str, ylabel: str) -> None:
    figure_height = figure.get_figheight()
    bar_panel_height = 1.0
    # Fraction of a bin a bar fills, leaving gaps between bars
    bar_width = 0.8 * PHASE_BIN_WIDTH
    # Inches from the bottom of the block for the cyclone panel, then the anticyclone panel
    bar_axes = [figure.add_axes((0.5 / 6.69, (block_bottom + bottom) / figure_height, 4.45 / 6.69, bar_panel_height / figure_height)) for bottom in (1.74, 0.42)]
    bar_axes[1].sharex(bar_axes[0])
    bar_axes[1].sharey(bar_axes[0])
    polarity_sides = {'cyclone': ('north', 'south'), 'anticyclone': ('south', 'north')}
    for ax, letter, polarity in zip(bar_axes, letters, ('cyclone', 'anticyclone')):
        means = cast(pd.DataFrame, bin_means.loc[polarity])
        centers = (means.index.to_numpy(dtype=float) + 0.5) * PHASE_BIN_WIDTH
        bottom = np.zeros(len(means))
        for column in bin_means.columns:
            ax.bar(centers, means[column], width=bar_width, bottom=bottom, color=bar_colors[column], linewidth=0, label=bar_labels[column])
            bottom += means[column].to_numpy()
        ax.bar(centers, bottom, width=bar_width, fill=False, edgecolor='#222222', linewidth=0.5)
        # Over each part of the two-part axis, a dotted bracket and the side that part is for this polarity. The panel is 1 in tall and 4.45 in wide for 2 x-axis units, so 1 pt is 1 / 72 of its height and 1 / 160.2 of a unit
        for part, side in enumerate(polarity_sides[polarity]):
            draw_dotted_bracket(ax, part + 2.1 / 160.2, part + 1 - 2.1 / 160.2, 60 / 72, 55.6 / 72)
            ax.text(part + 0.5, 62 / 72, f'{side.capitalize()} side', transform=ax.get_xaxis_transform(), ha='center', va='bottom')
        ax.set_title(f'$\\bf{{({letter})}}$ {title} over target {polarity} tracks', loc='left')
        ax.set_ylabel(ylabel)
        ax.yaxis.grid(True, color='#e8e8e8', linewidth=0.5)
        ax.set_axisbelow(True)
    bar_axes[0].tick_params(labelbottom=False)
    bar_axes[1].xaxis.set_ticks([0, 1, 2], ['0', '1 | 0', '1'])
    bar_axes[1].set_xlim(0, 2)
    bar_axes[1].set_xlabel('Fraction of time on each side of the Gulf Stream')
    locator = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10])
    # Room over the tallest bar for the side brackets and their labels
    ticks = cast(np.ndarray, locator.tick_values(0, 1.4 * bin_means.sum(axis=1).max()))
    bar_axes[1].yaxis.set_ticks(ticks.tolist())
    bar_axes[1].set_ylim(ticks[0], ticks[-1])
    # Top to bottom in the order the segments stack, so the legend reads like a bar
    handles, labels = bar_axes[0].get_legend_handles_labels()
    figure.legend(handles[::-1], labels[::-1], loc='center left', bbox_to_anchor=(5.05 / 6.69, (block_bottom + (0.42 + 1.74 + bar_panel_height) / 2) / figure_height), handlelength=1, handleheight=1, labelspacing=0.3)
