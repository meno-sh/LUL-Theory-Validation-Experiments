"""Shared style of the figures."""

from __future__ import annotations

import pathlib
from collections.abc import Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from lul_experiments import pairs, simulation

FIGURES = pathlib.Path(__file__).parents[2] / "figures"
COPY, ALL, INK, GRAY, PURE_SATISFACTION = "#f47230", "#257de0", "#191919", "#b9b9b9", "#c2447c"
ARROW = "#9dc8f7"
# Color and marker of the other sets of training rewards
STYLES = {
    "R1": ("#ee7fac", "D"),
    "R1+R2": ("#6a4ce2", "s"),
    "R1+R3": ("#008a17", "^"),
    "R2+R3": ("#555555", "v"),
}
BETTER_OR_WORSE = LinearSegmentedColormap.from_list(
    "better_or_worse", ["#0e3d7e", "#257de0", "#9dc8f7", "#efefef", "#fbc3a4", "#f47230", "#9c3a0c"]
)
RELATIVE_GAP = "Learning gap (copy policy = 1)"
# Order of the rows in the figures with one row for each pair, with spaces between the environments
ROW_PAIRS = pairs.EXAMPLE_PAIRS + pairs.CARD_PAIRS + pairs.WALK_PAIRS
LETTERS = "abcdefghijklm"

plt.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "legend.frameon": False,
        "text.color": INK,
        "pdf.fonttype": 42,
    }
)


def row_positions(first_space: float, second_space: float) -> list[float]:
    """Vertical positions of `ROW_PAIRS`: two examples, then the cards, then the walk."""
    cards = [first_space + i for i in range(len(pairs.CARD_PAIRS))]
    return [0, 1, *cards, *(second_space + i for i in range(len(pairs.WALK_PAIRS)))]


def reward_label(objective: str) -> str:
    """Mathematical name of a set of training rewards."""
    if objective == "copy":
        return "Copy policy"
    return "$" + ",".join(rf"\mathcal{{R}}_{name[1]}" for name in objective.split("+")) + "$"


ALL_LABEL = reward_label(simulation.ALL_REWARDS)


def panel_title(axes: Axes, letter: str, title: str, size: float = 8.5, pad: float = 4) -> None:
    """Writes the title of a panel at its left side."""
    axes.set_title(f"({letter}) {title}", loc="left", fontsize=size, pad=pad)


def grid_of_pairs(
    height: float, walk_width: int, card_width: int, row_space: float
) -> tuple[Figure, dict[pairs.Pair, Axes], Axes]:
    """One panel for each pair: the examples and a legend, then the walk, then the cards."""
    figure = plt.figure(figsize=(7.1, height))
    grid = figure.add_gridspec(3, 300, hspace=row_space, wspace=0)
    axes = {
        pairs.EXAMPLE_PAIRS[0]: figure.add_subplot(grid[0, 0:80]),
        pairs.EXAMPLE_PAIRS[1]: figure.add_subplot(grid[0, 100:180]),
    }
    legend = figure.add_subplot(grid[0, 200:300])
    legend.axis("off")
    for i, pair in enumerate(pairs.WALK_PAIRS):
        axes[pair] = figure.add_subplot(grid[1, 62 * i : 62 * i + walk_width])
    for i, pair in enumerate(pairs.CARD_PAIRS):
        axes[pair] = figure.add_subplot(grid[2, 51 * i : 51 * i + card_width])
    for letter, (pair, panel) in zip(LETTERS, axes.items(), strict=False):
        panel_title(panel, letter, pair.title.split(": ")[-1], size=7.6, pad=3)
    return figure, axes, legend


def name_rows(figure: Figure, axes: Mapping[pairs.Pair, Axes]) -> None:
    """Writes the names of the two bandits above their rows."""
    for pair in (pairs.WALK_PAIRS[0], pairs.CARD_PAIRS[0]):
        box = axes[pair].get_position()
        title = pairs.ENVIRONMENT_TITLES[pair.environment]
        figure.text(box.x0, box.y1 + 0.027, title, fontsize=8.8, fontweight="bold")


def save(figure: Figure, name: str) -> None:
    """Writes a figure as a PDF file."""
    FIGURES.mkdir(exist_ok=True)
    # Without the date, equal data give equal files.
    figure.savefig(
        FIGURES / f"{name}.pdf",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.03,
        metadata={"CreationDate": None},
    )
    plt.close(figure)
