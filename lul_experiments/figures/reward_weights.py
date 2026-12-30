"""Figure 4: learning gap for different weights of the three training rewards."""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm
from matplotlib.patches import RegularPolygon

from lul_experiments import evaluation, pairs, study
from lul_experiments.figures import style

TRIANGLES = (
    ("Repeated excuses", pairs.EXAMPLE_PAIRS[:1]),
    ("Persistent doubt", pairs.EXAMPLE_PAIRS[1:]),
    ("Cards (worst learner)", pairs.CARD_PAIRS),
    ("Walk (worst learner)", pairs.WALK_PAIRS),
    ("Worst of all 13 pairs", pairs.PAIRS),
)


def relative_gaps() -> dict[tuple[pairs.Pair, tuple[float, ...]], float]:
    """Gap of the selected assistant divided by the gap of the copy policy, by pair and weights."""
    copy = dict(zip(pairs.PAIRS, evaluation.load()["copy_gap"], strict=True))
    groups = evaluation.conditions(study.load("weights"))
    return {(p, w): study.select(group)[0].gap / copy[p] for (p, w, _), group in groups.items()}


def draw() -> None:
    """Draws the figure. Each corner of a triangle is a single training reward."""
    gaps = relative_gaps()
    weights = sorted({w for _, w in gaps})
    n, row_height = study.WEIGHT_STEPS, 0.75**0.5
    share = np.array(weights)[:, :3] / 3
    x, y = n * (share[:, 1] + 0.5 * share[:, 0]), n * share[:, 0] * row_height
    top, scale = n * row_height, LogNorm(0.01, 100)
    figure, axes = plt.subplots(1, 5, figsize=(7.1, 2.05))
    figure.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.27, wspace=0.06)
    for panel, (title, members) in zip(axes, TRIANGLES, strict=True):
        for xi, yi, w in zip(x, y, weights, strict=True):
            worst = np.clip(max(gaps[p, w] for p in members), 0.0101, 99)
            color = style.BETTER_OR_WORSE(scale(worst))
            shape = {"numVertices": 6, "radius": 0.97 / 3**0.5}
            panel.add_patch(RegularPolygon((xi, yi), fc=color, ec="#b5b5b5", lw=0.35, **shape))
        panel.set_aspect("equal")
        panel.axis("off")
        panel.set(xlim=(-0.9, n + 0.9), ylim=(-1.75, top + 3.6))
        panel.text(n / 2, top + 2.75, title, ha="center", va="baseline", fontsize=8.2)
        corners = (("R1", n / 2, top + 0.75, "bottom"), ("R3", 0, -0.8, "top"), ("R2", n, -0.8, "top"))
        for name, xi, yi, side in corners:
            panel.text(xi, yi, style.reward_label(name), ha="center", va=side, fontsize=8)
    bar = figure.colorbar(
        ScalarMappable(norm=scale, cmap=style.BETTER_OR_WORSE),
        cax=figure.add_axes([0.3, 0.17, 0.4, 0.045]),
        orientation="horizontal",
    )
    bar.set_label(style.RELATIVE_GAP, fontsize=8.5)
    bar.set_ticks([0.01, 0.1, 1, 10, 100], labels=["≤ 0.01", "0.1", "1", "10", "100"])
    bar.ax.minorticks_off()
    bar.outline.set_linewidth(0.5)
    style.save(figure, "reward-weights")
