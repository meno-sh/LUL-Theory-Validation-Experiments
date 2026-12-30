"""Figure 4: learning gap in each round, relative to the late gap of the copy policy."""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

from lul_experiments import evaluation, pairs, simulation
from lul_experiments.figures import style


def draw() -> None:
    """Draws the figure."""
    results = evaluation.load()
    rounds = results["curve_rounds"]
    figure, axes, legend = style.grid_of_pairs(5.6, walk_width=50, card_width=43, row_space=0.42)
    first_in_row = (pairs.EXAMPLE_PAIRS[0], pairs.WALK_PAIRS[0], pairs.CARD_PAIRS[0])
    for pair, panel in axes.items():
        i = pairs.PAIRS.index(pair)
        curves = dict(
            zip(
                evaluation.CURVE_OBJECTIVES,
                np.median(results["curves"][i], 1) / results["copy_gap"][i],
                strict=True,
            )
        )
        copy = results["copy_curve"][i] / results["copy_gap"][i]
        panel.plot(rounds, copy, c=style.COPY, lw=4.5, alpha=0.45)
        panel.plot(rounds, curves[simulation.ALL_REWARDS], c=style.ALL, lw=4.5, alpha=0.45)
        for j, (objective, (color, marker)) in enumerate(style.STYLES.items()):
            line = {"c": color, "lw": 0.9, "marker": marker, "ms": 3, "mec": "w", "mew": 0.4}
            panel.plot(rounds, curves[objective], markevery=(3 + 3 * j, 14), zorder=5, **line)
        panel.set(xscale="log", xlim=(1, 10_000))
        panel.set_yscale("symlog", linthresh=1, linscale=1.2)
        panel.set_ylim(-0.12, 60)
        panel.set_yticks([0, 0.5, 1, 10], ["0", "0.5", "1", "10"])
        panel.set_xticks([1, 100, 10_000], ["1", "$10^2$", "$10^4$"])
        panel.minorticks_off()
        if pair not in (*first_in_row, pairs.EXAMPLE_PAIRS[1]):
            panel.set_yticklabels([])
        if pair in first_in_row:
            panel.set_ylabel("Learning gap\n(late copy policy = 1)")
    axes[pairs.CARD_PAIRS[2]].set_xlabel("Round", x=1.1)
    wide = {"lw": 5, "alpha": 0.45}
    handles = [
        Line2D([], [], c=style.COPY, label="Copy policy", **wide),
        Line2D([], [], c=style.ALL, label=style.ALL_LABEL, **wide),
    ]
    handles += [
        Line2D([], [], c=color, marker=marker, ms=4, mec="w", lw=1.1, label=style.reward_label(objective))
        for objective, (color, marker) in style.STYLES.items()
    ]
    legend.legend(handles=handles, loc="center", ncol=2, fontsize=8.5)
    style.name_rows(figure, axes)
    style.save(figure, "gap-by-round")
