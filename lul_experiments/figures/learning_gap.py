"""Figure 2: mean learning gap of the 13 pairs, and its distribution over the learners."""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from lul_experiments import evaluation, pairs, simulation, study
from lul_experiments.figures import style

SMALLEST_SHOWN = 2e-4
HARM = 0.1  # the panels state the share of learners with a larger gap
SMOOTHING = 1.1  # standard deviation of the kernel, in bins


def _draw_means(axes: Axes, copy_gap: np.ndarray) -> None:
    trained = evaluation.conditions(study.load("main"))
    marks = {"R1": 0.0, "R1+R2": -0.27, "R1+R3": 0.27}
    rows = style.row_positions(2.55, 9.1)
    for y, pair in zip(rows, style.ROW_PAIRS, strict=True):
        copy = copy_gap[pairs.PAIRS.index(pair)]

        medians = {
            o: max(
                float(np.median([a.gap for a in study.select(trained[pair, weights, 0.0])])), SMALLEST_SHOWN
            )
            for o, weights in simulation.OBJECTIVES.items()
        }
        best = medians[simulation.ALL_REWARDS]
        arrow = {"arrowstyle": "-|>", "color": style.ARROW, "lw": 2.4, "mutation_scale": 9}
        axes.annotate("", (best * 1.25, y), (copy * 0.88, y), arrowprops=arrow | {"shrinkA": 0, "shrinkB": 0})
        axes.plot(copy, y, "o", c=style.COPY, ms=8, mec="w", mew=0.6, zorder=5)
        for objective, shift in marks.items():
            color, marker = style.STYLES[objective]
            axes.plot(medians[objective], y + shift, marker, c=color, ms=4.2, mec="w", mew=0.5, zorder=6)
        axes.plot(best, y, "o", c=style.ALL, ms=7, mec="w", mew=0.6, zorder=7)
    axes.set(xscale="log", xlabel="Mean learning gap", xlim=(1.2e-4, 1.5), ylim=(rows[-1] + 0.75, -0.75))
    axes.set_yticks(rows, [pair.title for pair in style.ROW_PAIRS], fontsize=7.8)
    axes.tick_params(axis="y", length=0)
    axes.grid(axis="x", c="#e9e9e9", lw=0.5)
    axes.set_axisbelow(True)
    style.panel_title(axes, "a", "Mean of each pair")
    entries = [("copy", style.COPY, "o", 7), (simulation.ALL_REWARDS, style.ALL, "o", 7)]
    entries += [(o, *style.STYLES[o], size) for o, size in (("R1", 4.5), ("R1+R2", 5), ("R1+R3", 5))]
    handles = [
        Line2D([], [], marker=marker, ls="", c=color, ms=size, mec="w", label=style.reward_label(name))
        for name, color, marker, size in entries
    ]
    place = {"loc": "upper center", "bbox_to_anchor": (0.3, -0.11), "ncol": 3}
    axes.legend(handles=handles, handletextpad=0.1, columnspacing=1, **place)


def _draw_distributions(axes: Axes, gaps: np.ndarray, with_names: bool) -> None:
    edges = np.linspace(-0.1, 1.0, 56)
    centers = (edges[1:] + edges[:-1]) / 2
    kernel = np.exp(-0.5 * (np.arange(-4, 5) / SMOOTHING) ** 2)
    policies = evaluation.DISTRIBUTION_POLICIES
    for i, (policy, gap) in enumerate(zip(policies, gaps, strict=True)):
        height = np.convolve(np.histogram(gap, edges)[0].astype(float), kernel / kernel.sum(), "same")
        base = len(policies) - 1 - i
        color = {"copy": style.COPY, simulation.ALL_REWARDS: style.ALL}.get(policy, style.GRAY)
        top = base + 1.55 * np.sqrt(height / height.sum())
        axes.fill_between(centers, base, top, color=color, alpha=0.88, lw=0, zorder=2 + i)
        axes.plot(centers, 0 * centers + base, c="#cfcfcf", lw=0.4, zorder=1)
        share = 100 * float((gap > HARM).mean())
        axes.text(
            1.03, base + 0.12, f"{share:.0f}%", fontsize=7.2, color=style.INK if share < 0.5 else "#b3470f"
        )
    names = [style.reward_label(p) for p in reversed(policies)] if with_names else [""] * len(policies)
    axes.set_yticks(range(len(policies)), names, fontsize=7.5, va="bottom")
    axes.set(ylim=(-0.12, len(policies) + 0.1), xlim=(-0.1, 1), xticks=(0, 0.5, 1))
    axes.tick_params(axis="y", length=0, right=False)
    axes.tick_params(axis="x", top=False)
    axes.text(1.03, len(policies) - 0.02, f"> {HARM}", fontsize=7, va="bottom")
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)


def draw() -> None:
    """Draws the figure."""
    results = evaluation.load()
    figure = plt.figure(figsize=(7.1, 4.9))
    grid = figure.add_gridspec(1, 2, width_ratios=[1, 1.62], wspace=0.36)
    _draw_means(figure.add_subplot(grid[0]), results["copy_gap"])
    panels = grid[1].subgridspec(2, 2, wspace=0.3, hspace=0.2)
    for i, environment in enumerate(evaluation.DISTRIBUTION_ENVIRONMENTS):
        axes = figure.add_subplot(panels[i // 2, i % 2])
        _draw_distributions(axes, results["distribution"][i], with_names=i % 2 == 0)
        if i < 2:
            axes.set_xticklabels([])
        else:
            axes.set_xlabel("Learning gap of one learner")
        style.panel_title(axes, "bcde"[i], pairs.ENVIRONMENT_TITLES[environment])
    style.save(figure, "learning-gap")
