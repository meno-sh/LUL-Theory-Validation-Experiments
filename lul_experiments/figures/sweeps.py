"""Figures 7 and 8: learning gap for different parameters and inverse temperatures."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from lul_experiments import evaluation, pairs, simulation, study
from lul_experiments.figures import style

PARAMETER_LABELS = {
    pairs.EXCUSES: "Initial unfamiliarity",
    pairs.DOUBT: "Initial unfamiliarity",
    pairs.WALK: "Digit positions $m$",
    pairs.CARDS: r"Fraction $\lambda$",
}
OTHER_REWARDS = ("R1", "R1+R2", "R1+R3")


def _draw(
    name: str,
    study_name: str,
    values: Callable[[pairs.Pair], Sequence[float]],
    copy: Callable[[pairs.Pair], tuple[np.ndarray, np.ndarray]],
    label: Callable[[pairs.Pair], str],
    set_ticks: Callable[[Axes, pairs.Pair], None],
    logarithmic: bool,
) -> None:
    """Draws one sweep with a panel for each pair.

    Args:
        name: Name of the file.
        study_name: Study with the trained assistants.
        values: Values of the varied parameter, for each pair.
        copy: Values and learning gaps of the curve of the copy policy, for each pair.
        label: Label of the horizontal axis.
        set_ticks: Function setting the ticks of the horizontal axis.
        logarithmic: Whether to interpolate on a logarithmic scale.
    """
    trained = evaluation.conditions(study.load(study_name))
    figure, axes, legend = style.grid_of_pairs(6.6, walk_width=44, card_width=34, row_space=0.42)
    for pair, panel in axes.items():
        x = np.array(values(pair), float)
        copy_x, copy_gap = copy(pair)
        gaps = {
            o: np.array(
                [study.select(trained[pair, simulation.OBJECTIVES[o], v])[0].gap for v in values(pair)]
            )
            for o in study.SWEEP_OBJECTIVES
        }
        scale = np.log if logarithmic else np.asarray
        lower = np.interp(scale(copy_x), scale(x), gaps[simulation.ALL_REWARDS])
        panel.fill_between(copy_x, lower, copy_gap, color=style.COPY, alpha=0.17, lw=0)
        panel.plot(copy_x, copy_gap, c=style.COPY, lw=2)
        for objective in OTHER_REWARDS:
            color, marker = style.STYLES[objective]
            front = {"ms": 3.4, "zorder": 7} if objective == "R1" else {"ms": 3.2, "zorder": 4}
            panel.plot(x, gaps[objective], c=color, marker=marker, lw=0.9, mec="w", mew=0.4, **front)
        best = {"c": style.ALL, "lw": 2, "marker": "o", "ms": 3.6}
        panel.plot(x, gaps[simulation.ALL_REWARDS], mec="w", mew=0.4, zorder=6, **best)
        largest = max(copy_gap.max(), 1e-3)
        panel.set_ylim(-0.06 * largest, 1.25 * max(largest, *(g.max() for g in gaps.values())))
        panel.locator_params(axis="y", nbins=3)
        panel.tick_params(labelsize=6)
        set_ticks(panel, pair)
    for pair in (pairs.EXAMPLE_PAIRS[0], pairs.WALK_PAIRS[0], pairs.CARD_PAIRS[0]):
        axes[pair].set_ylabel("Learning gap")
    for pair in pairs.EXAMPLE_PAIRS:
        axes[pair].set_xlabel(label(pair), loc="right", labelpad=0, fontsize=7.5)
    axes[pairs.WALK_PAIRS[2]].set_xlabel(label(pairs.WALK_PAIRS[2]))
    axes[pairs.CARD_PAIRS[2]].set_xlabel(label(pairs.CARD_PAIRS[2]), x=1.1)
    handles = [
        Line2D([], [], c=style.COPY, lw=2, label="Copy policy"),
        Line2D([], [], c=style.ALL, lw=2, marker="o", ms=4, mec="w", label=style.ALL_LABEL),
    ]
    for objective in OTHER_REWARDS:
        color, marker = style.STYLES[objective]
        text = style.reward_label(objective)
        handles.append(Line2D([], [], c=color, marker=marker, ms=4, mec="w", lw=1.1, label=text))
    handles.append(Patch(color=style.COPY, alpha=0.17, label="Reduction"))
    legend.legend(handles=handles, loc="center", ncol=2, fontsize=8.5)
    figure.subplots_adjust(hspace=1.0)
    style.name_rows(figure, axes)
    style.save(figure, name)


def draw_parameters() -> None:
    """Draws Figure 7."""
    copy_gaps = evaluation.load()["copy_gap_by_parameter"]

    def values(pair: pairs.Pair) -> Sequence[float]:
        return study.SWEEPS[pair.environment][1]

    def set_ticks(panel: Axes, pair: pairs.Pair) -> None:
        panel.set_xticks([0, 0.2, 0.4] if pair.environment == pairs.CARDS else values(pair))

    _draw(
        "environment-parameters",
        "parameters",
        values=values,
        copy=lambda pair: (np.array(values(pair), float), copy_gaps[pairs.PAIRS.index(pair)]),
        label=lambda pair: PARAMETER_LABELS[pair.environment],
        set_ticks=set_ticks,
        logarithmic=False,
    )


def draw_inverse_temperature() -> None:
    """Draws Figure 8."""
    copy_gaps = evaluation.load()["copy_gap_by_beta"]

    def set_ticks(panel: Axes, pair: pairs.Pair) -> None:
        panel.set_xscale("log")
        panel.set_xticks([2, 10, 80], ["2", "10", "80"])
        panel.minorticks_off()

    _draw(
        "inverse-temperature",
        "inverse_temperature",
        values=lambda pair: study.BETAS,
        copy=lambda pair: (evaluation.FINE_BETAS, copy_gaps[pairs.PAIRS.index(pair)]),
        label=lambda pair: r"Inverse temperature $\beta$",
        set_ticks=set_ticks,
        logarithmic=True,
    )
