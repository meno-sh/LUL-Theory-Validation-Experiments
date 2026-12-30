"""Figure 5: training with a network in the place of the learner."""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from lul_experiments import evaluation, learned_model_study, pairs, simulation, study
from lul_experiments.figures import style

COPY_LINE = {"c": style.COPY, "lw": 3, "alpha": 0.6}


def relative_gaps() -> dict[tuple[pairs.Pair, str, int], np.ndarray]:
    """Relative gap for each data set, by pair, objective, and number of recorded learners."""
    copy = dict(zip(pairs.PAIRS, evaluation.load()["copy_gap"], strict=True))
    groups: dict[tuple, list] = {}
    for a in learned_model_study.load_assistants():
        groups.setdefault((a.job.data_set, a.job.objective), []).append(a)
    gaps: dict[tuple, list[float]] = {}
    for (s, objective), group in groups.items():
        relative = learned_model_study.select(group).gap / copy[s.pair]
        gaps.setdefault((s.pair, objective, s.learners), []).append(relative)
    return {condition: np.array(values) for condition, values in gaps.items()}


def _draw_pairs(axes: Axes, gaps: dict, true_responses: dict[pairs.Pair, float]) -> None:
    rows, most = style.row_positions(2.5, 9), max(learned_model_study.LEARNERS)
    marks = (("R1", *style.STYLES["R1"], 4.5), (simulation.ALL_REWARDS, style.ALL, "o", 5.5))
    for y, pair in zip(rows, style.ROW_PAIRS, strict=True):
        for objective, color, marker, size in marks:
            values = gaps[pair, objective, most]
            axes.plot([values.min(), values.max()], [y, y], c=color, lw=2, alpha=0.4, solid_capstyle="round")
            axes.plot(np.median(values), y, marker, c=color, ms=size, mec="w", mew=0.5, zorder=5)
        axes.plot(true_responses[pair], y, "o", mfc="none", mec=style.INK, ms=4, mew=0.7, zorder=6)
    axes.axvline(1, zorder=0, **COPY_LINE)
    axes.set(ylim=(rows[-1] + 0.7, -0.7), xlim=(-0.03, 1.13), xlabel=style.RELATIVE_GAP)
    axes.set_yticks(rows, [pair.title for pair in style.ROW_PAIRS])
    axes.tick_params(axis="y", length=0, right=False)
    axes.grid(axis="x", c="#ececec", lw=0.5)
    axes.set_axisbelow(True)
    style.panel_title(axes, "a", "Gap with 24,000 observed choices")


def _draw_sizes(axes: Axes, gaps: dict) -> None:
    sizes, counts = learned_model_study.LEARNERS, learned_model_study.load_choice_counts()
    choices = [
        np.mean([counts[s.key] for s in learned_model_study.data_sets() if s.learners == n]) for n in sizes
    ]

    def medians(objective: str) -> np.ndarray:
        return np.array([[np.median(gaps[p, objective, n]) for n in sizes] for p in pairs.PAIRS])

    all_rewards, (color, marker) = medians(simulation.ALL_REWARDS), style.STYLES["R1"]
    axes.axhline(1, zorder=0, **COPY_LINE)
    axes.plot(choices, all_rewards.T, c=style.ALL, lw=0.6, alpha=0.45)
    axes.plot(choices, np.median(all_rewards, 0), c=style.ALL, lw=2.2, marker="o", ms=5, mec="w", mew=0.5)
    axes.plot(choices, np.median(medians("R1"), 0), c=color, lw=1.6, marker=marker, ms=4.3, mec="w", mew=0.5)
    axes.set(
        xscale="log", xlabel="Observed choices of the learner", ylabel=style.RELATIVE_GAP, ylim=(-0.04, 3)
    )
    style.panel_title(axes, "b", "Gap against the quantity of data")


def draw() -> None:
    """Draws the figure."""
    gaps = relative_gaps()
    trained, objective = (
        evaluation.conditions(study.load("main")),
        simulation.OBJECTIVES[simulation.ALL_REWARDS],
    )
    true_responses = {
        p: float(np.median([a.gap for a in study.select(trained[p, objective, 0.0])])) / copy
        for p, copy in zip(pairs.PAIRS, evaluation.load()["copy_gap"], strict=True)
    }
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(6.9, 3.5), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.28}
    )
    _draw_pairs(left, gaps, true_responses)
    _draw_sizes(right, gaps)
    color, marker = style.STYLES["R1"]
    hollow = {"ls": "", "marker": "o", "mfc": "none", "mec": style.INK, "ms": 4}
    handles = [
        Line2D([], [], label="Copy policy", **COPY_LINE),
        Line2D([], [], c=color, marker=marker, ms=4.5, mec="w", label=style.reward_label("R1")),
        Line2D([], [], c=style.ALL, marker="o", ms=5.5, mec="w", lw=2, label=style.ALL_LABEL),
        Line2D([], [], label=f"{style.ALL_LABEL} with true responses", **hollow),
    ]
    figure.legend(handles=handles, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.0))
    style.save(figure, "learned-model")
