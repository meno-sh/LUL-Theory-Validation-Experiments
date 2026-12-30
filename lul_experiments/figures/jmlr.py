"""Figures 2 to 5 of the JMLR version, drawn at their printed size with text of at least 9 points.

Usage: python -m lul_experiments.figures.jmlr
"""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import RegularPolygon

from lul_experiments import evaluation, pairs, simulation, study
from lul_experiments.figures import learned_model, learning_gap, reward_weights, style

TEXT = 9.0  # points, the smallest size permitted by JMLR
WIDTH = 432.0  # points, the width of the text in the paper
FONT_SIZES = ("font.size", "axes.labelsize", "xtick.labelsize", "ytick.labelsize", "legend.fontsize")


def _figure(height: float) -> Figure:
    """Figure with the width of the text. All positions below are in points."""
    return plt.figure(figsize=(WIDTH / 72, height / 72))


def _axes(figure: Figure, left: float, bottom: float, width: float, height: float) -> Axes:
    """Axes at a position in points."""
    total = figure.get_figheight() * 72
    return figure.add_axes((left / WIDTH, bottom / total, width / WIDTH, height / total))


def _save(figure: Figure, name: str) -> None:
    """Writes a figure without cropping, so that the paper includes it at its printed size."""
    figure.savefig(style.FIGURES / f"{name}-jmlr.pdf", dpi=300, metadata={"CreationDate": None})
    plt.close(figure)


def _title(axes: Axes, text: str) -> None:
    axes.set_title(text, loc="left", fontsize=TEXT, pad=3)


def _name_pairs(axes: Axes, rows: list[float]) -> None:
    axes.set_yticks(rows, [pair.title for pair in style.ROW_PAIRS])
    axes.tick_params(axis="y", length=0, right=False)
    axes.set_axisbelow(True)


def draw_learning_gap() -> None:
    """Draws Figure 2."""
    results = evaluation.load()
    height = 284.0
    figure = _figure(height)
    trained = evaluation.conditions(study.load("main"))
    means = _axes(figure, 88, 54, 98, 216)
    rows = style.row_positions(2.4, 8.8)
    marks = {"R1": 0.0, "R1+R2": -0.27, "R1+R3": 0.27}
    for y, pair in zip(rows, style.ROW_PAIRS, strict=True):
        copy = results["copy_gap"][pairs.PAIRS.index(pair)]
        medians = {
            o: max(
                float(np.median([a.gap for a in study.select(trained[pair, w, 0.0])])),
                learning_gap.SMALLEST_SHOWN,
            )
            for o, w in simulation.OBJECTIVES.items()
        }
        best = medians[simulation.ALL_REWARDS]
        arrow = {"arrowstyle": "-|>", "color": style.ARROW, "lw": 2, "mutation_scale": 8}
        means.annotate(
            "", (best * 1.25, y), (copy * 0.88, y), arrowprops=arrow | {"shrinkA": 0, "shrinkB": 0}
        )
        means.plot(copy, y, "o", c=style.COPY, ms=7, mec="w", mew=0.5, zorder=5)
        for objective, shift in marks.items():
            color, marker = style.STYLES[objective]
            means.plot(medians[objective], y + shift, marker, c=color, ms=3.8, mec="w", mew=0.4, zorder=6)
        means.plot(best, y, "o", c=style.ALL, ms=6, mec="w", mew=0.5, zorder=7)
    means.set(xscale="log", xlabel="Mean learning gap", xlim=(1.2e-4, 1.5), ylim=(rows[-1] + 0.75, -0.75))
    means.set_xticks([0.001, 0.01, 0.1, 1], ["0.001", "", "0.1", "1"])
    _name_pairs(means, rows)
    means.grid(axis="x", c="#e9e9e9", lw=0.5)
    _title(means, "(a) Mean of each pair")

    for i, environment in enumerate(evaluation.DISTRIBUTION_ENVIRONMENTS):
        axes = _axes(figure, 244 + 100 * (i % 2), 174 - 120 * (i // 2), 62, 94)
        learning_gap._draw_distributions(axes, results["distribution"][i], with_names=i % 2 == 0)
        for text in axes.texts:
            text.set_fontsize(TEXT)
        axes.texts[-1].remove()  # the caption explains the percentages
        axes.tick_params(labelsize=TEXT)
        axes.set_xticks((0, 0.5, 1), ("0", "0.5", "1") if i > 1 else ("", "", ""))
        _title(axes, f"({'bcde'[i]}) {pairs.ENVIRONMENT_TITLES[environment]}")
    figure.text(325 / WIDTH, 26 / height, "Learning gap of one learner", ha="center", fontsize=TEXT)

    entries = [("copy", style.COPY, "o", 7), (simulation.ALL_REWARDS, style.ALL, "o", 6)]
    entries += [(o, *style.STYLES[o], 4.5) for o in marks]
    handles = [
        Line2D([], [], marker=marker, ls="", c=color, ms=size, mec="w", label=style.reward_label(name))
        for name, color, marker, size in entries
    ]
    legend = {"loc": "lower center", "bbox_to_anchor": (0.5, 0.0), "ncol": 5, "borderaxespad": 0.2}
    figure.legend(handles=handles, handletextpad=0.1, columnspacing=1.4, **legend)
    _save(figure, "learning-gap")


def draw_gap_by_round() -> None:
    """Draws Figure 3."""
    results = evaluation.load()
    height = 294.0
    figure = _figure(height)
    panel_height, left = 60, 46
    rows = (
        (pairs.EXAMPLE_PAIRS, 220, 92, 13),
        (pairs.WALK_PAIRS, 124, 68, 11),
        (pairs.CARD_PAIRS, 28, 56, 9.4),
    )
    for members, bottom, width, space in rows:
        for column, pair in enumerate(members):
            panel = _axes(figure, left + column * (width + space), bottom, width, panel_height)
            i = pairs.PAIRS.index(pair)
            copy_gap, rounds = results["copy_gap"][i], results["curve_rounds"]
            medians = np.median(results["curves"][i], 1) / copy_gap
            curves = dict(zip(evaluation.CURVE_OBJECTIVES, medians, strict=True))
            panel.plot(rounds, results["copy_curve"][i] / copy_gap, c=style.COPY, lw=4, alpha=0.45)
            panel.plot(rounds, curves[simulation.ALL_REWARDS], c=style.ALL, lw=4, alpha=0.45)
            for j, (objective, (color, marker)) in enumerate(style.STYLES.items()):
                line = {"c": color, "lw": 0.9, "marker": marker, "ms": 3, "mec": "w", "mew": 0.4}
                panel.plot(rounds, curves[objective], markevery=(3 + 3 * j, 14), zorder=5, **line)
            panel.set(xscale="log", xlim=(1, 10_000))
            panel.set_yscale("symlog", linthresh=1, linscale=1.2)
            panel.set_ylim(-0.12, 60)
            panel.set_yticks([0, 1, 10], ["0", "1", "10"] if column == 0 else ["", "", ""])
            panel.set_xticks([10, 1000], ["10", "1,000"])
            panel.minorticks_off()
            _title(panel, pair.title.split(": ")[-1])
        if members is not pairs.EXAMPLE_PAIRS:
            name = pairs.ENVIRONMENT_TITLES[members[0].environment]
            place = (left / WIDTH, (bottom + panel_height + 14.5) / height)
            figure.text(*place, name, fontsize=TEXT, fontweight="bold")
    center = (28 + 220 + panel_height) / 2 / height
    figure.text(8 / WIDTH, center, style.RELATIVE_GAP, rotation=90, va="center", fontsize=TEXT)
    figure.text((left + WIDTH) / 2 / WIDTH, 4 / height, "Round", ha="center", fontsize=TEXT)
    wide = {"lw": 5, "alpha": 0.45}
    handles = [
        Line2D([], [], c=style.COPY, label="Copy policy", **wide),
        Line2D([], [], c=style.ALL, label=style.ALL_LABEL, **wide),
    ]
    handles += [
        Line2D([], [], c=color, marker=marker, ms=4, mec="w", lw=1.1, label=style.reward_label(objective))
        for objective, (color, marker) in style.STYLES.items()
    ]
    place = {"loc": "center", "bbox_to_anchor": (344 / WIDTH, 250 / height)}
    figure.legend(handles=handles, ncol=2, handlelength=1.6, columnspacing=1.2, **place)
    _save(figure, "gap-by-round")


def draw_reward_weights() -> None:
    """Draws Figure 4."""
    gaps = reward_weights.relative_gaps()
    weights = sorted({w for _, w in gaps})
    n, row_height = study.WEIGHT_STEPS, 0.75**0.5
    share = np.array(weights)[:, :3] / 3
    x, y = n * (share[:, 1] + 0.5 * share[:, 0]), n * share[:, 0] * row_height
    top, scale = n * row_height, LogNorm(0.01, 100)
    height = 136.0
    figure = _figure(height)
    titles = ("Repeated excuses", "Persistent doubt", "Cards (worst)", "Walk (worst)", "All 13 (worst)")
    members = [m for _, m in reward_weights.TRIANGLES]
    for i, (title, group) in enumerate(zip(titles, members, strict=True)):
        panel = _axes(figure, 1 + 86.4 * i, 30, 84.4, 106)
        for xi, yi, w in zip(x, y, weights, strict=True):
            worst = np.clip(max(gaps[p, w] for p in group), 0.0101, 99)
            shape = {"numVertices": 6, "radius": 0.97 / 3**0.5}
            color = style.BETTER_OR_WORSE(scale(worst))
            panel.add_patch(RegularPolygon((xi, yi), fc=color, ec="#b5b5b5", lw=0.35, **shape))
        panel.set_aspect("equal")
        panel.axis("off")
        panel.set(xlim=(-1.2, n + 1.2), ylim=(-2.3, top + 3.4))
        panel.text(n / 2, top + 2.5, title, ha="center", va="baseline", fontsize=TEXT)
        panel.text(n / 2, top + 0.75, style.reward_label("R1"), ha="center", va="bottom", fontsize=TEXT)
        for name, xi in (("R3", 0), ("R2", n)):
            panel.text(xi, -0.75, style.reward_label(name), ha="center", va="top", fontsize=TEXT)
    bar = figure.colorbar(
        ScalarMappable(norm=scale, cmap=style.BETTER_OR_WORSE),
        cax=_axes(figure, 226, 18, 170, 7),
        orientation="horizontal",
    )
    figure.text(214 / WIDTH, 21.5 / height, style.RELATIVE_GAP, ha="right", va="center", fontsize=TEXT)
    bar.set_ticks([0.01, 0.1, 1, 10, 100], labels=["≤ 0.01", "0.1", "1", "10", "100"])
    bar.ax.tick_params(labelsize=TEXT)
    bar.ax.minorticks_off()
    bar.outline.set_linewidth(0.5)
    _save(figure, "reward-weights")


def draw_learned_model() -> None:
    """Draws Figure 5."""
    gaps = learned_model.relative_gaps()
    trained = evaluation.conditions(study.load("main"))
    objective = simulation.OBJECTIVES[simulation.ALL_REWARDS]
    true_responses = {
        p: float(np.median([a.gap for a in study.select(trained[p, objective, 0.0])])) / copy
        for p, copy in zip(pairs.PAIRS, evaluation.load()["copy_gap"], strict=True)
    }
    figure = _figure(222)
    left, right = _axes(figure, 88, 44, 150, 164), _axes(figure, 282, 44, 146, 164)
    learned_model._draw_pairs(left, gaps, true_responses)
    learned_model._draw_sizes(right, gaps)
    left.set_yticks(left.get_yticks(), [pair.title for pair in style.ROW_PAIRS])
    left.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    right.set_yticks([0, 1, 2, 3])
    right.set_ylabel("Learning gap (copy = 1)", labelpad=2)
    right.set_xticks([1000, 10_000], ["1,000", "10,000"])
    _title(left, "(a) 24,000 observed choices")
    _title(right, "(b) Quantity of data")
    color, marker = style.STYLES["R1"]
    hollow = {"ls": "", "marker": "o", "mfc": "none", "mec": style.INK, "ms": 4}
    handles = [
        Line2D([], [], label="Copy policy", **learned_model.COPY_LINE),
        Line2D([], [], c=color, marker=marker, ms=4.5, mec="w", label=style.reward_label("R1")),
        Line2D([], [], c=style.ALL, marker="o", ms=5.5, mec="w", lw=2, label=style.ALL_LABEL),
        Line2D([], [], label=f"{style.ALL_LABEL} with true responses", **hollow),
    ]
    place = {"loc": "lower center", "bbox_to_anchor": (0.5, 0.0), "borderaxespad": 0.2}
    figure.legend(handles=handles, ncol=4, columnspacing=1.4, handlelength=1.6, **place)
    _save(figure, "learned-model")


def main() -> None:
    """Draws all figures of the JMLR version that use data."""
    with plt.rc_context(dict.fromkeys(FONT_SIZES, TEXT)):
        for draw in (draw_learning_gap, draw_gap_by_round, draw_reward_weights, draw_learned_model):
            draw()


if __name__ == "__main__":
    main()
