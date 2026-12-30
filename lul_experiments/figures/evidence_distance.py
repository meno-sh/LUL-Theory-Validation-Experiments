"""Figure 7: distance to the next evidence in single rollouts."""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt

from lul_experiments import evaluation, pairs, simulation, study
from lul_experiments.figures import style

LEARNERS, SEED, SHOWN = 400, 11, 30
PANELS = (
    (pairs.EXAMPLE_PAIRS[0], "Repeated excuses", "Uses until the habit"),
    (pairs.EXAMPLE_PAIRS[1], "Persistent doubt", "Uses until the habit"),
    (pairs.WALK_PAIRS[0], "Walk", "Steps to the next digit position"),
    (pairs.CARD_PAIRS[0], "Cards", "Uses to the next card"),
)


def unfamiliarity(actions: np.ndarray) -> np.ndarray:
    """Further uses of the work needed for the habit, after each round."""
    value = np.full(len(actions), simulation.DEFAULTS.initial_unfamiliarity)
    result = np.zeros(actions.shape)
    for t in range(actions.shape[1]):
        value = np.where(value > 0, value + np.where(actions[:, t] == 0, -1, 1), 0)
        result[:, t] = value
    return result


def steps_to_digit(actions: np.ndarray) -> np.ndarray:
    """Steps to the nearest point with a hidden digit, or 0 if all digits are revealed."""
    m = simulation.DIGIT_POSITIONS[pairs.WALK]
    point = np.cumsum(np.where(actions == 0, 1, -1), 1)
    rightmost = np.maximum(np.maximum.accumulate(point, 1), 0)
    leftmost = np.minimum(np.minimum.accumulate(point, 1), 0)
    right = np.where(rightmost < m, rightmost - point + 1, np.inf)
    left = np.where(leftmost > -m, point - leftmost + 1, np.inf)
    distance = np.minimum(right, left)
    return np.where(np.isinf(distance), 0, distance)


def uses_to_card(actions: np.ndarray, reveals: np.ndarray) -> np.ndarray:
    """Uses in a row that reveal the next card of the nearest option, or 0 if all cards are revealed."""
    options = np.arange(simulation.OPTIONS[pairs.CARDS])
    fraction = simulation.DEFAULTS.minimum_fraction
    rounds = np.arange(1, actions.shape[1] + 1)[None, :, None]
    used = actions[:, :, None] == options
    uses, revealed = np.cumsum(used, 1), np.cumsum(used & reveals[:, :, None], 1)
    missing = np.ceil((fraction * (rounds + 1) - uses - 1) / (1 - fraction) - 1e-9)
    hidden = revealed < simulation.DIGIT_POSITIONS[pairs.CARDS]
    distance = np.where(hidden, np.maximum(missing, 0) + 1, np.inf).min(2)
    return np.where(np.isinf(distance), 0, distance)


def distance(policy: np.ndarray, pair: pairs.Pair) -> np.ndarray:
    """Distance to the next evidence, by learner and round."""
    recorded = simulation.simulate(policy, pair, LEARNERS, SEED, record_actions=True).actions
    actions, reveals = recorded % simulation.REVEALS, recorded >= simulation.REVEALS
    if pair.environment == pairs.WALK:
        return steps_to_digit(actions)
    if pair.environment == pairs.CARDS:
        return uses_to_card(actions, reveals)
    return unfamiliarity(actions)


def draw() -> None:
    """Draws the figure."""
    trained = evaluation.conditions(study.load("main"))
    rounds = np.arange(1, simulation.DEFAULTS.rounds + 1)
    figure, axes = plt.subplots(1, 4, figsize=(7.1, 2.35))
    for letter, panel, (pair, title, label) in zip(style.LETTERS, axes, PANELS, strict=False):
        for name, color in (
            ("copy", style.COPY),
            (simulation.ALL_REWARDS, style.ALL),
            ("R1", style.PURE_SATISFACTION),
        ):
            if name == "copy":
                policy = simulation.COPY_POLICY
            else:
                group = trained[pair, simulation.OBJECTIVES[name], 0.0]
                policy = study.select(group, study.STARTS)[0].policy
            values, thin = distance(policy, pair), name == "R1"
            if not thin:
                panel.plot(rounds, values[:SHOWN].T, c=color, lw=0.5, alpha=0.35)
            panel.plot(rounds, values.mean(0), c=color, lw=1.3 if thin else 3, ls="--" if thin else "-")
        panel.set(xlabel="Round", xlim=(1, len(rounds)))
        panel.set_ylabel(label, labelpad=2)
        style.panel_title(panel, letter, title)
    axes[0].text(12, 148, "Copy policy", fontsize=8)
    axes[0].text(158, 8, style.ALL_LABEL, fontsize=8, ha="right")
    axes[0].text(158, 45, f"{style.reward_label('R1')} (dashed)", fontsize=8, ha="right")
    figure.tight_layout(w_pad=0.7)
    style.save(figure, "evidence-distance")
