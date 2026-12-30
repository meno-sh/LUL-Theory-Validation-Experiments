"""Prints the numbers of Section 7.3 and Appendix E from the saved data.

Usage: python -m lul_experiments.summary
"""

from __future__ import annotations

import numpy as np

from lul_experiments import evaluation, pairs, simulation, study
from lul_experiments.figures import learned_model, reward_weights

CLOSED = 0.1  # an assistant succeeds if at most 10% of the gap of the copy policy remains
ALL = simulation.ALL_REWARDS


def main_study() -> dict[str, float]:
    """Relative gaps and success counts of the main study (Result 1)."""
    copy = dict(zip(pairs.PAIRS, evaluation.load()["copy_gap"], strict=True))
    trained = evaluation.conditions(study.load("main"))
    bandits = pairs.WALK_PAIRS + pairs.CARD_PAIRS

    def medians(objective: str) -> list[float]:
        groups = (trained[p, simulation.OBJECTIVES[objective], 0.0] for p in pairs.PAIRS)
        return [
            np.median([a.gap for a in study.select(g)]) / copy[p]
            for p, g in zip(pairs.PAIRS, groups, strict=True)
        ]

    def successes(objective: str, chosen: tuple[pairs.Pair, ...], group_size: int) -> int:
        weights = simulation.OBJECTIVES[objective]
        selected = (a for p in chosen for a in study.select(trained[p, weights, 0.0], group_size))
        return sum(a.gap < CLOSED * copy[a.job.pair] for a in selected)

    return {
        "largest relative gap, all rewards": max(medians(ALL)),
        "smallest relative gap, R1": min(medians("R1")),
        "largest relative gap, R1": max(medians("R1")),
        "successful starts of 325, all rewards": successes(ALL, pairs.PAIRS, 1),
        "successful groups of 65, all rewards": successes(ALL, pairs.PAIRS, study.GROUP_SIZE),
        "successful bandit starts of 275, all rewards": successes(ALL, bandits, 1),
        "successful bandit starts of 275, R1+R2": successes("R1+R2", bandits, 1),
        "successful bandit starts of 275, R1+R3": successes("R1+R3", bandits, 1),
    }


def distribution() -> dict[str, float]:
    """Share of learners with a gap above 0.1 (Result 2)."""
    gaps = evaluation.load()["distribution"]
    row = evaluation.DISTRIBUTION_POLICIES.index
    names = evaluation.DISTRIBUTION_ENVIRONMENTS
    shares = {
        f"share with a large gap, copy policy, {n}": (g[row("copy")] > 0.1).mean()
        for n, g in zip(names, gaps, strict=True)
    }
    return shares | {"largest gap of one learner, all rewards": gaps[:, row(ALL)].max()}


def curves() -> dict[str, float]:
    """Times of the cost and of the benefit (Result 3)."""
    results = evaluation.load()
    rounds, copy_gap = results["curve_rounds"], results["copy_gap"][:, None]
    best = np.median(results["curves"][:, evaluation.CURVE_OBJECTIVES.index(ALL)], 1) / copy_gap
    copy = results["copy_curve"] / copy_gap
    if (best[:, -1] >= CLOSED).any():
        raise ValueError("The assistants with all rewards do not close the gap for all pairs.")
    # First recorded round after which the gap stays closed.
    last_above = [rounds[np.flatnonzero(np.r_[True, b >= CLOSED])[-1]] for b in best]
    worse = np.r_[0, rounds[(best > 1.05 * copy).any(0)]]
    return {
        "smallest remaining gap of the copy policy after 10,000 rounds": copy[:, -1].min(),
        "round after which less than 10% remains, all rewards": max(last_above),
        "last round with a larger gap than the copy policy": worse.max(),
    }


def weights() -> dict[str, float]:
    """Sets of weights that close the gap for all pairs (Result 4)."""
    gaps = reward_weights.relative_gaps()
    worst = {w: max(gaps[p, w] for p in pairs.PAIRS) for _, w in gaps}
    interior = [w for w in worst if min(w[:3]) > 0]
    copy = dict(zip(pairs.PAIRS, evaluation.load()["copy_gap"], strict=True))
    walk = copy[pairs.Pair(pairs.WALK, "random")]

    def successful_starts(chosen: tuple[float, ...]) -> int:
        assistants = [a for a in study.load("weights") if a.job.weights == chosen]
        return sum(a.gap < CLOSED * copy[a.job.pair] for a in assistants)

    return {
        "sets with three positive weights": len(interior),
        "of these, successful for all pairs": sum(worst[w] < CLOSED for w in interior),
        "other sets, successful for all pairs": sum(worst[w] < CLOSED for w in worst if w not in interior),
        "successful starts of 65, equal weights": successful_starts((1, 1, 1, 0)),
        "successful starts of 65, four times the weight on R1": successful_starts((2, 0.5, 0.5, 0)),
        "successful further starts of 40": sum(a.gap < CLOSED * walk for a in study.load("further_starts")),
    }


def sweeps() -> dict[str, float]:
    """Largest gap with all three rewards in Figures 7 and 8."""
    gaps = [
        study.select(group)[0].gap
        for name in ("parameters", "inverse_temperature")
        for (_, w, _), group in evaluation.conditions(study.load(name)).items()
        if w == simulation.OBJECTIVES[ALL]
    ]
    return {"points in the two sweeps": len(gaps), "largest gap in the sweeps, all rewards": max(gaps)}


def learned() -> dict[str, float]:
    """Results with a network in the place of the learner (Result 5)."""
    gaps = learned_model.relative_gaps()
    full, small = ([gaps[p, ALL, n] for p in pairs.PAIRS] for n in (300, 3))
    return {
        "median relative gap, 24,000 choices": np.median([np.median(g) for g in full]),
        "largest relative gap in one data set, 24,000 choices": max(g.max() for g in full),
        "pairs worse than the copy policy, 250 choices": sum(np.median(g) > 1 for g in small),
    }


def main() -> None:
    """Prints all numbers."""
    for part in (main_study, distribution, curves, weights, sweeps, learned):
        for name, value in part().items():
            print(f"{name}: {value:.4g}")


if __name__ == "__main__":
    main()
