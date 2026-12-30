"""Evaluates the copy policy and the selected assistants, and stores the results in data/evaluation.npz.

Usage: python -m lul_experiments.evaluation --workers 16
"""

from __future__ import annotations

import argparse
import dataclasses
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from lul_experiments import pairs, simulation, study

EVALUATION = study.DATA / "evaluation.npz"
CURVE_ROUNDS = np.unique(np.geomspace(1, 10_000, 60).astype(int))
CURVE_OBJECTIVES = ("R1", "R1+R2", "R1+R3", "R2+R3", simulation.ALL_REWARDS)
CURVE_PARAMETERS = simulation.Parameters(rounds=10_000, late_rounds=100)
GROUPS = study.STARTS // study.GROUP_SIZE
DISTRIBUTION_ENVIRONMENTS = (pairs.EXCUSES, pairs.DOUBT, pairs.CARDS, pairs.WALK)
DISTRIBUTION_POLICIES = ("copy", "R1", "R2", "R3", "R2+R3", "R1+R2", "R1+R3", simulation.ALL_REWARDS)
DISTRIBUTION_PARAMETERS = simulation.Parameters(rounds=1000, late_rounds=100)
FINE_BETAS = np.geomspace(2, 80, 25)

Task = tuple[np.ndarray, pairs.Pair, int, int, simulation.Parameters, tuple[int, ...]]


def conditions(assistants: list[study.Assistant]) -> dict[tuple, list[study.Assistant]]:
    """Groups assistants by pair, weights, and varied value."""
    groups: dict[tuple, list[study.Assistant]] = {}
    for a in assistants:
        groups.setdefault((a.job.pair, a.job.weights, a.job.value), []).append(a)
    return groups


def _objective(name: str) -> tuple[float, ...]:
    return simulation.OBJECTIVES[name]


def _simulate(task: Task) -> simulation.Rollouts:
    return simulation.simulate(*task)


def evaluate(
    run_all: Callable[[Callable[[Task], simulation.Rollouts], list[Task]], list],
) -> dict[str, np.ndarray]:
    """Computes all arrays of the evaluation file.

    Args:
        run_all: Function applying `_simulate` to a list of tasks, for example in parallel.

    Returns:
        copy_gap: Late learning gap of the copy policy, for each pair.
        curve_rounds: The rounds of the curves.
        copy_curve: Gap of the copy policy in these rounds, for each pair.
        curves: The same for the selected assistants, by pair, objective, and group of starts.
        distribution: Late gap of each learner after 1,000 rounds, by environment and policy.
        copy_gap_by_parameter, copy_gap_by_beta: Gap of the copy policy along the two sweeps.
    """
    copy, defaults = simulation.COPY_POLICY, simulation.DEFAULTS
    trained = conditions(study.load("main")) | conditions(study.load("mixed_learners"))
    rounds = tuple(int(t) for t in CURVE_ROUNDS)

    copy_tasks = [(copy, p, 20_000, study.TEST_SEED, defaults, ()) for p in pairs.PAIRS]
    copy_curve_tasks = [(copy, p, 3000, 5 * 10**6, CURVE_PARAMETERS, rounds) for p in pairs.PAIRS]
    curve_tasks = [
        (a.policy, p, 1200, 5 * 10**6, CURVE_PARAMETERS, rounds)
        for p in pairs.PAIRS
        for o in CURVE_OBJECTIVES
        for a in study.select(trained[p, _objective(o), 0.0])
    ]
    distribution_tasks = []
    for environment in DISTRIBUTION_ENVIRONMENTS:
        sequential = environment in (pairs.EXCUSES, pairs.DOUBT)
        pair = pairs.Pair(environment, pairs.ONLY_LEARNER if sequential else pairs.ALL_RULES)
        for name in DISTRIBUTION_POLICIES:
            policy = copy
            if name != "copy":
                policy = study.select(trained[pair, _objective(name), 0.0], study.STARTS)[0].policy
            distribution_tasks.append((policy, pair, 12_000, 7 * 10**6, DISTRIBUTION_PARAMETERS, ()))
    parameter_tasks, beta_tasks = [], []
    for p in pairs.PAIRS:
        name, values = study.SWEEPS[p.environment]
        for value in values:
            parameters = dataclasses.replace(defaults, **{name: value})
            parameter_tasks.append((copy, p, 20_000, study.TEST_SEED, parameters, ()))
        for beta in FINE_BETAS:
            parameters = dataclasses.replace(defaults, beta=float(beta))
            beta_tasks.append((copy, p, 8000, study.TEST_SEED, parameters, ()))

    blocks = [copy_tasks, copy_curve_tasks, curve_tasks, distribution_tasks, parameter_tasks, beta_tasks]
    results = iter(run_all(_simulate, [task for block in blocks for task in block]))
    gaps, copy_curves, curves, distributions, by_parameter, by_beta = (
        [next(results) for _ in block] for block in blocks
    )
    n = len(pairs.PAIRS)
    return {
        "copy_gap": np.array([r.gap for r in gaps]),
        "curve_rounds": CURVE_ROUNDS,
        "copy_curve": np.array([r.gap_by_round for r in copy_curves]),
        "curves": np.array([r.gap_by_round for r in curves]).reshape(n, len(CURVE_OBJECTIVES), GROUPS, -1),
        "distribution": np.array([r.gap_by_learner for r in distributions]).reshape(
            len(DISTRIBUTION_ENVIRONMENTS), len(DISTRIBUTION_POLICIES), -1
        ),
        "copy_gap_by_parameter": np.array([r.gap for r in by_parameter]).reshape(n, -1),
        "copy_gap_by_beta": np.array([r.gap for r in by_beta]).reshape(n, -1),
    }


def load() -> dict[str, np.ndarray]:
    """Reads the evaluation file."""
    with np.load(EVALUATION) as file:
        return dict(file)


def main() -> None:
    """Computes and stores the evaluation."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--workers", type=int, default=None, help="number of processes (default: all cores)")
    arguments = parser.parse_args()
    simulation.simulate(simulation.COPY_POLICY, pairs.PAIRS[0], 1, 0)  # compile before the processes start
    with ProcessPoolExecutor(arguments.workers) as pool:
        results = evaluate(lambda function, tasks: list(pool.map(function, tasks)))
    np.savez_compressed(EVALUATION, **results)


if __name__ == "__main__":
    main()
