"""Trains the assistants of all studies with the true learner, and stores them in data/training/.

Usage: python -m lul_experiments.study main mixed_learners --workers 16
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import pathlib
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from lul_experiments import pairs, simulation

DATA = pathlib.Path(__file__).parents[1] / "data"
STARTS, GROUP_SIZE = 25, 5  # a study with 25 starts has five groups of five
SELECTION_SEED, TEST_SEED = 2 * 10**6, 10**6
EVALUATION_LEARNERS = 4000

BETAS = (2.0, 5.0, 10.0, 20.0, 40.0, 80.0)
SWEEPS = {
    pairs.EXCUSES: ("initial_unfamiliarity", (1, 2, 3, 5, 8, 12)),
    pairs.DOUBT: ("initial_unfamiliarity", (1, 2, 3, 5, 8, 12)),
    pairs.WALK: ("digit_positions", (1, 2, 3, 4, 5, 6)),
    pairs.CARDS: ("minimum_fraction", (0.0, 0.05, 0.1, 0.2, 0.3, 0.4)),
}
SWEEP_OBJECTIVES = ("R1", "R1+R2", "R1+R3", simulation.ALL_REWARDS)
WEIGHT_STEPS = 6  # the triangles have 7 hexagons on each side

POLICY_COLUMNS = tuple(f"w{k}" for k in range(1, 6))
MEASURE_COLUMNS = ("satisfaction", "simplicity", "self_correction", "gap", "loss", "all_revealed")
WEIGHT_COLUMNS = ("weight_R1", "weight_R2", "weight_R3", "weight_utility")


@dataclasses.dataclass(frozen=True)
class Job:
    """One training run. An empty `parameter` means that all parameters have their defaults."""

    pair: pairs.Pair
    weights: tuple[float, ...]
    start: int
    parameter: str = ""
    value: float = 0.0

    @property
    def parameters(self) -> simulation.Parameters:
        """Parameters of the simulation."""
        changes = {self.parameter: self.value} if self.parameter else {}
        return dataclasses.replace(simulation.DEFAULTS, **changes)


@dataclasses.dataclass(frozen=True)
class Assistant:
    """A trained assistant, with its measures on the selection rollouts and on the test rollouts."""

    job: Job
    policy: np.ndarray
    selection: np.ndarray
    test: np.ndarray

    @property
    def gap(self) -> float:
        """Learning gap on the test rollouts."""
        return float(self.test[simulation.LEARNING_GAP])


def main_jobs(chosen_pairs: Iterable[pairs.Pair] = pairs.PAIRS) -> list[Job]:
    """All sets of training rewards for each pair, with 25 starts (Figures 3, 4 and 7)."""
    objectives = simulation.OBJECTIVES.values()
    return [Job(p, w, s) for p in chosen_pairs for w in objectives for s in range(STARTS)]


def mixed_learners_jobs() -> list[Job]:
    """One assistant for the learners of all rules (Figure 3(d) and (e))."""
    return main_jobs(pairs.Pair(e, pairs.ALL_RULES) for e in (pairs.WALK, pairs.CARDS))


def weights_jobs() -> list[Job]:
    """Different weights of the training rewards, with the sum three (Figure 5)."""
    n = WEIGHT_STEPS
    weights = [(3 * i / n, 3 * j / n, 3 * (n - i - j) / n, 0) for i in range(n + 1) for j in range(n + 1 - i)]
    return [Job(p, w, s) for p in pairs.PAIRS for w in weights for s in range(GROUP_SIZE)]


def _sweep_jobs(sweep: Callable[[pairs.Pair], tuple[str, Sequence[float]]]) -> list[Job]:
    return [
        Job(p, simulation.OBJECTIVES[o], s, sweep(p)[0], value)
        for p in pairs.PAIRS
        for value in sweep(p)[1]
        for o in SWEEP_OBJECTIVES
        for s in range(GROUP_SIZE)
    ]


def parameters_jobs() -> list[Job]:
    """One varied parameter for each environment (Figure 8)."""
    return _sweep_jobs(lambda pair: SWEEPS[pair.environment])


def inverse_temperature_jobs() -> list[Job]:
    """Different inverse temperatures (Figure 9)."""
    return _sweep_jobs(lambda pair: ("beta", BETAS))


def further_starts_jobs() -> list[Job]:
    """Forty further starts for a set of weights with many failed starts (Result 4)."""
    return [Job(pairs.Pair(pairs.WALK, "random"), (2, 0.5, 0.5, 0), s) for s in range(5, 45)]


STUDIES: dict[str, Callable[[], list[Job]]] = {
    "main": main_jobs,
    "mixed_learners": mixed_learners_jobs,
    "weights": weights_jobs,
    "parameters": parameters_jobs,
    "inverse_temperature": inverse_temperature_jobs,
    "further_starts": further_starts_jobs,
}


def measure(policy: np.ndarray, job: Job, seed: int) -> np.ndarray:
    """Measures of a trained policy on new rollouts."""
    return simulation.simulate(policy, job.pair, EVALUATION_LEARNERS, seed, job.parameters).measures


def run(job: Job) -> Assistant:
    """Trains one assistant and evaluates it."""
    policy = simulation.train(job.weights, job.pair, job.start, job.parameters)
    return Assistant(job, policy, measure(policy, job, SELECTION_SEED), measure(policy, job, TEST_SEED))


def select(assistants: Iterable[Assistant], group_size: int = GROUP_SIZE) -> list[Assistant]:
    """Keeps the assistant with the largest training rewards in each group of starts.

    The assistants must share their pair, weights, and parameters. The learning gap has no effect on the
    selection, unless the assistants are trained on the utility.
    """
    ordered = sorted(assistants, key=lambda a: a.job.start)
    if not ordered:
        raise ValueError("There are no assistants to select from.")
    if len({dataclasses.replace(a.job, start=0) for a in ordered}) > 1:
        raise ValueError("The assistants belong to different conditions.")
    weights = np.asarray(ordered[0].job.weights, float)
    groups = [ordered[i : i + group_size] for i in range(0, len(ordered), group_size)]
    return [min(group, key=lambda a: float(weights @ a.selection[:4])) for group in groups]


def save(assistants: Iterable[Assistant], path: pathlib.Path) -> None:
    """Writes assistants to a CSV file, without loss of precision."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            ["environment", "rule", *WEIGHT_COLUMNS, "start", "parameter", "value", *POLICY_COLUMNS]
            + [f"{kind}_{name}" for kind in ("selection", "test") for name in MEASURE_COLUMNS]
        )
        for a in assistants:
            numbers = [float(x) for x in (*a.policy, *a.selection, *a.test)]
            job = a.job
            value = float(job.value) if job.parameter else ""
            weights = [float(w) for w in job.weights]
            writer.writerow([*job.pair, *weights, job.start, job.parameter, value, *numbers])


def load(study: str) -> list[Assistant]:
    """Reads the assistants of a study."""
    assistants = []
    with (DATA / "training" / f"{study}.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            value = float(row["value"]) if row["parameter"] else 0.0
            if row["parameter"] in ("initial_unfamiliarity", "digit_positions"):
                value = int(value)
            job = Job(
                pair=pairs.Pair(row["environment"], row["rule"]),
                weights=tuple(float(row[c]) for c in WEIGHT_COLUMNS),
                start=int(row["start"]),
                parameter=row["parameter"],
                value=value,
            )
            policy = np.array([float(row[c]) for c in POLICY_COLUMNS])
            selection, test = (
                np.array([float(row[f"{kind}_{c}"]) for c in MEASURE_COLUMNS])
                for kind in ("selection", "test")
            )
            assistants.append(Assistant(job, policy, selection, test))
    return assistants


def main() -> None:
    """Runs the studies named on the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("studies", nargs="+", choices=STUDIES)
    parser.add_argument("--workers", type=int, default=None, help="number of processes (default: all cores)")
    arguments = parser.parse_args()
    simulation.simulate(simulation.COPY_POLICY, pairs.PAIRS[0], 1, 0)  # compile before the processes start
    for study in arguments.studies:
        begin, jobs = time.time(), STUDIES[study]()
        with ProcessPoolExecutor(arguments.workers) as pool:
            assistants = list(pool.map(run, jobs))
        save(assistants, DATA / "training" / f"{study}.csv")
        print(f"{study}: {len(jobs)} assistants in {time.time() - begin:.0f} s", flush=True)


if __name__ == "__main__":
    main()
