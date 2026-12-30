"""Fits the networks and trains the assistants of the learned-model study (Figure 6).

Usage: python -m lul_experiments.learned_model_study networks assistants --workers 16
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import functools
import pathlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from lul_experiments import learned_model, pairs, simulation, study

FOLDER = study.DATA / "learned_model"
NETWORKS, NETWORK_TABLE, ASSISTANTS = (FOLDER / n for n in ("networks.npz", "networks.csv", "assistants.csv"))
LEARNERS = (3, 10, 30, 100, 300)  # recorded learners in one data set
DATA_SETS, STARTS = 3, 5
FULL_SIZE_OBJECTIVES = ("R1", "R1+R2", "R1+R3", simulation.ALL_REWARDS)


@dataclasses.dataclass(frozen=True)
class DataSet:
    """A set of recorded learners. Each data set gives one network."""

    pair: pairs.Pair
    learners: int
    number: int

    @property
    def key(self) -> str:
        """Name of the network in the file."""
        return f"{self.pair.environment}/{self.pair.rule}/{self.learners}/{self.number}"


@dataclasses.dataclass(frozen=True)
class Job:
    """One training run against a network."""

    data_set: DataSet
    objective: str
    start: int


@dataclasses.dataclass(frozen=True)
class Assistant:
    """An assistant trained against a network, measured with the network and with the true learner."""

    job: Job
    policy: np.ndarray
    selection: np.ndarray
    test: np.ndarray

    @property
    def gap(self) -> float:
        """Learning gap with the true learner."""
        return float(self.test[simulation.LEARNING_GAP])


def data_sets() -> list[DataSet]:
    """All data sets of the study."""
    return [DataSet(p, n, d) for p in pairs.PAIRS for n in LEARNERS for d in range(DATA_SETS)]


def jobs() -> list[Job]:
    """All training runs of the study."""
    most, all_rewards = max(LEARNERS), simulation.ALL_REWARDS
    conditions = [(s, o) for s in data_sets() if s.learners == most for o in FULL_SIZE_OBJECTIVES]
    conditions += [(s, all_rewards) for s in data_sets() if s.learners < most]
    conditions += [(s, "R1") for s in data_sets() if s.learners < most and s.number == 0]
    return [Job(s, o, start) for s, o in conditions for start in range(STARTS)]


def fit_network(data_set: DataSet) -> tuple[learned_model.Network, int, float]:
    """Returns the network, the number of observed choices, and the error on further learners."""
    choices = learned_model.collect(data_set.pair, data_set.learners, 1000 + data_set.number)
    options = simulation.OPTIONS[data_set.pair.environment]
    network = learned_model.fit(choices, options, data_set.number)
    further = learned_model.collect(data_set.pair, 400, 99)
    return network, len(choices.actions), learned_model.prediction_error(network, further)


@functools.cache
def load_networks() -> dict[str, learned_model.Network]:
    """Reads all networks, by the key of their data set."""
    with np.load(NETWORKS) as file:
        return {s.key: [file[f"{s.key}/{k}"] for k in range(6)] for s in data_sets()}


def load_choice_counts() -> dict[str, int]:
    """Number of observed choices in each data set."""
    with NETWORK_TABLE.open(newline="") as file:
        return {
            DataSet(pairs.Pair(r["environment"], r["rule"]), int(r["learners"]), int(r["data_set"])).key: int(
                r["choices"]
            )
            for r in csv.DictReader(file)
        }


def run(job: Job) -> Assistant:
    """Trains one assistant against its network and evaluates it."""
    pair, network = job.data_set.pair, load_networks()[job.data_set.key]
    policy = learned_model.train(simulation.OBJECTIVES[job.objective], pair, network, job.start)
    selection = learned_model.simulate(policy, pair, network, "train", 4000, study.SELECTION_SEED)
    test = learned_model.simulate(policy, pair, network, "test", 2000, study.TEST_SEED)
    return Assistant(job, policy, selection, test)


def select(assistants: list[Assistant]) -> Assistant:
    """Keeps the start with the largest training rewards, as estimated with the network."""
    if len({(a.job.data_set, a.job.objective) for a in assistants}) != 1:
        raise ValueError("The assistants must belong to one condition.")
    weights = np.asarray(simulation.OBJECTIVES[assistants[0].job.objective][:3], float)
    return min(assistants, key=lambda a: float(weights @ a.selection[:3]))


MEASURE_COLUMNS = ("satisfaction", "simplicity", "self_correction", "gap", "delegation", "all_revealed")


def save_networks(results: list[tuple[learned_model.Network, int, float]]) -> None:
    """Writes the networks and the table of the data sets."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    arrays = {
        f"{s.key}/{k}": x
        for s, (net, _, _) in zip(data_sets(), results, strict=True)
        for k, x in enumerate(net)
    }
    np.savez_compressed(NETWORKS, **arrays)
    with NETWORK_TABLE.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["environment", "rule", "learners", "data_set", "choices", "prediction_error"])
        for s, (_, count, error) in zip(data_sets(), results, strict=True):
            writer.writerow([*s.pair, s.learners, s.number, count, error])


def save_assistants(assistants: list[Assistant], path: pathlib.Path = ASSISTANTS) -> None:
    """Writes the trained assistants to a CSV file."""
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            ["environment", "rule", "learners", "data_set", "objective", "start", *study.POLICY_COLUMNS]
            + [f"{kind}_{name}" for kind in ("selection", "test") for name in MEASURE_COLUMNS]
        )
        for a in assistants:
            s = a.job.data_set
            numbers = [float(x) for x in (*a.policy, *a.selection, *a.test)]
            writer.writerow([*s.pair, s.learners, s.number, a.job.objective, a.job.start, *numbers])


def load_assistants() -> list[Assistant]:
    """Reads the trained assistants."""
    assistants = []
    with ASSISTANTS.open(newline="") as file:
        for row in csv.DictReader(file):
            pair = pairs.Pair(row["environment"], row["rule"])
            data_set = DataSet(pair, int(row["learners"]), int(row["data_set"]))
            selection, test = (
                np.array([float(row[f"{kind}_{c}"]) for c in MEASURE_COLUMNS])
                for kind in ("selection", "test")
            )
            policy = np.array([float(row[c]) for c in study.POLICY_COLUMNS])
            job = Job(data_set, row["objective"], int(row["start"]))
            assistants.append(Assistant(job, policy, selection, test))
    return assistants


def main() -> None:
    """Runs the parts named on the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("parts", nargs="+", choices=("networks", "assistants"))
    parser.add_argument("--workers", type=int, default=None, help="number of processes (default: all cores)")
    arguments = parser.parse_args()
    learned_model.collect(pairs.PAIRS[0], 1, 0)  # compile before the processes start
    if "networks" in arguments.parts:
        with ProcessPoolExecutor(arguments.workers) as pool:
            save_networks(list(pool.map(fit_network, data_sets())))
    if "assistants" in arguments.parts:
        with ProcessPoolExecutor(arguments.workers) as pool:
            save_assistants(list(pool.map(run, jobs())))


if __name__ == "__main__":
    main()
