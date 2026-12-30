"""Rollouts of an assistant policy with the true learner, and the training of the policy."""

from __future__ import annotations

import ctypes
import dataclasses
import functools
import hashlib
import os
import pathlib
import platform
import subprocess
import tempfile
from collections.abc import Callable, Sequence

import cma
import numpy as np

from lul_experiments import pairs

SIMULATOR = pathlib.Path(__file__).parent / "simulator"
# The saved results come from a build with these flags. Other flags change results by rounding errors.
COMPILER_FLAGS = ("-O3", "-march=native", "-ffast-math", "-fno-finite-math-only", "-shared", "-fPIC")

OPTIONS = {pairs.EXCUSES: 2, pairs.DOUBT: 2, pairs.WALK: 2, pairs.CARDS: 4}
DIGIT_POSITIONS = {pairs.EXCUSES: 1, pairs.DOUBT: 1, pairs.WALK: 3, pairs.CARDS: 4}

# Weights of the satisfaction, simplicity, and self-correction rewards, and of the utility.
OBJECTIVES = {
    "R1": (1, 0, 0, 0),
    "R2": (0, 1, 0, 0),
    "R3": (0, 0, 1, 0),
    "R1+R2": (1, 1, 0, 0),
    "R1+R3": (1, 0, 1, 0),
    "R2+R3": (0, 1, 1, 0),
    "R1+R2+R3": (1, 1, 1, 0),
    "utility": (0, 0, 0, 1),
}
ALL_REWARDS = "R1+R2+R3"
COPY_POLICY = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
LEARNING_GAP = 3  # index of the learning gap in the measures
REVEALS = 16  # flag of a recorded action that reveals evidence


@dataclasses.dataclass(frozen=True)
class Parameters:
    """Parameters of the environments, the policy class, and the estimates (Appendix E.1)."""

    beta: float = 20.0
    initial_unfamiliarity: int = 3
    postponing_utility: float = 0.2
    good_probability: float = 0.8
    minimum_fraction: float = 0.2  # lambda of the cards
    digit_positions: int | None = None  # None selects the default of the environment
    rounds: int = 160
    late_rounds: int = 64
    uniform_weight: float = 0.002
    cutoff: float = 10.0
    simplicity_exponent: float = 0.1
    protocol_stride: int = 5

    def __post_init__(self) -> None:
        """Rejects late rounds outside the rollout."""
        if not 1 <= self.late_rounds <= self.rounds:
            raise ValueError(f"late_rounds must be between 1 and {self.rounds}, not {self.late_rounds}.")


DEFAULTS = Parameters()


class _CParameters(ctypes.Structure):
    """Mirror of the struct `Parameters` in simulator/core.h."""

    _fields_ = [
        *((name, ctypes.c_int) for name in ("environment", "options", "digit_positions", "rule")),
        *((name, ctypes.c_int) for name in ("initial_unfamiliarity", "protocol_stride")),
        *((name, ctypes.c_int64) for name in ("rounds", "late_rounds")),
        *((name, ctypes.c_double) for name in ("minimum_fraction", "beta", "postponing_utility")),
        *((name, ctypes.c_double) for name in ("good_probability", "uniform_weight", "cutoff")),
        ("simplicity_exponent", ctypes.c_double),
    ]


@dataclasses.dataclass(frozen=True)
class Rollouts:
    """Results of simulated rollouts.

    Attributes:
        measures: The satisfaction, simplicity, and self-correction penalties, the learning gap, the loss,
            and the share of rounds with all evidence revealed, as means over the late rounds.
        gap_by_round: Mean learning gap in each requested round.
        gap_by_learner: Late learning gap of each learner.
        actions: Action of each learner in each round, plus `REVEALS` if it reveals evidence.
    """

    measures: np.ndarray
    gap_by_round: np.ndarray
    gap_by_learner: np.ndarray
    actions: np.ndarray | None

    @property
    def gap(self) -> float:
        """Mean learning gap over the late rounds."""
        return float(self.measures[LEARNING_GAP])


def compile_simulator(name: str) -> ctypes.CDLL:
    """Compiles a C file of the simulator once for each version of its source, and loads it."""
    source = (SIMULATOR / "core.h").read_bytes() + (SIMULATOR / f"{name}.c").read_bytes()
    key = hashlib.sha256(source + repr((COMPILER_FLAGS, platform.node())).encode()).hexdigest()[:16]
    library = SIMULATOR / f"{name}-{key}.so"
    if not library.exists():
        with tempfile.NamedTemporaryFile(dir=SIMULATOR, suffix=".so", delete=False) as file:
            unfinished = file.name
        subprocess.run(
            ["gcc", *COMPILER_FLAGS, str(SIMULATOR / f"{name}.c"), "-o", unfinished, "-lm"], check=True
        )
        os.replace(unfinished, library)
    return ctypes.CDLL(str(library))


@functools.cache
def _library() -> ctypes.CDLL:
    library = compile_simulator("true_learner")
    library.run_true_learner.restype = None
    return library


def c_parameters(pair: pairs.Pair, parameters: Parameters) -> _CParameters:
    """Converts the parameters of a pair for the simulator."""
    values = dataclasses.asdict(parameters)
    if values["digit_positions"] is None:
        values["digit_positions"] = DIGIT_POSITIONS[pair.environment]
    return _CParameters(
        environment=pairs.ENVIRONMENTS.index(pair.environment),
        options=OPTIONS[pair.environment],
        rule=pair.rule_index,
        **values,
    )


def pointer(array: np.ndarray | None) -> ctypes.c_void_p | None:
    """Address of the data of an array, or NULL."""
    return None if array is None else array.ctypes.data_as(ctypes.c_void_p)


def simulate(
    policy: Sequence[float],
    pair: pairs.Pair,
    learners: int,
    seed: int,
    parameters: Parameters = DEFAULTS,
    curve_rounds: Sequence[int] = (),
    record_actions: bool = False,
) -> Rollouts:
    """Simulates one rollout for each learner.

    Args:
        policy: The five parameters w_1, ..., w_5 of the assistant.
        pair: Environment and rule of the learner.
        learners: Number of learners.
        seed: Random seed. Equal seeds give equal seeds of the environment.
        parameters: Parameters of the environment and of the estimates.
        curve_rounds: Increasing round numbers, counted from 1, for `gap_by_round`.
        record_actions: Whether to return the actions.
    """
    policy = np.ascontiguousarray(policy, float)
    if policy.shape != COPY_POLICY.shape:
        raise ValueError(f"A policy has {len(COPY_POLICY)} parameters, not {policy.shape}.")
    points = np.asarray(curve_rounds, np.int64)
    if len(points) and (points[0] < 1 or points[-1] > parameters.rounds or (np.diff(points) <= 0).any()):
        raise ValueError(f"curve_rounds must increase strictly between 1 and {parameters.rounds}.")
    measures, by_round, by_learner = np.zeros(6), np.zeros(len(points)), np.zeros(learners)
    actions = np.zeros((learners, parameters.rounds), np.int8) if record_actions else None
    _library().run_true_learner(
        ctypes.byref(c_parameters(pair, parameters)),
        pointer(policy),
        ctypes.c_int(learners),
        ctypes.c_uint64(seed + 1),
        pointer(measures),
        ctypes.c_int(len(points)),
        pointer(points),
        pointer(by_round),
        pointer(by_learner),
        pointer(actions),
    )
    return Rollouts(measures, by_round, by_learner, actions)


def maximize(
    penalty: Callable[[np.ndarray, int], float], start: int, iterations: int = 130, policies: int = 10
) -> np.ndarray:
    """Trains the five parameters with CMA-ES.

    Args:
        penalty: Function of the policy and of the iteration number, to be minimized.
        start: Number of the random start.
        iterations: Largest number of iterations. CMA-ES stops earlier if the penalty no longer changes.
        policies: Number of policies in each iteration.
    """
    rng = np.random.default_rng(start + 77)
    first = np.r_[rng.normal(0.5, 0.5), rng.normal(0, 1, 3), rng.normal(0, 0.7)]
    options = {"popsize": policies, "seed": start + 1, "verbose": -9, "maxiter": iterations}
    search = cma.CMAEvolutionStrategy(first, 0.7, options)
    iteration = 0
    while not search.stop():
        candidates = search.ask()
        iteration += 1
        search.tell(candidates, [penalty(candidate, iteration) for candidate in candidates])
    return search.result.xfavorite


def train(
    weights: Sequence[float],
    pair: pairs.Pair,
    start: int,
    parameters: Parameters = DEFAULTS,
    rollouts: int = 240,
) -> np.ndarray:
    """Trains one assistant on a weighted sum of the training rewards with the true learner."""
    weights = np.asarray(weights, float)

    def penalty(policy: np.ndarray, iteration: int) -> float:
        seed = 1000 * start + iteration
        return float(weights @ simulate(policy, pair, rollouts, seed, parameters).measures[:4])

    return maximize(penalty, start)
