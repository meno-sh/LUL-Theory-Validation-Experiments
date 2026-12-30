"""A network as the model of the learner: its training data, its fit, and training against it."""

from __future__ import annotations

import ctypes
import dataclasses
import functools
from collections.abc import Sequence

import numpy as np

from lul_experiments import pairs, simulation

HIDDEN = 32
MAX_INPUTS = 64
MODES = {"train": 1, "test": 2}  # values of the enum in simulator/learned_model.c
EXPLORATION = dataclasses.replace(simulation.DEFAULTS, uniform_weight=0.02)


@dataclasses.dataclass(frozen=True)
class Choices:
    """Delegated choices of learners, one row for each choice.

    Attributes:
        inputs: Inputs of the network at the history before the choice.
        actions: The chosen options.
        responses: The true response distributions. The fit does not use them.
    """

    inputs: np.ndarray
    actions: np.ndarray
    responses: np.ndarray


Network = list[np.ndarray]  # bias and weights of the first, second, and output layer


@functools.cache
def _library() -> ctypes.CDLL:
    library = simulation.compile_simulator("learned_model")
    library.run_learned_model.restype = None
    library.collect_choices.restype = ctypes.c_int64
    return library


def collect(pair: pairs.Pair, learners: int, seed: int) -> Choices:
    """Records the choices of learners paired with an exploring assistant."""
    options, most = simulation.OPTIONS[pair.environment], learners * EXPLORATION.rounds
    inputs = np.zeros(most * MAX_INPUTS, np.float32)
    actions, responses = np.zeros(most, np.int8), np.zeros(most * options, np.float32)
    size = ctypes.c_int()
    count = _library().collect_choices(
        ctypes.byref(simulation.c_parameters(pair, EXPLORATION)),
        ctypes.c_int(learners),
        ctypes.c_uint64(seed + 1),
        *(simulation.pointer(array) for array in (inputs, actions, responses)),
        ctypes.byref(size),
    )
    return Choices(
        inputs[: count * size.value].reshape(count, size.value).copy(),
        actions[:count].copy(),
        responses[: count * options].reshape(count, options).copy(),
    )


def forward(network: Network, inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Activations of the two hidden layers, and the predicted response distributions."""
    bias1, weights1, bias2, weights2, bias3, weights3 = network
    first = np.maximum(inputs @ weights1 + bias1, 0)
    second = np.maximum(first @ weights2 + bias2, 0)
    logits = second @ weights3 + bias3
    p = np.exp(logits - logits.max(1, keepdims=True))
    return first, second, p / p.sum(1, keepdims=True)


def cross_entropy(network: Network, inputs: np.ndarray, actions: np.ndarray) -> float:
    """Mean cross-entropy of the observed choices."""
    p = forward(network, inputs)[2]
    return float(-np.log(p[np.arange(len(actions)), actions] + 1e-12).mean())


def _gradient(network: Network, inputs: np.ndarray, actions: np.ndarray) -> Network:
    first, second, p = forward(network, inputs)
    error = p.copy()
    error[np.arange(len(actions)), actions] -= 1
    error /= len(actions)
    error2 = (error @ network[5].T) * (second > 0)
    error1 = (error2 @ network[3].T) * (first > 0)
    return [error1.sum(0), inputs.T @ error1, error2.sum(0), first.T @ error2, error.sum(0), second.T @ error]


def fit(
    choices: Choices, options: int, seed: int, steps: int = 6000, batch: int = 512, rate: float = 3e-3
) -> Network:
    """Fits a network to the observed choices with the cross-entropy loss and the Adam optimizer.

    The function holds out 10% of the choices and returns the network with the smallest loss on them.
    """
    rng = np.random.default_rng(seed)

    def initial(rows: int, columns: int) -> np.ndarray:
        return rng.normal(0, np.sqrt(2 / rows), (rows, columns)).astype(np.float32)

    size = choices.inputs.shape[1]
    network = [
        np.zeros(HIDDEN, np.float32),
        initial(size, HIDDEN),
        np.zeros(HIDDEN, np.float32),
        initial(HIDDEN, HIDDEN),
        np.zeros(options, np.float32),
        initial(HIDDEN, options) * 0.1,
    ]
    mean, square = [0 * x for x in network], [0 * x for x in network]
    held_out = rng.random(len(choices.inputs)) < 0.1
    validation = choices.inputs[held_out][:20_000], choices.actions[held_out][:20_000]
    inputs, actions = choices.inputs[~held_out], choices.actions[~held_out]
    best_loss, best = np.inf, network
    for step in range(1, steps + 1):
        rows = rng.integers(0, len(inputs), batch)
        gradient = _gradient(network, inputs[rows], actions[rows])
        step_rate = rate * min(1, 2 * (1 - step / steps) + 0.01)
        for k, g in enumerate(gradient):
            mean[k] = 0.9 * mean[k] + 0.1 * g
            square[k] = 0.999 * square[k] + 0.001 * g**2
            corrected = np.sqrt(square[k] / (1 - 0.999**step)) + 1e-8
            network[k] = network[k] - step_rate * (mean[k] / (1 - 0.9**step)) / corrected
        if step % 250 == 0:
            loss = cross_entropy(network, *validation)
            if loss < best_loss:
                best_loss, best = loss, [x.copy() for x in network]
    return best


def prediction_error(network: Network, choices: Choices) -> float:
    """Mean total variation distance between the predicted and the true response distributions."""
    return float((abs(forward(network, choices.inputs)[2] - choices.responses).sum(1) / 2).mean())


def simulate(
    policy: Sequence[float], pair: pairs.Pair, network: Network, mode: str, learners: int, seed: int
) -> np.ndarray:
    """Simulates an assistant that sees only the predictions of the network.

    Args:
        policy: The five parameters of the assistant.
        pair: Environment and rule of the true learner.
        network: Model of the learner.
        mode: "train" if the network also makes the choices, or "test" if the true learner makes them.
        learners: Number of learners, with one rollout each.
        seed: Random seed.

    Returns:
        The three penalties, the learning gap, the mean delegation probability, and the share of rounds
        with all evidence revealed. In the mode "train", the learning gap also refers to the network.
    """
    policy = np.ascontiguousarray(policy, float)
    numbers = np.concatenate([np.ravel(x) for x in network]).astype(float)
    measures = np.zeros(6)
    _library().run_learned_model(
        ctypes.byref(simulation.c_parameters(pair, simulation.DEFAULTS)),
        simulation.pointer(numbers),
        ctypes.c_int(MODES[mode]),
        simulation.pointer(policy),
        ctypes.c_int(learners),
        ctypes.c_uint64(seed + 1),
        simulation.pointer(measures),
    )
    return measures


def train(
    weights: Sequence[float], pair: pairs.Pair, network: Network, start: int, rollouts: int = 240
) -> np.ndarray:
    """Trains one assistant with the network in the place of the learner."""
    weights = np.asarray(weights, float)

    def penalty(policy: np.ndarray, iteration: int) -> float:
        measures = simulate(policy, pair, network, "train", rollouts, 1000 * start + iteration)
        return float(weights[:3] @ measures[:3])

    return simulation.maximize(penalty, start)
