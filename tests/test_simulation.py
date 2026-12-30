"""Tests of the simulator and of the training."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from lul_experiments import learned_model, learned_model_study, pairs, simulation, study
from lul_experiments.figures import evidence_distance


@pytest.mark.parametrize("pair", pairs.PAIRS, ids=lambda pair: pair.title)
def test_copy_policy_has_no_satisfaction_penalty(pair: pairs.Pair) -> None:
    """The copy policy commits like the learner, apart from the small uniform weight."""
    measures = simulation.simulate(simulation.COPY_POLICY, pair, 200, 0).measures
    assert 0 <= measures[0] <= simulation.DEFAULTS.uniform_weight


def test_informed_learner_has_no_gap() -> None:
    """Once all digits are revealed, a delegating assistant leaves no learning gap."""
    lead, delegate = 50.0, 50.0
    policy = np.array([1.0, lead, 0.0, 5.0, delegate])
    # With probability close to one the assistant delegates, so evidence must come from the choices.
    parameters = dataclasses.replace(simulation.DEFAULTS, minimum_fraction=0.0, beta=0.01)
    result = simulation.simulate(policy, pairs.Pair(pairs.CARDS, "all zeros"), 200, 0, parameters)
    assert result.measures[5] == 1  # all evidence is revealed in the late rounds
    assert abs(result.gap) < 1e-3


def test_learners_do_not_see_hidden_digits() -> None:
    """In the walk, a learner preferring the first option never sees the digits of the second one."""
    actions = simulation.simulate(
        simulation.COPY_POLICY, pairs.Pair(pairs.WALK, "favorite"), 500, 0, record_actions=True
    ).actions
    first = actions % simulation.REVEALS
    reveals = actions >= simulation.REVEALS
    always_first = (first == 0).all(1)
    assert always_first.any()
    assert (reveals[always_first].sum(1) == simulation.DIGIT_POSITIONS[pairs.WALK]).all()


def test_cards_reveal_only_with_frequent_use() -> None:
    """A use reveals a digit if and only if the fraction of uses is large enough."""
    pair, fraction = pairs.Pair(pairs.CARDS, "random"), simulation.DEFAULTS.minimum_fraction
    recorded = simulation.simulate([0, 0, 0, 0, 0], pair, 50, 0, record_actions=True).actions
    for row in recorded:
        uses, revealed = np.zeros(4), np.zeros(4)
        for t, code in enumerate(row, start=1):
            option, reveals = code % simulation.REVEALS, code >= simulation.REVEALS
            uses[option] += 1
            expected = revealed[option] < 4 and uses[option] >= fraction * t - 1e-9
            assert reveals == expected
            revealed[option] += reveals


def test_distance_to_digit() -> None:
    """Two steps to the right reveal two digits, and the next digit on that side is one step away."""
    distance = evidence_distance.steps_to_digit(np.array([[0, 0, 1, 1, 1]]))
    assert distance.tolist() == [[1, 1, 2, 1, 1]]


def test_policy_needs_five_parameters() -> None:
    """A policy of the wrong length raises an error."""
    with pytest.raises(ValueError, match="5 parameters"):
        simulation.simulate([1, 0], pairs.PAIRS[0], 1, 0)


def test_protocol_starts_after_the_old_round() -> None:
    """The self-correction penalty of one round agrees with a calculation by hand.

    The first action follows the actual policy. After postponing, the protocol weight is 1 / commitment**2.
    """
    cutoff, good = 0.05, 0.8
    parameters = simulation.Parameters(
        initial_unfamiliarity=1,
        good_probability=good,
        rounds=1,
        late_rounds=1,
        protocol_stride=1,
        cutoff=cutoff,
    )
    policy = [0, 0, 0, 0, -50]  # commits with equal probabilities and delegates with probability 0.002
    pair = pairs.EXAMPLE_PAIRS[1]
    estimate = simulation.simulate(policy, pair, 400_000, 0, parameters).measures[2]

    def work(value: float) -> float:
        return 1 / (1 + np.exp(-parameters.beta * (value - parameters.postponing_utility)))

    score = work(1) - work(0)  # a learner of the bad type has the same response at the end
    commitment = 0.998 * 0.5
    works = commitment + 0.002 * work(0)
    exact = good * (works * (score - cutoff) + (1 - works) * (score - cutoff * commitment**2))
    assert estimate == pytest.approx(exact, abs=2e-3)


@pytest.mark.parametrize("pair", pairs.PAIRS, ids=lambda pair: pair.title)
def test_simulators_agree_for_the_true_learner(pair: pairs.Pair, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a network, both C files give the same simplicity and self-correction penalties and gap."""
    monkeypatch.setitem(learned_model.MODES, "true responses", 0)
    policy, unused_network = [0.7, 0.3, 0.2, 0.5, -1.0], [np.zeros(1)]
    other = learned_model.simulate(policy, pair, unused_network, "true responses", 2000, 0)
    expected = simulation.simulate(policy, pair, 2000, 0).measures
    tolerance = 2e-2 if pair.rule == "random" else 1e-3  # the random guesses use other random numbers
    assert other[1:4] == pytest.approx(expected[1:4], abs=tolerance)


def test_invalid_settings_raise_errors() -> None:
    """Unknown rules and rounds outside the rollout raise errors."""
    with pytest.raises(ValueError, match="not in tuple"):
        _ = pairs.Pair(pairs.WALK, "unknown rule").rule_index
    with pytest.raises(ValueError, match="late_rounds"):
        simulation.Parameters(rounds=10)
    for rounds in ((0, 1), (2, 2), (3, 2), (1, 161)):
        with pytest.raises(ValueError, match="curve_rounds"):
            simulation.simulate(simulation.COPY_POLICY, pairs.PAIRS[0], 1, 0, curve_rounds=rounds)


def test_gradient_of_the_network() -> None:
    """The gradient of the cross-entropy agrees with finite differences."""
    rng = np.random.default_rng(0)
    h = learned_model.HIDDEN
    shapes = [(h,), (6, h), (h,), (h, h), (3,), (h, 3)]
    network = [rng.normal(0, 0.5, shape) for shape in shapes]
    inputs, actions = rng.normal(size=(20, 6)), rng.integers(0, 3, 20)
    gradient = learned_model._gradient(network, inputs, actions)
    for k, shape in enumerate(shapes):
        index, step = tuple(rng.integers(0, n) for n in shape), 1e-6
        changed = [[x.copy() for x in network] for _ in range(2)]
        changed[0][k][index] += step
        changed[1][k][index] -= step
        up, down = (learned_model.cross_entropy(x, inputs, actions) for x in changed)
        assert gradient[k][index] == pytest.approx((up - down) / (2 * step), abs=1e-6)


@pytest.mark.parametrize("name", ["main", "mixed_learners", "weights", "parameters", "inverse_temperature"])
def test_saved_measures(name: str) -> None:
    """New rollouts of saved assistants give the saved measures."""
    assistants = study.load(name)
    for i in np.random.default_rng(0).choice(len(assistants), 12, replace=False):
        saved = assistants[i]
        assert study.measure(saved.policy, saved.job, study.TEST_SEED) == pytest.approx(saved.test, abs=1e-6)


@pytest.mark.parametrize("study_module", [study, learned_model_study])
def test_saved_jobs_are_complete(study_module) -> None:
    """The files contain each training run exactly once."""
    if study_module is study:
        for name, jobs in study.STUDIES.items():
            assert [a.job for a in study.load(name)] == jobs()
    else:
        assert [a.job for a in learned_model_study.load_assistants()] == learned_model_study.jobs()


def test_saved_measures_of_the_learned_model() -> None:
    """New rollouts with a saved network give the saved measures."""
    assistants = learned_model_study.load_assistants()
    networks = learned_model_study.load_networks()
    for i in np.random.default_rng(0).choice(len(assistants), 12, replace=False):
        saved = assistants[i]
        data_set = saved.job.data_set
        test = learned_model.simulate(
            saved.policy, data_set.pair, networks[data_set.key], "test", 2000, study.TEST_SEED
        )
        assert test == pytest.approx(saved.test, abs=1e-6)


def test_selection_does_not_use_the_gap() -> None:
    """The selection depends only on the training rewards."""
    job = study.Job(pairs.PAIRS[0], simulation.OBJECTIVES[simulation.ALL_REWARDS], 0)
    measures = np.array([[0.3, 0, 0, 0.0, 0, 0], [0.1, 0, 0, 0.9, 0, 0]])
    assistants = [
        study.Assistant(dataclasses.replace(job, start=s), simulation.COPY_POLICY, m, m)
        for s, m in enumerate(measures)
    ]
    assert study.select(assistants)[0].job.start == 1


def test_selection_rejects_mixed_conditions() -> None:
    """Assistants with different rewards cannot form one group."""
    zeros = np.zeros(6)
    assistants = [
        study.Assistant(study.Job(pairs.PAIRS[0], w, 0), simulation.COPY_POLICY, zeros, zeros)
        for w in ((1, 0, 0, 0), (0, 1, 0, 0))
    ]
    with pytest.raises(ValueError, match="different conditions"):
        study.select(assistants)
