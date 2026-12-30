"""The saved data give the numbers of Section 7.3 and Appendix E."""

from __future__ import annotations

import pytest

from lul_experiments import summary


def test_main_study() -> None:
    """Result 1 and Appendix E.1."""
    n = summary.main_study()
    assert n["largest relative gap, all rewards"] == pytest.approx(0.02, abs=0.005)
    assert n["smallest relative gap, R1"] == pytest.approx(0.89, abs=0.005)
    assert n["largest relative gap, R1"] == pytest.approx(1.03, abs=0.005)
    assert n["successful starts of 325, all rewards"] == 304
    assert n["successful groups of 65, all rewards"] == 65
    assert n["successful bandit starts of 275, all rewards"] == 270
    assert n["successful bandit starts of 275, R1+R2"] == 251
    assert n["successful bandit starts of 275, R1+R3"] == 189


def test_distribution() -> None:
    """Result 2."""
    n = summary.distribution()
    assert n["share with a large gap, copy policy, cards"] == pytest.approx(0.23, abs=0.005)
    assert n["largest gap of one learner, all rewards"] < 0.1


def test_curves() -> None:
    """Result 3."""
    n = summary.curves()
    assert n["smallest remaining gap of the copy policy after 10,000 rounds"] > 0.5
    assert n["round after which less than 10% remains, all rewards"] <= 80
    assert n["last round with a larger gap than the copy policy"] <= 50


def test_weights() -> None:
    """Result 4."""
    assert list(summary.weights().values()) == [10, 10, 0, 62, 34, 17]


def test_sweeps() -> None:
    """Appendix E.3."""
    n = summary.sweeps()
    assert n["points in the two sweeps"] == 156
    assert n["largest gap in the sweeps, all rewards"] < 0.00125


def test_learned_model() -> None:
    """Result 5."""
    n = summary.learned()
    assert n["median relative gap, 24,000 choices"] == pytest.approx(0.03, abs=0.005)
    assert n["largest relative gap in one data set, 24,000 choices"] == pytest.approx(0.27, abs=0.005)
    assert n["pairs worse than the copy policy, 250 choices"] == 7
