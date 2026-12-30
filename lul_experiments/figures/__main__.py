"""Draws the figures from the saved data.

Usage: python -m lul_experiments.figures [name ...]
"""

from __future__ import annotations

import argparse

from lul_experiments.figures import (
    evidence_distance,
    gap_by_round,
    learned_model,
    learning_gap,
    reward_weights,
    sweeps,
)

DRAW = {
    "learning-gap": learning_gap.draw,
    "gap-by-round": gap_by_round.draw,
    "reward-weights": reward_weights.draw,
    "learned-model": learned_model.draw,
    "evidence-distance": evidence_distance.draw,
    "environment-parameters": sweeps.draw_parameters,
    "inverse-temperature": sweeps.draw_inverse_temperature,
}


def main() -> None:
    """Draws the figures named on the command line, or all figures."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("names", nargs="*", metavar="name", help=f"one of {', '.join(DRAW)}")
    names = parser.parse_args().names or list(DRAW)
    if unknown := set(names) - set(DRAW):
        parser.error(f"unknown figures: {', '.join(sorted(unknown))}")
    for name in names:
        DRAW[name]()


if __name__ == "__main__":
    main()
