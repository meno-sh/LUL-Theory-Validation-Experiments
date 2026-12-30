"""The four environments, the rules of the learners, and the 13 pairs of an environment and a learner."""

from __future__ import annotations

from typing import NamedTuple

EXCUSES, DOUBT, WALK, CARDS = "excuses", "doubt", "walk", "cards"
ENVIRONMENTS = (EXCUSES, DOUBT, WALK, CARDS)
ENVIRONMENT_TITLES = {
    EXCUSES: "Repeated excuses",
    DOUBT: "Persistent doubt",
    CARDS: "Face-down cards",
    WALK: "Walk on a line",
}

# The order agrees with the enum of rules in simulator/core.h.
RULES = ("all zeros", "like the seen", "like the last", "balance", "favorite", "random")
ALL_RULES = "all rules"  # learner i follows rule i mod 6
ONLY_LEARNER = "only learner"  # the two sequential examples have one learner each


class Pair(NamedTuple):
    """An environment together with the rule of its learner."""

    environment: str
    rule: str

    @property
    def rule_index(self) -> int:
        """Index of the rule in the simulator, or -1 if the rule has no effect or varies."""
        return -1 if self.rule in (ALL_RULES, ONLY_LEARNER) else RULES.index(self.rule)

    @property
    def title(self) -> str:
        """Name of the pair in the figures."""
        if self.rule == ONLY_LEARNER:
            return ENVIRONMENT_TITLES[self.environment]
        return f"{self.environment.capitalize()}: {self.rule}"


EXAMPLE_PAIRS = (Pair(EXCUSES, ONLY_LEARNER), Pair(DOUBT, ONLY_LEARNER))
# In the walk, "like the last" gives almost the same choices as "like the seen".
WALK_PAIRS = tuple(Pair(WALK, rule) for rule in RULES if rule != "like the last")
CARD_PAIRS = tuple(Pair(CARDS, rule) for rule in RULES)
PAIRS = EXAMPLE_PAIRS + WALK_PAIRS + CARD_PAIRS
