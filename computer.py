"""The computer player: throws two hands, then lets strategy.py decide which to keep."""

import random

import strategy

HANDS = ("R", "P", "S")


def pick_hands() -> list[str]:
    """Choose the two hands to throw. They are never the same gesture."""
    return random.sample(HANDS, 2)


def choose_hand_to_keep(opponent_hands: list[str], model_hands: list[str]) -> str:
    """Return which of the computer's two hands strategy.py says to keep."""
    weighted_hands = strategy.minus_one_hand(opponent_hands, model_hands)
    return max(weighted_hands, key=weighted_hands.get)


def round_result(opponent_hand: str, model_hand: str) -> int:
    """Score the final hands: 1 if the computer wins, 0 for a tie, -1 if it loses."""
    return strategy.compare_hands([opponent_hand], [model_hand])[model_hand]
