#across most statistics, rock is most common, then paper, then scissors
#we could have the model throw rock 2 times to force a tie, then scissors afterward

import random
from fractions import Fraction

score_mapping = {
        "R" : "S", # rock beats scissors
        "S" : "P", # scissors beats paper
        "P" : "R"  # paper beats rock
        }

def compare_hands(opponent_hands, model_hands):
    scoring_outcomes = dict.fromkeys(model_hands, 0)  # each model hand's total against both opponent hands
    
    for i in opponent_hands:
        for j in model_hands:
            if j == i:                  # if model and opponent's hands are the same | (Tie) 
                scoring_outcomes[j] += 0
            elif score_mapping[j] == i: # if model's hand beats opponent's hand      | (+ 1)
                scoring_outcomes[j] += 1
            elif score_mapping[i] == j: # if opponent's hand beats model's hand      | (- 1)
                scoring_outcomes[j] -= 1
    
    return scoring_outcomes

def minus_one_hand(opponent_hands, model_hands):
    weighted_hands = {}
    scoring_outcomes = compare_hands(opponent_hands, model_hands)
    k1 , k2 = scoring_outcomes.keys()
    if scoring_outcomes[k1] >= scoring_outcomes[k2]:
        weighted_hands[k1] = 1
        weighted_hands[k2] = 0
    else:
        weighted_hands[k2] = 1
        weighted_hands[k1] = 0
    
    return weighted_hands

def payoff(my_hand, opponent_hand):
    """Score for one final hand against another: +1 win, 0 tie, -1 loss."""
    if my_hand == opponent_hand:
        return 0
    return 1 if score_mapping[my_hand] == opponent_hand else -1

def keep_probabilities(my_hands, opponent_hands):
    """Nash-equilibrium chance of keeping each of my two hands, as exact Fractions.

    Once all four hands are showing, choosing which hand to keep is a 2x2
    zero-sum game. This mix gives the best expected score I can guarantee,
    so the opponent gains nothing by guessing which hand I will keep.
    """
    a, b = (payoff(my_hands[0], hand) for hand in opponent_hands)  # if I keep my first hand
    c, d = (payoff(my_hands[1], hand) for hand in opponent_hands)  # if I keep my second hand
    if (a, b) == (c, d):
        return Fraction(1, 2), Fraction(1, 2)  # both hands score the same, so either will do

    def guaranteed_score(p):  # p = chance of keeping my first hand
        return min(p * a + (1 - p) * c, p * b + (1 - p) * d)

    candidates = [Fraction(0), Fraction(1)]
    if a - b - c + d != 0:
        mixed = Fraction(d - c, a - b - c + d)  # the opponent's two choices then score the same
        if 0 < mixed < 1:
            candidates.append(mixed)

    # Between equally safe choices, prefer the one that scores more overall.
    best = max(candidates, key=lambda p: (guaranteed_score(p), p * (a + b) + (1 - p) * (c + d)))
    return best, 1 - best

def pick_hand_to_keep(probabilities, rng=random):
    """Randomly choose which hand to keep (0 = first, 1 = second) with the given chances."""
    return 0 if rng.random() < probabilities[0] else 1

# Testing Code:
if __name__ == "__main__":
    opponent_hands = ["R", "P"]
    model_hands = ["R", "S"]

    print(minus_one_hand(opponent_hands, model_hands))
    print(keep_probabilities(model_hands, opponent_hands))