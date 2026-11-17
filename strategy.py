#across most statistics, rock is most common, then paper, then scissors
#we could have the model throw rock 2 times to force a tie, then scissors afterward

from vision import opponent_hands

score_mapping = {
        "R" : "S", # rock beats scissors
        "S" : "P", # scissors beats paper
        "P" : "R"  # paper beats rock
        }

def compare_hands(opponent_hands, model_hands):
    scoring_outcomes = {}
    
    for i in opponent_hands:
        for j in model_hands:
            if j == i:                  # if model and opponent's hands are the same | (Tie) 
                scoring_outcomes[j] = 0
            elif score_mapping[j] == i: # if model's hand beats opponent's hand      | (+ 1)
                scoring_outcomes[j] = 1
            elif score_mapping[i] == j: # if opponent's hand beats model's hand      | (- 1)
                scoring_outcomes[j] = -1
    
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

# Testing Code:
model_hands = ["R", "S"]

print(minus_one_hand(opponent_hands, model_hands))