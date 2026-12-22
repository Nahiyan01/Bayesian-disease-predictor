r"""
Step 1: A hand-made Bayesian network, solved by inference by enumeration.

The network (arrows mean "causes"):

    Flu      Allergy
     |  \      /
     |   \    /
     v    v  v
   Fever  Cough

All variables are True/False. No libraries: just plain Python.
"""

from itertools import product

# ---------------------------------------------------------------
# 1. The probability tables (made-up but sensible numbers)
# ---------------------------------------------------------------

# Prior probabilities: how common each cause is on its own.
P_FLU = 0.10        # P(Flu = True)
P_ALLERGY = 0.20    # P(Allergy = True)

# P(Cough = True | Flu, Allergy): one row per combination of parents.
P_COUGH = {
    (True, True): 0.95,    # both flu and allergy
    (True, False): 0.80,   # only flu
    (False, True): 0.70,   # only allergy
    (False, False): 0.05,  # neither
}

# P(Fever = True | Flu)
P_FEVER = {
    True: 0.85,   # with flu
    False: 0.05,  # without flu
}

VARIABLES = ["Flu", "Allergy", "Cough", "Fever"]


def prob(p_true, value):
    """Turn P(X = True) into P(X = value)."""
    return p_true if value else 1 - p_true


# ---------------------------------------------------------------
# 2. The joint probability of ONE complete world
# ---------------------------------------------------------------

def joint(world):
    """
    P(Flu, Allergy, Cough, Fever) for one full assignment, using the
    chain rule for Bayesian networks: multiply each variable's
    probability given its parents.
    """
    flu = world["Flu"]
    allergy = world["Allergy"]
    return (
        prob(P_FLU, flu)
        * prob(P_ALLERGY, allergy)
        * prob(P_COUGH[(flu, allergy)], world["Cough"])
        * prob(P_FEVER[flu], world["Fever"])
    )


# ---------------------------------------------------------------
# 3. Inference by enumeration
# ---------------------------------------------------------------

def enumerate_query(query_var, evidence):
    """
    Return P(query_var = True | evidence).

    Idea: list every possible world (2^4 = 16 of them), keep only the
    ones that agree with the evidence, and add up their joint
    probabilities. Then divide (normalise) so True + False = 1.
    """
    totals = {True: 0.0, False: 0.0}

    for values in product([True, False], repeat=len(VARIABLES)):
        world = dict(zip(VARIABLES, values))

        # Skip worlds that contradict what we observed.
        if any(world[var] != val for var, val in evidence.items()):
            continue

        totals[world[query_var]] += joint(world)

    return totals[True] / (totals[True] + totals[False])


# ---------------------------------------------------------------
# 4. Show the results, including "explaining away"
# ---------------------------------------------------------------

def show(query_var, evidence):
    p = enumerate_query(query_var, evidence)
    if evidence:
        given = ", ".join(f"{k}={'T' if v else 'F'}" for k, v in evidence.items())
    else:
        given = "nothing"
    print(f"  P({query_var}=T | {given}) = {p:.3f}")
    return p


if __name__ == "__main__":
    print("A. Before seeing any symptoms (the priors)")
    show("Flu", {})
    show("Allergy", {})

    print("\nB. Flu and Allergy are independent when we know nothing else")
    show("Flu", {"Allergy": True})
    print("     -> same as P(Flu): knowing about Allergy tells us nothing.")

    print("\nC. We hear a cough: both causes become more likely")
    p_flu_cough = show("Flu", {"Cough": True})
    show("Allergy", {"Cough": True})

    print("\nD. EXPLAINING AWAY: we also learn the person has an allergy")
    p_flu_cough_allergy = show("Flu", {"Cough": True, "Allergy": True})
    print(f"     -> Flu drops from {p_flu_cough:.3f} to {p_flu_cough_allergy:.3f}."
          " The allergy already explains the cough.")

    print("\nE. Explaining away the other direction: we see a fever too")
    p_all_cough = enumerate_query("Allergy", {"Cough": True})
    p_all_cough_fever = show("Allergy", {"Cough": True, "Fever": True})
    print(f"     -> Allergy drops from {p_all_cough:.3f} to {p_all_cough_fever:.3f}."
          " Fever points to flu, and flu explains the cough.")
