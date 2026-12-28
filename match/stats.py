from math import erf, inf, log10, sqrt
from statistics import mean, stdev

Z_95 = 1.959964


def elo(score):
    if score <= 0:
        return -inf
    if score >= 1:
        return inf
    return -400 * log10(1 / score - 1)


# The two games of a pair share an opening, so only whole pairs are independent samples.
# Returns the 95% interval of the score and the chance that the true score is above one half,
# or None if the pairs do not vary enough to tell.
def estimate(pairs):
    if len(pairs) < 2 or stdev(pairs) == 0:
        return None

    score = mean(pairs)
    error = stdev(pairs) / sqrt(len(pairs))
    superiority = (1 + erf((score - 0.5) / error / sqrt(2))) / 2
    return max(0, score - Z_95 * error), min(1, score + Z_95 * error), superiority
