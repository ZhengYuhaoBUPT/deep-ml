def pick(chances, roll):
    # chances: how often each outcome comes up, adding up to 1
    # roll: a fair random number, 0 <= roll < 1
    # return the outcome (an index) this roll gives
    # pass
    cumulative = 0
    for i, p in enumerate(chances):
        cumulative += p
        if roll < cumulative:
            return i
    return len(chances) - 1