"""Count distinct real substrings by equivalent endpoint classes."""
from .representatives import representatives


def histogram(index):
    maximum = max((len(d.tokens) for d in index.documents), default=0)
    changes = [0] * (maximum + 2)
    for state, endpoint in enumerate(representatives(index)):
        if state and endpoint is not None:
            info = index.states[state]
            lo, hi = index.states[info.link].longest + 1, min(info.longest, endpoint[1])
            if lo <= hi:
                changes[lo] += 1
                changes[hi + 1] -= 1
    running = 0
    result = []
    for delta in changes[1:maximum+1]:
        running += delta
        result.append(running)
    return tuple(result)
