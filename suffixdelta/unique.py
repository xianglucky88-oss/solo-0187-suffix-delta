"""Track zero, exclusive-document or mixed ownership of each suffix class."""
def exclusivity(index):
    distinguished = [-1] * len(index.states)
    via_euler = {lo: i for i, (lo, _) in enumerate(index.intervals)}
    for order, (doc, _) in zip(index.occurrences.keys, index.occurrences.endpoints):
        distinguished[via_euler[order]] = doc
    for state in sorted(range(1, len(index.states)), key=lambda i: -index.states[i].longest):
        parent = index.states[state].link
        own = distinguished[state]
        previous = distinguished[parent]
        if own != -1:
            distinguished[parent] = own if previous in (-1, own) else -2
    return tuple(distinguished)
