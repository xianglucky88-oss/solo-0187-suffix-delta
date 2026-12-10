"""Find clean representatives for states without scanning the full end-position sets."""
def representatives(index):
    best = [None] * len(index.states)
    inverse = {lo: i for i, (lo, _) in enumerate(index.intervals)}
    for order, endpoint in zip(index.occurrences.keys, index.occurrences.endpoints):
        best[inverse[order]] = endpoint
    for number in sorted(range(1, len(best)), key=lambda i: -index.states[i].longest):
        representative = best[number]
        parent = index.states[number].link
        if representative is not None and (best[parent] is None or representative[1] > best[parent][1]):
            best[parent] = representative
    return tuple(best)
