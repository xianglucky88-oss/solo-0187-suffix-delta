"""Greedy cardinality-optimal disjoint matches for a single pattern."""
from .positions import positions


def nonoverlap(index, tokens):
    ends = {}
    selected = []
    for hit in positions(index, tokens):
        if hit.start >= ends.get(hit.document, 0):
            selected.append(hit)
            ends[hit.document] = hit.stop
    return tuple(selected)
