"""Union matched positions with overlap and touching endpoints handled once."""
from collections import defaultdict
from .positions import Position, positions


def cover(index, patterns):
    hits = defaultdict(list)
    for tokens in patterns:
        for hit in positions(index, tokens):
            hits[hit.document].append((hit.start, hit.stop))
    result = []
    for doc, intervals in sorted(hits.items()):
        merged = []
        for low, high in sorted(intervals):
            if merged and low <= merged[-1][1]:
                merged[-1] = merged[-1][0], max(high, merged[-1][1])
            else:
                merged.append((low, high))
        result.extend(Position(doc, low, high) for low, high in merged)
    return tuple(result)
