"""Deduct covered training tokens and build next-token samples from what stays.

Coverage is always expressed in original-document token coordinates.  The
gaps left by removal break the sequence: each retained fragment is handled
independently, so a sample never reads context across a removed gap.
"""
from .dispatch import Sample


def retained_fragments(tokens, intervals):
    """Return the surviving (start, stop) spans after removing intervals."""
    spans, cursor = [], 0
    for low, high in sorted(intervals):
        if low < cursor:
            raise ValueError('coverage intervals must be disjoint')
        if low > cursor:
            spans.append((cursor, low))
        cursor = max(cursor, high)
    if cursor > len(tokens):
        raise ValueError('coverage interval outside the document')
    if cursor < len(tokens):
        spans.append((cursor, len(tokens)))
    return tuple(spans)


def make_samples(document, coverage, weight=1.0):
    """Generate next-token samples from retained fragments.

    A sample targeting original position ``i`` uses the surviving fragment's
    tokens strictly before ``i`` as context, preserving in-place identity.
    """
    if weight < 0:
        raise ValueError('weight must be nonnegative')
    fragments = retained_fragments(document.tokens, coverage.intervals)
    samples = []
    for start, stop in fragments:
        for offset in range(1, stop - start):
            target = start + offset
            samples.append(Sample(document.key, target,
                                  tuple(document.tokens[start:target]),
                                  document.tokens[target], float(weight)))
    return tuple(samples)
