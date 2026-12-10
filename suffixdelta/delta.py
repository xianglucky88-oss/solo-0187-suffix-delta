"""Compare a fixed pattern against two independently frozen corpus versions."""
from .positions import positions


def delta(before, after, tokens):
    tokens = tuple(tokens)
    old, new = set(positions(before, tokens)), set(positions(after, tokens))
    return {'lost': tuple(sorted(old-new)), 'gained': tuple(sorted(new-old)),
            'retained': tuple(sorted(old & new))}
