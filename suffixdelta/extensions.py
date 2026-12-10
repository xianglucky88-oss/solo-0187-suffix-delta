"""Measure actual one-token left and right contexts at matched positions."""
from collections import Counter
from .positions import positions


def contexts(index, tokens):
    left, right = Counter(), Counter()
    for hit in positions(index, tokens):
        doc = index.documents[index.by_key[hit.document]].tokens
        left[doc[hit.start - 1] if hit.start else None] += 1
        right[doc[hit.stop] if hit.stop < len(doc) else None] += 1
    return dict(left), dict(right)
