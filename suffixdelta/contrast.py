"""Use possible start positions as a cohort-size-adjusted denominator."""
from dataclasses import dataclass
from fractions import Fraction
from .cohorts import exposure
from .document_counts import by_document
from .pattern import pattern


@dataclass(frozen=True)
class Side:
    count: int
    exposure: int
    rate: Fraction | None


def compare(index, tokens, left, right):
    tokens = pattern(tokens)
    left, right = frozenset(left), frozenset(right)
    if left & right or not left <= index.by_key.keys() or not right <= index.by_key.keys():
        raise ValueError('comparison requires known disjoint document cohorts')
    counts = by_document(index, tokens)
    report = []
    for keys in (left, right):
        heard = sum(counts.get(key, 0) for key in keys)
        available = exposure(index, keys, len(tokens))
        report.append(Side(heard, available, Fraction(heard, available) if available else None))
    return tuple(report)
