"""Store each physical token endpoint once in suffix-link Euler order."""
from bisect import bisect_left
from dataclasses import dataclass


@dataclass(frozen=True)
class Occurrences:
    keys: tuple
    endpoints: tuple

    @classmethod
    def build(cls, marks, intervals):
        ordered = sorted((intervals[state][0], p) for state, p in marks)
        return cls(tuple(k for k, _ in ordered), tuple(p for _, p in ordered))

    def bounds(self, interval):
        start, stop = interval
        return bisect_left(self.keys, start), bisect_left(self.keys, stop)

    def between(self, interval):
        lo, hi = self.bounds(interval)
        return self.endpoints[lo:hi]
