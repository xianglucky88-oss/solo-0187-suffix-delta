"""Immutable indexed corpus shared by all substring workflows."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Index:
    documents: tuple
    states: tuple
    intervals: tuple
    occurrences: object
    by_key: object

    def occurrence_count(self, state):
        low, high = self.occurrences.bounds(self.intervals[state])
        return high - low
