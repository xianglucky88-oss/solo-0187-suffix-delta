"""Value objects and conflicts shared by station dispatch and settlement."""
from dataclasses import dataclass


class DispatchError(ValueError):
    """A window report violates the dispatch contract."""


class ReportConflict(DispatchError):
    """The same identity is reported twice with conflicting content."""


class IncompleteBatch(DispatchError):
    """Settlement was attempted while reports or windows are still missing."""


@dataclass(frozen=True)
class WindowReport:
    """One window physically sent by a station.

    Positions are original-document token coordinates, never window-local ones.
    """
    station: str
    document: str
    origin: int
    tokens: tuple
    length: int

    def __post_init__(self):
        if not isinstance(self.station, str) or not self.station:
            raise ValueError('station must be a nonempty string')
        if not isinstance(self.document, str) or not self.document:
            raise ValueError('document must be a nonempty string')
        if type(self.origin) is not int or self.origin < 0:
            raise ValueError('origin must be a nonnegative integer')
        if type(self.length) is not int or self.length < self.origin + len(self.tokens):
            raise ValueError('document length cannot be shorter than the window')
        object.__setattr__(self, 'tokens', tuple(self.tokens))

    @property
    def stop(self):
        return self.origin + len(self.tokens)

    @property
    def key(self):
        return self.document, self.origin


@dataclass(frozen=True)
class Coverage:
    """Merged shared-fragment coverage of one training document."""
    document: str
    intervals: tuple

    def covered_tokens(self):
        return sum(high - low for low, high in self.intervals)


@dataclass(frozen=True)
class Sample:
    """A next-token sample with its identity in the original document."""
    document: str
    target_position: int
    context: tuple
    target: str
    weight: float = 1.0

    @property
    def identity(self):
        return self.document, self.target_position


@dataclass(frozen=True)
class StationReport:
    """A station's per-batch settlement report over the samples it consumed."""
    station: str
    sample_ids: tuple
    loss_sum: float
    weight_sum: float
    count: int

    def __post_init__(self):
        if not isinstance(self.station, str) or not self.station:
            raise ValueError('station must be a nonempty string')
        if type(self.count) is not int or self.count < 0:
            raise ValueError('count must be a nonnegative integer')
        ids = tuple(self.sample_ids)
        if len(ids) != len(set(ids)):
            raise ValueError('a single report must not repeat a sample identity')
        if len(ids) != self.count:
            raise ValueError('count must equal the number of consumed samples')
        if self.weight_sum < 0 or self.loss_sum < 0:
            raise ValueError('loss and weight sums must be nonnegative')
        object.__setattr__(self, 'sample_ids', ids)
