"""Reconcile loader-side application records against a mask plan."""
from dataclasses import dataclass
from fractions import Fraction

MISSING = 'missing'
VERSION = 'version'
RANGE = 'range'
WEIGHT = 'weight'
DUPLICATE = 'duplicate'
UNPLANNED = 'unplanned'
UNKNOWN = 'unknown'


@dataclass(frozen=True)
class Applied:
    """One training slot as the loader actually masked it."""

    document: str
    version: int
    slot: int
    start: int
    stop: int
    weight: object


@dataclass(frozen=True)
class Rejection:
    applied: Applied
    reason: str


@dataclass(frozen=True)
class Delivery:
    accepted: tuple
    rejected: tuple
    missing: tuple

    @property
    def satisfied(self):
        return not self.rejected and not self.missing

    def reasons(self):
        return tuple(rejection.reason for rejection in self.rejected)


def expected(plan):
    """The application records a faithful loader produces for this plan."""
    return tuple(Applied(planned.document, planned.version, planned.slot, planned.start,
                         planned.stop, planned.weight)
                 for planned in plan.masked())


def _matches(delivered, planned):
    if isinstance(delivered, bool) or planned is None:
        return False
    if isinstance(delivered, float):
        wanted = float(planned)
        return abs(delivered - wanted) <= 1e-9 * max(1.0, abs(wanted))
    if isinstance(delivered, (int, Fraction)):
        return Fraction(delivered) == planned
    return False


def reconcile(plan, applied):
    """Check delivered slots against the plan, separating every failure kind.

    A rejected old-version receipt leaves the plan untouched, so the matching
    slot of the current training version can still be accepted by the same plan.
    """
    planned = {(slot.document, slot.version, slot.slot): slot for slot in plan.masked()}
    versions = dict(plan.documents)
    lengths = {}
    for slot in plan.slots:
        lengths[slot.document] = max(lengths.get(slot.document, 0), slot.slot + 1)
    seen, accepted, rejected = set(), [], []
    for entry in applied:
        if not isinstance(entry, Applied):
            raise ValueError('receipts contain Applied records')
        key = (entry.document, entry.version, entry.slot)
        if key in seen:
            rejected.append(Rejection(entry, DUPLICATE))
            continue
        seen.add(key)
        target = planned.get(key)
        if entry.document not in versions:
            reason = UNKNOWN
        elif entry.version != versions[entry.document]:
            reason = VERSION
        elif not 0 <= entry.slot < lengths.get(entry.document, 0):
            reason = RANGE
        elif target is None:
            reason = UNPLANNED
        elif (entry.start, entry.stop) != (target.start, target.stop):
            reason = RANGE
        elif not _matches(entry.weight, target.weight):
            reason = WEIGHT
        else:
            accepted.append(entry)
            continue
        rejected.append(Rejection(entry, reason))
    accepted_keys = {(entry.document, entry.version, entry.slot) for entry in accepted}
    missing = tuple(slot for key, slot in planned.items() if key not in accepted_keys)
    return Delivery(tuple(accepted), tuple(rejected), missing)
