"""Deterministic next-token slot plans and independent loss reconciliation.

A plan binds each declared slot to one legal next-token position per side.
Slots of one stratum and side share a single sampling pool: every document of
that side that contains the fragment is one equally weighted member, and every
legal next-token position inside such a document is one equally weighted
member of that document.  Documents are ordered by key and positions by their
source index, so a quantile such as ``1/2`` always names the same position,
even after the plan is serialized and replayed at another station.  A quantile
that falls exactly on a segment boundary belongs to the later segment.
"""
from dataclasses import dataclass
from fractions import Fraction

from .positions import Position
from .strata import as_fraction, _pair, _unpair


class BatchWithheld(RuntimeError):
    """A positive slot count met a side without any legal position."""

    def __init__(self, missing):
        self.missing = tuple(missing)
        summary = ', '.join(f'{stratum[0]}:{stratum[1]} {side}'
                            for stratum, side in self.missing)
        super().__init__(f'no legal next-token position for {summary}')


class PlanMismatch(ValueError):
    """A reported slot does not belong to the plan or to the named side."""


@dataclass(frozen=True)
class Slot:
    """One caller-declared slot, shared by both sides of its stratum."""

    stratum: tuple
    name: str
    quantile: Fraction
    context: int

    def __post_init__(self):
        if (not isinstance(self.stratum, tuple) or len(self.stratum) != 2 or
                not isinstance(self.stratum[0], str) or type(self.stratum[1]) is not int or
                self.stratum[1] < 1):
            raise ValueError('a slot stratum must be (cohort, positive length)')
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('slot name must be a nonempty string')
        quantile = as_fraction(self.quantile, 'slot quantile')
        if not 0 <= quantile < 1:
            raise ValueError('slot quantile must be at least zero and below one')
        if type(self.context) is not int or self.context < 0:
            raise ValueError('context length must be a nonnegative integer')
        object.__setattr__(self, 'quantile', quantile)


@dataclass(frozen=True)
class Selection:
    """The position one slot resolves to on one side."""

    slot: str
    stratum: tuple
    side: str
    document: str
    index: int
    target: str
    left: tuple
    right: tuple

    @property
    def position(self):
        return Position(self.document, self.index, self.index + 1)


@dataclass(frozen=True)
class SlotPlan:
    """A frozen, replayable plan for one chosen candidate fragment."""

    tokens: tuple
    first: tuple
    second: tuple
    slots: tuple
    selections: tuple

    def send(self):
        """Return one payload per side, each in slot declaration order."""
        order = [(slot.stratum, slot.name) for slot in self.slots]
        rank = {key: number for number, key in enumerate(order)}
        payload = []
        for side in ('first', 'second'):
            chosen = sorted((s for s in self.selections if s.side == side),
                            key=lambda s: rank[(s.stratum, s.slot)])
            payload.append(tuple(s.position for s in chosen))
        return tuple(payload)

    def expected(self, side):
        """The slot names one side is expected to consume, in plan order."""
        return tuple(s.slot for s in self.selections if s.side == side)

    def to_dict(self):
        return {
            'tokens': list(self.tokens),
            'first': list(self.first),
            'second': list(self.second),
            'slots': [
                {'stratum': list(s.stratum), 'name': s.name,
                 'quantile': _pair(s.quantile), 'context': s.context}
                for s in self.slots
            ],
            'selections': [
                {'slot': s.slot, 'stratum': list(s.stratum), 'side': s.side,
                 'document': s.document, 'index': s.index, 'target': s.target,
                 'left': list(s.left), 'right': list(s.right)}
                for s in self.selections
            ],
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            tuple(data['tokens']), tuple(data['first']), tuple(data['second']),
            tuple(Slot(tuple(item['stratum']), item['name'],
                       _unpair(item['quantile']), int(item['context']))
                  for item in data['slots']),
            tuple(Selection(item['slot'], tuple(item['stratum']), item['side'],
                            item['document'], int(item['index']), item['target'],
                            tuple(item['left']), tuple(item['right']))
                  for item in data['selections']))


def _pool(index, candidate, keys):
    """Legal next-token positions per hit document, ordered document-major."""
    pool = []
    for key in sorted(keys):
        tokens = index.documents[index.by_key[key]].tokens
        width = len(candidate)
        starts = [start for start in range(len(tokens) - width + 1)
                  if tokens[start:start + width] == candidate]
        if not starts:
            continue
        positions = sorted({start + width for start in starts
                            if start + width < len(tokens)})
        if positions:
            pool.append((key, tuple(positions)))
    return pool


def _quantile_position(pool, quantile):
    """Two-level quantile: documents equal, positions equal inside a document.

    Boundaries between segments go to the later segment, so a quantile that
    lands exactly on one selects the first position of the next segment.
    """
    documents = len(pool)
    # Target in units of 1/(documents * lcm_of_counts); compare exactly.
    from math import lcm
    total = 1
    for _, positions in pool:
        total = lcm(total, len(positions))
    target = quantile.numerator * documents * total // quantile.denominator
    offset = 0
    for key, positions in pool:
        span = total // len(positions)
        for number in range(len(positions)):
            offset += span
            if target < offset:
                return key, positions[number]
    key, positions = pool[-1]
    return key, positions[-1]


def _selection(index, slot, side, pool):
    key, position = _quantile_position(pool, slot.quantile)
    tokens = index.documents[index.by_key[key]].tokens
    width = slot.context
    return Selection(slot.name, slot.stratum, side, key, position, tokens[position],
                     tokens[max(0, position - width):position],
                     tokens[position + 1:position + 1 + width])


def plan_slots(index, test, tokens, slots, *, max_assignments=5_000_000):
    """Freeze a slot plan for one of the tied fragments of ``test``."""
    tokens = tuple(tokens)
    best = {candidate.tokens for candidate in test.best}
    if tokens not in best:
        raise ValueError('the chosen fragment is not among the tied best fragments')
    declared = tuple(slots)
    seen, strata_counts = set(), {}
    for slot in declared:
        if slot.stratum not in {s.stratum for s in test.strata}:
            raise ValueError(f'slot stratum is not compared: {slot.stratum}')
        if (slot.stratum, slot.name) in seen:
            raise ValueError(f'duplicate slot identity: {slot.name}')
        seen.add((slot.stratum, slot.name))
        strata_counts[slot.stratum] = strata_counts.get(slot.stratum, 0) + 1

    missing, selections, pools = [], [], {}
    for stratum in sorted(strata_counts):
        side_keys = {}
        for side, group in (('first', test.first), ('second', test.second)):
            keys = {key for key in group
                    if (index.documents[index.by_key[key]].cohort,
                        len(index.documents[index.by_key[key]].tokens)) == stratum}
            pool = _pool(index, tokens, keys)
            pools[(stratum, side)] = pool
            if not pool:
                missing.append((stratum, side))
    if missing:
        raise BatchWithheld(missing)

    for slot in declared:
        for side in ('first', 'second'):
            selections.append(_selection(index, slot, side, pools[(slot.stratum, side)]))
    return SlotPlan(tokens, tuple(test.first), tuple(test.second), declared,
                    tuple(selections))


@dataclass(frozen=True)
class Consumed:
    """One training end's report of an actually consumed slot."""

    slot: str
    stratum: tuple
    document: str
    index: int
    loss: Fraction

    def __post_init__(self):
        loss = as_fraction(self.loss, 'loss')
        object.__setattr__(self, 'loss', loss)


@dataclass(frozen=True)
class Reconciliation:
    """The reconciled loss difference over complete pairs."""

    status: str
    difference: Fraction | None
    pairs: tuple
    misplaced: tuple
    conflicts: tuple
    duplicates: tuple


def _check_side(plan, side, entries):
    planned = {s.slot: s for s in plan.selections if s.side == side}
    accepted, misplaced, conflicts, duplicates = {}, [], [], []
    for entry in entries:
        expected = planned.get(entry.slot)
        if expected is None or entry.stratum != expected.stratum:
            misplaced.append((entry.slot, 'unknown slot'))
            continue
        if (entry.document, entry.index) != (expected.document, expected.index):
            misplaced.append((entry.slot, 'position'))
            continue
        if entry.slot in accepted:
            if (accepted[entry.slot].stratum, accepted[entry.slot].document,
                    accepted[entry.slot].index, accepted[entry.slot].loss) == \
                    (entry.stratum, entry.document, entry.index, entry.loss):
                duplicates.append(entry.slot)
            else:
                conflicts.append(entry.slot)
            continue
        accepted[entry.slot] = entry
    return accepted, misplaced, conflicts, duplicates


def collect(plan, first_entries=None, second_entries=None):
    """Reconcile independently reported consumptions of a sent plan.

    An absent side leaves the batch pending; once both sides report, a slot
    missing on either side also keeps it pending.  Identical resends are
    dropped, conflicting resends are reported separately, and a reported
    position that does not match the plan is excluded from pairing.  Only
    pairs whose two positions are both correct contribute to the mean loss
    difference ``first - second``; with no complete pair it is ``None``.
    """
    first_entries = () if first_entries is None else tuple(first_entries)
    second_entries = () if second_entries is None else tuple(second_entries)
    sides, misplaced, conflicts, duplicates = {}, [], [], []
    for side, entries in (('first', first_entries), ('second', second_entries)):
        accepted, wrong, clash, again = _check_side(plan, side, entries)
        sides[side] = accepted
        misplaced.extend((side, *item) for item in wrong)
        conflicts.extend((side, item) for item in clash)
        duplicates.extend((side, item) for item in again)
    expected = {side: [s.slot for s in plan.selections if s.side == side]
                for side in ('first', 'second')}
    missing = [side for side in ('first', 'second')
               if not expected[side] or any(name not in sides[side] for name in expected[side])]
    if missing or conflicts:
        return Reconciliation('pending' if missing else 'conflict', None, (),
                              tuple(misplaced), tuple(conflicts), tuple(duplicates))
    pairs = tuple((name, sides['first'][name].loss, sides['second'][name].loss)
                  for name in expected['first'])
    difference = sum((a - b for _, a, b in pairs), Fraction(0)) / len(pairs)
    return Reconciliation('complete', difference, pairs, tuple(misplaced), (),
                          tuple(duplicates))
