"""Select training masks under batch-wide quota constraints."""
import hashlib
from dataclasses import dataclass
from fractions import Fraction

from .positions import Position


class PlanInfeasible(ValueError):
    """The declared phrase-group quotas cannot all be met at once."""


class ProbabilityConflict(ValueError):
    """Repeated reports of one hit disagree about its selection probability."""


class PlanLimit(RuntimeError):
    """The candidate batch exceeded the enumeration allowance."""


@dataclass(frozen=True)
class PhraseGroup:
    name: str
    quota: int


@dataclass(frozen=True)
class Hit:
    position: Position
    probability: object


@dataclass(frozen=True)
class PlannedSlot:
    document: str
    version: int
    slot: int
    start: int
    stop: int
    probability: Fraction
    weight: Fraction | None
    masked: bool


@dataclass(frozen=True)
class MaskRange:
    document: str
    version: int
    start: int
    stop: int
    low: int
    high: int


@dataclass(frozen=True)
class MaskPlan:
    seed: object
    documents: tuple
    groups: tuple
    slots: tuple

    def versions(self):
        return dict(self.documents)

    def slot(self, document, slot):
        for planned in self.slots:
            if planned.document == document and planned.slot == slot:
                return planned
        return None

    def masked(self):
        return tuple(planned for planned in self.slots if planned.masked)

    def maskable(self):
        """Slots that can ever be masked; slots that never can stay out of the loss."""
        return tuple(planned for planned in self.slots if planned.weight is not None)

    def ranges(self):
        """Masked training slots as directly applicable original token ranges."""
        merged = []
        for planned in self.slots:
            if not planned.masked:
                continue
            if (merged and merged[-1].document == planned.document
                    and merged[-1].version == planned.version
                    and merged[-1].high == planned.slot
                    and merged[-1].stop == planned.start):
                merged[-1] = MaskRange(planned.document, planned.version,
                                       merged[-1].start, planned.stop,
                                       merged[-1].low, planned.slot + 1)
            else:
                merged.append(MaskRange(planned.document, planned.version,
                                        planned.start, planned.stop,
                                        planned.slot, planned.slot + 1))
        return tuple(merged)


@dataclass(frozen=True)
class _Candidate:
    members: tuple
    document: str
    low: int
    high: int
    start: int
    stop: int
    probability: Fraction


def _probability(value):
    if isinstance(value, bool):
        raise ValueError('hit probabilities must be numbers between zero and one')
    if isinstance(value, (int, float)):
        value = Fraction(value)
    if not isinstance(value, Fraction) or not 0 <= value <= 1:
        raise ValueError('hit probabilities must be numbers between zero and one')
    return value


def _merge(requests):
    groups, hits = {}, {}
    for request in requests:
        try:
            group, reports = request
        except (TypeError, ValueError):
            raise ValueError('each request pairs a phrase group with hit reports') from None
        if not isinstance(group, PhraseGroup):
            raise ValueError('requests carry PhraseGroup declarations')
        if not isinstance(group.name, str) or not group.name:
            raise ValueError('phrase groups need nonempty names')
        if type(group.quota) is not int or group.quota < 0:
            raise ValueError('phrase-group quotas must be nonnegative integers')
        if group.name in groups and groups[group.name].quota != group.quota:
            raise ValueError(f'phrase group {group.name} declares conflicting quotas')
        groups[group.name] = group
        hits.setdefault(group.name, []).extend(reports)
    return [groups[name] for name in sorted(groups)], hits


def _gather(groups, hits, training):
    """Deduplicate physical hits and keep only hits aligned on both token ends."""
    names = [group.name for group in groups]
    number_of = {name: number for number, name in enumerate(names)}
    reports = []
    for name in names:
        for report in hits[name]:
            if not isinstance(report, Hit) or not isinstance(report.position, Position):
                raise ValueError('hit reports pair a Position with a probability')
            place = report.position
            if (not isinstance(place.document, str) or type(place.start) is not int
                    or type(place.stop) is not int or place.start < 0 or place.start >= place.stop):
                raise ValueError('hit reports need a document and increasing original offsets')
            reports.append((place.document, place.start, place.stop, number_of[name],
                            _probability(report.probability)))
    reports.sort()
    declared, members, order = {}, {}, []
    for document, start, stop, number, probability in reports:
        identity = (document, start, stop)
        if identity in declared:
            if declared[identity] != probability:
                raise ProbabilityConflict(
                    f'repeated reports for {document}[{start}:{stop}] declare'
                    ' conflicting probabilities')
            members[identity] = members[identity] | {number}
            continue
        declared[identity] = probability
        members[identity] = {number}
        order.append(identity)
    candidates = []
    for document, start, stop in order:
        alignment = training.align(document, start, stop)
        if alignment is None:
            continue
        flags = tuple(1 if number in members[(document, start, stop)] else 0
                      for number in range(len(groups)))
        candidates.append(_Candidate(flags, document, alignment[0], alignment[1],
                                     start, stop, declared[(document, start, stop)]))
    return candidates


def _diagnose(groups, candidates):
    support = {group.name: 0 for group in groups}
    for candidate in candidates:
        for number, group in enumerate(groups):
            support[group.name] += candidate.members[number]
    return ', '.join(f'{group.name} needs {group.quota} but only {support[group.name]}'
                     f' aligned hit report(s) exist' for group in groups
                     if support[group.name] < group.quota)


def _subsets(pool, quotas, allowance):
    """Enumerate nonoverlapping subsets of one document's candidate intervals."""
    found = []

    def walk(first, last_high, counts, weight, covered):
        if len(found) >= allowance:
            raise PlanLimit('candidate batch needs more nonoverlapping subsets than allowed')
        found.append((counts, weight, covered))
        for number in range(first, len(pool)):
            candidate = pool[number]
            if candidate.low < last_high:
                continue
            raised = tuple(counts[i] + candidate.members[i] for i in range(len(counts)))
            if any(raised[i] > quotas[i] for i in range(len(quotas))):
                continue
            walk(number + 1, candidate.high, raised,
                 weight * (candidate.probability / (1 - candidate.probability)),
                 covered + tuple(range(candidate.low, candidate.high)))

    walk(0, -1, (0,) * len(quotas), Fraction(1), ())
    return found


def _plus(left, right):
    return tuple(a + b for a, b in zip(left, right))


def _minus(left, right):
    return tuple(a - b for a, b in zip(left, right))


def _draw(seed, key):
    digest = hashlib.sha256(f'{seed}\x1f{key}'.encode('utf-8')).digest()
    return Fraction(int.from_bytes(digest, 'big'), 1 << 256)


def _sample(seed, documents, tables, backward, quotas):
    """Draw from the conditional distribution of the all-batch constraints."""
    remaining, picks = tuple(quotas), {}
    for number, key in enumerate(documents):
        options, total = [], Fraction(0)
        for counts, weight, covered in tables[number]:
            if any(counts[i] > remaining[i] for i in range(len(remaining))):
                continue
            follow = backward[number + 1].get(_minus(remaining, counts))
            if follow:
                options.append((weight * follow, counts, covered))
                total += weight * follow
        if not total:
            raise PlanInfeasible('the constrained conditional distribution is empty')
        target = _draw(seed, key) * total
        running, choice = Fraction(0), options[-1]
        for option in options:
            running += option[0]
            if running > target:
                choice = option
                break
        counts, covered = choice[1], choice[2]
        picks[key] = (counts, covered)
        remaining = _minus(remaining, counts)
    if any(remaining):
        raise PlanInfeasible('the constrained conditional distribution is empty')
    return picks


def plan(requests, training, *, seed=None, max_subsets=20000, max_states=200000):
    """Build a training-version mask plan from original-range phrase hits.

    Only hits whose two original ends fall on training token boundaries are
    eligible. Repeated reports of one hit share a single selection chance, and
    conflicting probability declarations reject the batch. Selected ranges of
    one document never overlap, and each phrase group reaches its whole-batch
    quota. The selection follows the caller-declared independent hit
    probabilities conditioned on those batch constraints, so every maskable
    training slot carries a fixed inverse-probability weight whose expected
    contribution equals the unmasked contribution.
    """
    requests = tuple(requests)
    if not requests:
        raise ValueError('a mask plan needs at least one phrase group')
    if (type(max_subsets) is not int or max_subsets < 1
            or type(max_states) is not int or max_states < 1):
        raise ValueError('enumeration allowances must be positive integers')
    groups, hits = _merge(requests)
    quotas = tuple(group.quota for group in groups)
    candidates = _gather(groups, hits, training)

    # Hits whose two original ends fall inside training tokens cannot be masked.
    eligible = [candidate for candidate in candidates if candidate.probability > 0]
    unsupported = {group.name: group.quota for number, group in enumerate(groups)
                   if group.quota and not any(candidate.members[number] for candidate in eligible)}
    if unsupported:
        raise PlanInfeasible('phrase-group quotas cannot be met together: '
                             + ', '.join(f'{name} needs {quota} but no aligned hit report'
                                         ' declares a selection chance'
                                         for name, quota in unsupported.items()))

    certain = tuple(candidate for candidate in eligible if candidate.probability == 1)
    occupied = set()
    for candidate in certain:
        cells = {(candidate.document, slot) for slot in range(candidate.low, candidate.high)}
        if cells & occupied:
            raise PlanInfeasible('declared certain hits overlap inside one document')
        occupied |= cells
    reserved = [0] * len(groups)
    for candidate in certain:
        for number in range(len(groups)):
            reserved[number] += candidate.members[number]
    if any(reserved[i] > quotas[i] for i in range(len(groups))):
        raise PlanInfeasible('declared certain hits already exceed a phrase-group quota')
    selectable = [candidate for candidate in candidates
                  if candidate.probability not in (0, 1)
                  and not any((candidate.document, slot) in occupied
                              for slot in range(candidate.low, candidate.high))]
    remaining = tuple(quotas[i] - reserved[i] for i in range(len(groups)))
    if any(remaining[i] and not any(candidate.members[i] for candidate in selectable)
           for i in range(len(groups))):
        raise PlanInfeasible('phrase-group quotas cannot be met together: '
                             + _diagnose(groups, candidates))

    documents = tuple(sorted(training.by_key))
    tables = []
    for key in documents:
        pool = sorted((candidate for candidate in selectable if candidate.document == key),
                      key=lambda candidate: (candidate.low, candidate.high,
                                             groups[next(i for i, flag in enumerate(candidate.members)
                                                         if flag)].name,
                                             candidate.start, candidate.stop))
        tables.append(_subsets(pool, remaining, max_subsets))

    zero = (0,) * len(groups)
    forward = [{zero: Fraction(1)}]
    for number in range(len(documents)):
        following = {}
        for counts, total in forward[-1].items():
            for added, weight, _ in tables[number]:
                merged = _plus(counts, added)
                if any(merged[i] > remaining[i] for i in range(len(groups))):
                    continue
                following[merged] = following.get(merged, Fraction(0)) + total * weight
        if len(following) > max_states:
            raise PlanLimit('candidate batch needs more quota states than allowed')
        forward.append(following)
    total_weight = forward[-1].get(remaining, Fraction(0))
    if not total_weight:
        raise PlanInfeasible('phrase-group quotas cannot be met together: '
                             + _diagnose(groups, candidates))

    backward = [None] * (len(documents) + 1)
    backward[-1] = {zero: Fraction(1)}
    for number in reversed(range(len(documents))):
        preceding = {}
        for counts, total in backward[number + 1].items():
            for added, weight, _ in tables[number]:
                merged = _plus(counts, added)
                if any(merged[i] > remaining[i] for i in range(len(groups))):
                    continue
                preceding[merged] = preceding.get(merged, Fraction(0)) + total * weight
        backward[number] = preceding

    mass = {}
    for candidate in certain:
        for slot in range(candidate.low, candidate.high):
            mass[(candidate.document, slot)] = total_weight
    for number, key in enumerate(documents):
        after = backward[number + 1]
        for counts, weight, covered in tables[number]:
            factor = Fraction(0)
            for before, weight_before in forward[number].items():
                need = tuple(remaining[i] - counts[i] - before[i] for i in range(len(groups)))
                if any(part < 0 for part in need):
                    continue
                weight_after = after.get(need)
                if weight_after:
                    factor += weight_before * weight_after
            if factor:
                contribution = weight * factor
                for slot in covered:
                    mass[(key, slot)] = mass.get((key, slot), Fraction(0)) + contribution

    picks = _sample(seed, documents, tables, backward, remaining)
    cells = {(candidate.document, slot) for candidate in certain
             for slot in range(candidate.low, candidate.high)}
    achieved = list(reserved)
    for key, (counts, covered) in picks.items():
        cells.update((key, slot) for slot in covered)
        achieved = list(_plus(achieved, counts))

    slots = []
    for document in sorted(training.documents, key=lambda item: item.key):
        for slot in range(len(document.tokens)):
            probability = mass.get((document.key, slot), Fraction(0)) / total_weight
            slots.append(PlannedSlot(document.key, document.version, slot,
                                     document.spans[slot][0], document.spans[slot][1],
                                     probability,
                                     Fraction(1) / probability if probability else None,
                                     (document.key, slot) in cells))
    return MaskPlan(seed,
                    tuple((document.key, document.version)
                          for document in sorted(training.documents, key=lambda item: item.key)),
                    tuple((group.name, group.quota, achieved[number])
                          for number, group in enumerate(groups)),
                    tuple(slots))
