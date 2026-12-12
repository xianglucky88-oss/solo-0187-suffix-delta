"""All candidates of one fragment length and the exact regrouping probability.

The library answers a permutation-style question exactly.  Inside every
compared stratum the two group sizes are fixed and all choices of that many
documents are equally likely; the probability reported is the chance that the
largest absolute coverage difference over *all* candidates of the given length
reaches the observed value.
"""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from math import comb, lcm

from .positions import positions


def as_fraction(value, label='value'):
    """Coerce an int, Fraction or finite float to an exact Fraction."""
    if isinstance(value, bool):
        raise ValueError(f'{label} must be a rational number')
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, Fraction):
        return value
    if isinstance(value, float):
        try:
            return Fraction(str(value))
        except (ValueError, ZeroDivisionError):
            raise ValueError(f'{label} must be a rational number') from None
    raise ValueError(f'{label} must be a rational number')


def _pair(value):
    return [value.numerator, value.denominator]


def _unpair(value):
    numerator, denominator = value
    return Fraction(numerator, denominator)


@dataclass(frozen=True)
class StratumCoverage:
    """The two document totals of one stratum that takes part in the test."""

    stratum: tuple
    first_total: int
    second_total: int


@dataclass(frozen=True)
class CoverageDifference:
    """Signed coverage difference of one candidate, first minus second."""

    tokens: tuple
    difference: Fraction
    strata: tuple


@dataclass(frozen=True)
class CoverageTest:
    """Every candidate of one length and the exact regrouping probability."""

    length: int
    first: tuple
    second: tuple
    strata: tuple
    candidates: tuple
    best: tuple
    p_value: Fraction

    def significant(self, alpha):
        """Whether the caller's threshold admits the control batch."""
        alpha = as_fraction(alpha, 'alpha')
        if not 0 <= alpha <= 1:
            raise ValueError('alpha must lie between zero and one')
        return self.p_value <= alpha

    def to_dict(self):
        return {
            'length': self.length,
            'first': list(self.first),
            'second': list(self.second),
            'strata': [[list(s.stratum), s.first_total, s.second_total] for s in self.strata],
            'candidates': [
                [list(c.tokens), _pair(c.difference),
                 [[list(s), _pair(d)] for s, d in c.strata]]
                for c in self.candidates
            ],
            'p_value': _pair(self.p_value),
        }

    @classmethod
    def from_dict(cls, data):
        candidates = tuple(
            CoverageDifference(tuple(tokens), _unpair(difference),
                               tuple((tuple(stratum), _unpair(value))
                                     for stratum, value in per))
            for tokens, difference, per in data['candidates'])
        largest = max((abs(c.difference) for c in candidates), default=Fraction(0))
        return cls(int(data['length']), tuple(data['first']), tuple(data['second']),
                   tuple(StratumCoverage(tuple(stratum), int(first), int(second))
                         for stratum, first, second in data['strata']),
                   candidates,
                   tuple(c for c in candidates if abs(c.difference) == largest),
                   _unpair(data['p_value']))


class PermutationLimit(RuntimeError):
    """The exact regrouping enumeration would be too large."""


def _stratum(document):
    return document.cohort, len(document.tokens)


def _side(index, keys):
    side = {}
    for key in keys:
        if key not in index.by_key:
            raise ValueError(f'unknown document: {key}')
        stratum = _stratum(index.documents[index.by_key[key]])
        side.setdefault(stratum, []).append(key)
    return {stratum: tuple(sorted(group)) for stratum, group in side.items()}


def _windows(index, keys, length):
    found = set()
    for key in keys:
        tokens = index.documents[index.by_key[key]].tokens
        for start in range(len(tokens) - length + 1):
            found.add(tokens[start:start + length])
    return found


def compare_fragments(index, first, second, length, *, max_assignments=5_000_000):
    """Compare full-document coverage of every fragment of ``length``.

    Both document sets must be disjoint and known to the index.  Strata that
    lack documents on either side are ignored.  The exact probability is taken
    over all equally likely regroupings that keep the observed two group sizes
    inside every stratum.
    """
    if type(length) is not int or length < 1:
        raise ValueError('fragment length must be a positive integer')
    if type(max_assignments) is not int or max_assignments < 1:
        raise ValueError('max_assignments must be a positive integer')
    first_keys, second_keys = frozenset(first), frozenset(second)
    if first_keys & second_keys:
        raise ValueError('comparison requires disjoint document groups')
    left, right = _side(index, first_keys), _side(index, second_keys)
    usable = sorted(set(left) & set(right))
    strata = tuple(StratumCoverage(stratum, len(left[stratum]), len(right[stratum]))
                   for stratum in usable)
    empty = CoverageTest(length, tuple(sorted(first_keys)), tuple(sorted(second_keys)),
                         strata, (), (), Fraction(1))
    if not usable:
        return empty
    allowed = first_keys | second_keys
    candidates = sorted(_windows(index, allowed, length))
    if not candidates:
        return empty
    hit_sets = [frozenset(hit.document for hit in positions(index, candidate, allowed))
                for candidate in candidates]
    groups = {stratum: (frozenset(left[stratum]), frozenset(right[stratum]))
              for stratum in usable}
    totals = {stratum: len(left[stratum]) + len(right[stratum]) for stratum in usable}
    weight = sum(totals.values())
    # Difference = weight * sum_t (c1_t/n1_t - c2_t/n2_t) * totals_t / weight
    # is the weighted mean, expressed over a common scale.
    scale = 1
    for stratum in usable:
        scale = lcm(scale, len(left[stratum]) * len(right[stratum]))
    multiplier = {stratum: scale * totals[stratum] // (len(left[stratum]) * len(right[stratum]))
                  for stratum in usable}

    def signed(covered_first, covered_total, stratum):
        covered_second = covered_total - covered_first
        numerator = (covered_first * len(right[stratum]) -
                     covered_second * len(left[stratum]))
        return numerator * multiplier[stratum]

    differences, numerators = [], []
    for number, candidate in enumerate(candidates):
        hits = hit_sets[number]
        per_stratum, value = [], 0
        for stratum in usable:
            first_set, second_set = groups[stratum]
            covered_first = len(hits & first_set)
            covered_second = len(hits & second_set)
            value += signed(covered_first, covered_first + covered_second, stratum)
            per_stratum.append((stratum, Fraction(covered_first, len(first_set)) -
                                Fraction(covered_second, len(second_set))))
        numerators.append(value)
        differences.append(CoverageDifference(candidate, Fraction(value, scale * weight),
                                              tuple(per_stratum)))

    largest = max(abs(value) for value in numerators)
    best = tuple(d for d, value in zip(differences, numerators) if abs(value) == largest)
    probability = _probability(usable, groups, hit_sets, candidates, largest,
                               scale, max_assignments)
    return CoverageTest(length, tuple(sorted(first_keys)), tuple(sorted(second_keys)),
                        strata, tuple(differences), best, probability)


@dataclass(frozen=True)
class _PermutationStratum:
    first_total: int
    second_total: int
    doc_masks: tuple      # one bitmask over candidates per document
    coverage: tuple       # total hitting documents per candidate
    coefficient: int      # multiplier of selected coverage
    constant: int         # multiplier of total coverage


def _selection_profiles(entry, count):
    """Distinct selected-coverage profiles and their multiplicities."""
    profiles = Counter(entry.doc_masks)
    items = sorted(profiles.items())
    suffix = [0] * (len(items) + 1)
    for number in range(len(items) - 1, -1, -1):
        suffix[number] = suffix[number + 1] + items[number][1]
    touched = [tuple(i for i in range(count) if mask >> i & 1) for mask, _ in items]
    current = [0] * count
    result = []

    def walk(number, remaining, multiplicity):
        if number == len(items):
            if remaining == 0:
                result.append((tuple(entry.coefficient * x for x in current), multiplicity))
            return
        low = max(0, remaining - suffix[number + 1])
        high = min(items[number][1], remaining)
        for chosen in range(low, high + 1):
            for i in touched[number]:
                current[i] += chosen
            walk(number + 1, remaining - chosen,
                 multiplicity * comb(items[number][1], chosen))
            for i in touched[number]:
                current[i] -= chosen

    walk(0, entry.first_total, 1)
    return result


def _bounds(entry, count):
    lowest, highest = [0] * count, [0] * count
    documents = len(entry.doc_masks)
    for number in range(count):
        covered = entry.coverage[number]
        lowest[number] = entry.coefficient * max(0, entry.first_total -
                                                (documents - covered))
        highest[number] = entry.coefficient * min(entry.first_total, covered)
    return lowest, highest


def _probability(usable, groups, hit_sets, candidates, observed, scale, limit):
    if not candidates or observed == 0:
        return Fraction(1)
    count = len(candidates)
    entries = []
    base = [0] * count
    for stratum in usable:
        first_set, second_set = groups[stratum]
        n1, n2 = len(first_set), len(second_set)
        # Difference = sum_t N_t/sumN * (c1/n1 - c2/n2); multiply by scale*sumN
        # and use c2 = C - c1 for the fixed total coverage C of a candidate.
        multiplier = scale * (n1 + n2) // (n1 * n2)
        coefficient = (n1 + n2) * multiplier
        constant = n1 * multiplier
        keys = tuple(sorted(first_set | second_set))
        row = {key: number for number, key in enumerate(keys)}
        doc_masks = []
        for key in keys:
            mask = 0
            for number, hits in enumerate(hit_sets):
                if key in hits:
                    mask |= 1 << number
            doc_masks.append(mask)
        coverage = [0] * count
        for mask in doc_masks:
            for number in range(count):
                if mask >> number & 1:
                    coverage[number] += 1
        for number in range(count):
            base[number] -= coverage[number] * constant
        entries.append(_PermutationStratum(n1, n2, tuple(doc_masks), tuple(coverage),
                                           coefficient, constant))

    total = 1
    for entry in entries:
        total *= comb(entry.first_total + entry.second_total, entry.first_total)
        if total > limit:
            raise PermutationLimit(
                f'exact regrouping needs {total} assignments, above {limit}')
    options = [_selection_profiles(entry, count) for entry in entries]
    lowest, highest = zip(*(_bounds(entry, count) for entry in entries))
    depth = len(entries)
    low_sum = [[0] * count for _ in range(depth + 1)]
    high_sum = [[0] * count for _ in range(depth + 1)]
    for level in range(depth - 1, -1, -1):
        for number in range(count):
            low_sum[level][number] = low_sum[level + 1][number] + lowest[level][number]
            high_sum[level][number] = high_sum[level + 1][number] + highest[level][number]
    current = list(base)
    satisfied = 0

    def walk(level, ways):
        nonlocal satisfied
        if level == depth:
            if any(abs(value) >= observed for value in current):
                satisfied += ways
            return
        reachable = False
        for number in range(count):
            if (current[number] + low_sum[level][number] <= -observed or
                    current[number] + high_sum[level][number] >= observed):
                reachable = True
                break
        if not reachable:
            return
        for delta, multiplicity in options[level]:
            for number in range(count):
                current[number] += delta[number]
            walk(level + 1, ways * multiplicity)
            for number in range(count):
                current[number] -= delta[number]

    walk(0, 1)
    return Fraction(satisfied, total)
