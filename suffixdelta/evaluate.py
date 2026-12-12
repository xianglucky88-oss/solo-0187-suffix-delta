"""Fold a per-slot loss over canonically ordered samples with exact weights."""
from dataclasses import dataclass
from fractions import Fraction
from .cleaned import Sample


@dataclass(frozen=True)
class Evaluation:
    """Valid sample count and weighted average loss; loss is None when no
    valid sample exists."""
    count: int
    loss: object


def _rational(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
        raise ValueError(f'{what} must be a rational number')
    return Fraction(value)


def _declared(weights):
    if weights is None:
        return {}
    declared = {}
    for key, value in dict(weights).items():
        if (not isinstance(key, tuple) or len(key) != 2
                or not isinstance(key[0], str) or not key[0]
                or type(key[1]) is not int or key[1] < 0):
            raise ValueError('weight keys must be (document, position) pairs')
        weight = _rational(value, 'weight')
        if weight <= 0:
            raise ValueError('weights must be positive rationals')
        declared[key] = weight
    return declared


def evaluate(samples, weights, loss_fn, initial):
    """Fold loss_fn(state, sample) -> (state, loss) from the initial value in
    canonical (document, position) order, weighting each slot by the caller
    declared positive rational for its original position (default one).

    The same initial value, loss function and weights always yield the same
    count and exact weighted average, however the batch was windowed.
    """
    samples = tuple(samples)
    if any(not isinstance(sample, Sample) for sample in samples):
        raise ValueError('expected Sample instances')
    if not callable(loss_fn):
        raise ValueError('loss_fn must be callable')
    declared = _declared(weights)
    state, total, weight_sum, count = initial, Fraction(0), Fraction(0), 0
    for sample in sorted(samples, key=lambda item: (item.document, item.position)):
        state, loss = loss_fn(state, sample)
        weight = declared.get((sample.document, sample.position), Fraction(1))
        total += weight * _rational(loss, 'loss')
        weight_sum += weight
        count += 1
    return Evaluation(count, None if count == 0 else total / weight_sum)
