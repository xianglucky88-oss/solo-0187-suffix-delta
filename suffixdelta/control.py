"""One control-batch workflow: cohort coverage test, gate and slot plan.

The caller supplies two disjoint document groups and a candidate length.  The
library answers which fragments of that length mark documents of the first
group relatively more often, together with the exact probability of seeing a
maximum absolute difference at least that large under an equally likely
regrouping that keeps both group sizes fixed inside every stratum.  A slot
plan is only built after the caller's threshold admits the batch and the
caller has chosen one fragment among the tied best ones.
"""
from dataclasses import dataclass
from fractions import Fraction

from .slots import BatchWithheld, SlotPlan, plan_slots
from .strata import CoverageTest, as_fraction, compare_fragments


@dataclass(frozen=True)
class ControlBatch:
    """The coverage test and the caller's threshold, plus a gated plan."""

    test: CoverageTest
    alpha: Fraction | None
    plan: SlotPlan | None = None
    missing: tuple = ()

    @property
    def admitted(self):
        return self.plan is not None

    @property
    def withheld(self):
        return self.missing

    def to_dict(self):
        return {
            'test': self.test.to_dict(),
            'alpha': None if self.alpha is None else [self.alpha.numerator, self.alpha.denominator],
            'plan': None if self.plan is None else self.plan.to_dict(),
            'missing': [[list(stratum), side] for stratum, side in self.missing],
        }


def prepare(index, first, second, length, *, alpha=None, max_assignments=5_000_000):
    """Test every fragment of ``length`` and report the caller's ties.

    ``alpha`` is the caller's significance threshold (a rational in ``[0, 1]``);
    without it the batch is never admitted.  Ties at the largest absolute
    difference are all returned, in token order.
    """
    test = compare_fragments(index, first, second, length,
                             max_assignments=max_assignments)
    alpha = None if alpha is None else as_fraction(alpha, 'alpha')
    if alpha is not None and not 0 <= alpha <= 1:
        raise ValueError('alpha must lie between zero and one')
    return ControlBatch(test, alpha)


def dispatch(index, batch, tokens, slots, *, max_assignments=5_000_000):
    """Build the plan for the caller's chosen fragment if the gate admits it.

    The fragment must be one of the tied best ones.  Raises ``BatchWithheld``
    carrying every ``(stratum, side)`` that has a positive slot count but no
    legal next-token position; nothing is sent in that case.
    """
    if batch.alpha is None or not batch.test.significant(batch.alpha):
        raise ValueError('the coverage test does not meet the caller threshold')
    plan = plan_slots(index, batch.test, tokens, slots,
                      max_assignments=max_assignments)
    return ControlBatch(batch.test, batch.alpha, plan)


def admit(index, batch, tokens, slots, *, max_assignments=5_000_000):
    """Like ``dispatch`` but report a withheld batch instead of raising."""
    try:
        return dispatch(index, batch, tokens, slots, max_assignments=max_assignments)
    except BatchWithheld as error:
        return ControlBatch(batch.test, batch.alpha, None, error.missing)
