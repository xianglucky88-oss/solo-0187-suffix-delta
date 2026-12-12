"""Reconcile a delivered mask plan against the slots a data loader actually applied.

The loader independently records, for every training slot it applied, the
document key, the training tokenization version, the original-text half-open
range and the contribution weight.  The trainer replays the delivered plan and
reports each defect class separately:

* ``missing``   - a planned mask the loader never applied;
* ``version``   - a slot applied under the wrong training tokenization version,
  including an old version's slot substituted at the same subscript;
* ``bounds``    - the document or original-text range does not match the plan;
* ``weight``    - the applied contribution weight differs from the plan;
* ``duplicate`` - one planned mask applied more than once;
* ``unexpected``- an applied slot that no planned mask accounts for.

A receipt is accepted only when every defect list is empty.  A version defect
rejects the receipt even when the number of masked slots is correct, while the
plan itself remains usable with the correct training tokenization.
"""
from dataclasses import dataclass

from .masking import AppliedSlot, Plan


@dataclass(frozen=True)
class LoaderReceipt:
    """The data loader's independent record of applied masks."""

    applied: tuple

    def __post_init__(self):
        applied = tuple(self.applied)
        if any(not isinstance(slot, AppliedSlot) for slot in applied):
            raise ValueError('receipts contain AppliedSlot values')
        object.__setattr__(self, 'applied', applied)

    @classmethod
    def from_masks(cls, masks):
        return cls(tuple(AppliedSlot(mask.document, mask.version, mask.start,
                                     mask.stop, mask.contribution) for mask in masks))


@dataclass(frozen=True)
class Audit:
    """Separately reported reconciliation defects for one receipt."""

    missing: tuple = ()
    version: tuple = ()
    bounds: tuple = ()
    weight: tuple = ()
    duplicate: tuple = ()
    unexpected: tuple = ()

    @property
    def accepted(self):
        return not (self.missing or self.version or self.bounds
                    or self.weight or self.duplicate or self.unexpected)

    @property
    def rejected(self):
        return not self.accepted

    def report(self):
        return {
            'accepted': self.accepted,
            'missing': self.missing,
            'version': self.version,
            'bounds': self.bounds,
            'weight': self.weight,
            'duplicate': self.duplicate,
            'unexpected': self.unexpected,
        }


def expected_slots(plan, mask_set=None):
    """The masks a loader must apply for this plan, sorted deterministically.

    ``mask_set`` (a :class:`~suffixdelta.masking.PlanSet`) supplies the exact
    contribution weights from the position marginals.
    """
    if not isinstance(plan, Plan):
        raise ValueError('expected a Plan')
    if mask_set is None:
        raise ValueError('a plan set is required for contribution weights')
    weights = {slot.key: slot.weight for slot in mask_set.marginals()}
    slots = []
    for key in sorted(set(plan.positions)):
        if key not in weights:
            raise ValueError(f'plan position missing from marginals: {key}')
        slots.append(AppliedSlot(key[0], key[1], key[2], key[3], weights[key]))
    return tuple(slots)


def audit(plan, receipt, mask_set):
    """Compare a delivered plan with a loader receipt, defect by defect.

    ``mask_set`` is the :class:`~suffixdelta.masking.PlanSet` the plan came
    from; it fixes the contribution weight each planned position must carry.
    """
    if not isinstance(plan, Plan):
        raise ValueError('expected a Plan')
    if not isinstance(receipt, LoaderReceipt):
        raise ValueError('expected a LoaderReceipt')

    expected = expected_slots(plan, mask_set)
    planned_versions = {}
    for slot in expected:
        planned_versions.setdefault(slot.document, set()).add(slot.version)
    planned_ranges = {(slot.document, slot.start, slot.stop) for slot in expected}
    weights = {slot.key: slot.weight for slot in expected}

    counted = {}
    missing, version, bounds, weight, duplicate, unexpected = [], [], [], [], [], []
    for slot in receipt.applied:
        counted[slot.key] = counted.get(slot.key, 0) + 1
        if slot.key in weights:
            if slot.weight != weights[slot.key] and slot.key not in weight:
                weight.append(slot.key)
        elif slot.document in planned_versions:
            if slot.version not in planned_versions[slot.document]:
                if slot.key not in version:
                    version.append(slot.key)
            elif slot.range_key not in planned_ranges and slot.key not in bounds:
                bounds.append(slot.key)
        elif slot.key not in unexpected:
            unexpected.append(slot.key)

    for key, count in counted.items():
        if count > 1 and key not in duplicate:
            duplicate.append(key)
    for slot in expected:
        if counted.get(slot.key, 0) < 1 and slot.key not in missing:
            missing.append(slot.key)

    return Audit(tuple(sorted(missing)), tuple(sorted(version)), tuple(sorted(bounds)),
                 tuple(sorted(weight)), tuple(sorted(duplicate)), tuple(sorted(unexpected)))
