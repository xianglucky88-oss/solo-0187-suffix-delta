"""Reassemble original texts from positioned windows; gaps stay pending."""
from dataclasses import dataclass
from .windows import ContradictionError, Window


@dataclass(frozen=True)
class Original:
    """An original text as far as the delivered windows reveal it.

    slots: one entry per original position; None where no window delivered
    the position (pending). known and pending are half-open intervals.
    """
    key: str
    total: int
    slots: tuple
    known: tuple
    pending: tuple

    @property
    def complete(self):
        return not self.pending


def _spans(present):
    spans, start = [], None
    for position, filled in enumerate(present):
        if filled and start is None:
            start = position
        elif not filled and start is not None:
            spans.append((start, position))
            start = None
    if start is not None:
        spans.append((start, len(present)))
    return tuple(spans)


def reassemble(windows):
    """Merge overlapping window copies of each original exactly once.

    Overlapping copies that agree on a position collapse into one slot and
    never increase coverage; positions no window covers stay pending;
    contradictory tokens or declared lengths refuse delivery.
    """
    windows = tuple(windows)
    if any(not isinstance(window, Window) for window in windows):
        raise ValueError('expected Window instances')
    totals, slots_by_key, order = {}, {}, []
    for window in windows:
        if window.document not in totals:
            totals[window.document] = window.total
            slots_by_key[window.document] = {}
            order.append(window.document)
        elif totals[window.document] != window.total:
            raise ContradictionError(
                f'conflicting declared lengths for {window.document}')
        slots = slots_by_key[window.document]
        for offset, token in enumerate(window.tokens):
            position = window.start + offset
            known = slots.get(position)
            if known is None:
                slots[position] = token
            elif known != token:
                raise ContradictionError(
                    f'conflicting tokens for {window.document} at {position}')
    originals = []
    for key in order:
        filled = slots_by_key[key]
        present = tuple(position in filled for position in range(totals[key]))
        originals.append(Original(
            key, totals[key],
            tuple(filled.get(position) for position in range(totals[key])),
            _spans(present), _spans(tuple(not filled for filled in present))))
    return tuple(originals)
