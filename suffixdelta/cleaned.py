"""Deduct shared segments from originals and derive next-token samples."""
from dataclasses import dataclass
from .matcher import Cursor


@dataclass(frozen=True, order=True)
class Segment:
    """A surviving contiguous run, addressed by its original start offset."""
    document: str
    start: int
    tokens: tuple


@dataclass(frozen=True)
class Cleaned:
    """An original after deduction: removed intervals, kept mask, segments."""
    original: object
    removed: tuple
    kept: tuple
    segments: tuple


@dataclass(frozen=True, order=True)
class Sample:
    """One next-token training sample addressed by its original position."""
    document: str
    position: int
    context: tuple
    target: str


def union_spans(intervals):
    merged = []
    for low, high in sorted(intervals):
        if merged and low <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(high, merged[-1][1]))
        else:
            merged.append((low, high))
    return tuple(merged)


def check_minimum(min_length):
    if type(min_length) is not int or min_length < 1:
        raise ValueError('min_length must be a positive integer')
    return min_length


def check_context(context):
    if type(context) is not int or context < 0:
        raise ValueError('context must be a nonnegative integer')
    return context


def clean(original, index, min_length):
    """Union every run shared with the index that reaches min_length tokens.

    Matching statistics stream over the reassembled original, so shared runs
    crossing window splits are found; pending slots break contiguity and are
    never matched through.
    """
    check_minimum(min_length)
    removed, cursor = [], Cursor(index)
    for position, token in enumerate(original.slots):
        if token is None:
            cursor = Cursor(index)
            continue
        cursor = cursor.advance(token)
        if cursor.length >= min_length:
            removed.append((position - cursor.length + 1, position + 1))
    removed = union_spans(removed)
    kept = [slot is not None for slot in original.slots]
    for low, high in removed:
        kept[low:high] = [False] * (high - low)
    segments, position = [], 0
    while position < original.total:
        if not kept[position]:
            position += 1
            continue
        stop = position
        while stop < original.total and kept[stop]:
            stop += 1
        segments.append(Segment(original.key, position,
                                tuple(original.slots[position:stop])))
        position = stop
    return Cleaned(original, removed, tuple(kept), tuple(segments))


def sample_positions(cleaned, context):
    """Positions whose up-to-context predecessors all survive stay trainable.

    A removed or pending gap blocks the next context positions after it, so
    tokens on opposite sides of a gap never join into one context; the
    document start simply shortens the context.
    """
    check_context(context)
    kept, slots, total = cleaned.kept, cleaned.original.slots, cleaned.original.total
    blocked = [0] * (total + 1)
    for position in range(total):
        blocked[position + 1] = blocked[position] + (0 if kept[position] else 1)
    samples = []
    for position in range(total):
        if not kept[position]:
            continue
        low = max(0, position - context)
        if blocked[position] - blocked[low] == 0:
            samples.append(Sample(cleaned.original.key, position,
                                  tuple(slots[low:position]), slots[position]))
    return tuple(samples)
