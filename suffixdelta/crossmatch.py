"""Find shared fragments through windowed streams without missing cut straddlers.

The evaluation index is built from window documents.  Each training window is
scanned independently with a streaming longest-suffix-match cursor: every
token position reports the longest shared fragment ending there.  Matches of
at least the caller's minimum length cover every shared fragment of that
length or more, including fragments that straddle window cuts, and overlapping
windows merely re-report the same original positions.
"""
from .matcher import Cursor


def window_coverage(eval_index, window, min_length):
    """Return window-local half-open intervals of shared token coverage."""
    if type(min_length) is not int or min_length <= 0:
        raise ValueError('min_length must be a positive integer')
    cursor = Cursor(eval_index)
    intervals = []
    for consumed, token in enumerate(window.tokens, 1):
        cursor = cursor.advance(token)
        if cursor.length >= min_length:
            end = cursor.consumed
            intervals.append((end - cursor.length, end))
    return tuple(_merge(intervals))


def cross_window_coverage(eval_index, reports, min_length):
    """Map every reported window to its window-local shared intervals."""
    return {report.key: window_coverage(eval_index, report, min_length) for report in reports}


def _merge(intervals):
    merged = []
    for low, high in sorted(intervals):
        if merged and low < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(high, merged[-1][1]))
        else:
            merged.append((low, high))
    return merged
