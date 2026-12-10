"""Resolve token classes through unions of half-open suffix-row intervals."""
class QueryLimit(RuntimeError):
    """The query exceeded its backward-extension allowance."""


def merge(intervals):
    merged = []
    for low, high in sorted(intervals):
        if merged and low <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(high, merged[-1][1])
        else:
            merged.append((low, high))
    return tuple(merged)


def symbols(part, vocabulary):
    if part is None:
        return tuple(vocabulary.values())
    if isinstance(part, str):
        part = (part,)
    elif not isinstance(part, (set, frozenset, list, tuple)):
        raise ValueError('query atoms must be tokens, finite token classes or None')
    if not part or any(not isinstance(token, str) or not token for token in part):
        raise ValueError('query atoms need nonempty string tokens')
    return tuple(sorted({vocabulary[token] for token in part if token in vocabulary}))


def match(column, starts, size, classes, max_steps):
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError('query allowance must be a nonnegative integer')
    rows = ((0, size),)
    for choices in reversed(classes):
        work = len(rows) * len(choices)
        if work > max_steps:
            raise QueryLimit('FM backward-extension allowance exhausted')
        max_steps -= work
        narrowed = []
        for symbol in choices:
            offset = starts[symbol]
            for first, stop in rows:
                left = offset + column.rank(symbol, first)
                right = offset + column.rank(symbol, stop)
                if left < right:
                    narrowed.append((left, right))
        rows = merge(narrowed)
        if not rows:
            break
    return rows
