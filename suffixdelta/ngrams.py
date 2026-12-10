"""Enumerate supported fixed-length paths in lexicographic token order."""
def ngrams(index, width, minimum=1, limit=1000):
    if any(type(x) is not int for x in (width, minimum, limit)) or width < 1 or minimum < 1 or limit < 0:
        raise ValueError('invalid n-gram controls')
    todo = [(0, ())]
    result = []
    while todo and len(result) < limit:
        state, tokens = todo.pop()
        if len(tokens) == width:
            result.append((tokens, index.occurrence_count(state)))
        else:
            edges = sorted(((t, i) for t, i in index.states[state].edges.items() if isinstance(t, str)),
                           reverse=True)
            todo.extend((n, (*tokens, token)) for token, n in edges if index.occurrence_count(n) >= minimum)
    return tuple(result)
