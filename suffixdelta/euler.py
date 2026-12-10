"""Lay out suffix-link subtrees as contiguous entry-index intervals."""
def subtree_ranges(states):
    children = [[] for _ in states]
    for j, state in enumerate(states[1:], 1):
        children[state.link].append(j)
    starts, stops = [0] * len(states), [0] * len(states)
    position = 0
    stack = [(0, False)]
    while stack:
        node, closing = stack.pop()
        if closing:
            stops[node] = position
        else:
            starts[node] = position
            position += 1
            stack.append((node, True))
            stack.extend((child, False) for child in reversed(children[node]))
    return tuple(zip(starts, stops))
