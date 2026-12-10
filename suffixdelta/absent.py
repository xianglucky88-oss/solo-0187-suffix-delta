"""Shortest prefix of a query that falls outside the indexed language."""
from .pattern import pattern


def first_absent(index, query):
    state = 0
    query = pattern(query)
    for j, token in enumerate(query, 1):
        state = index.states[state].edges.get(token)
        if state is None:
            return query[:j]
    return None
