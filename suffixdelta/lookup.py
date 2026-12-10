"""Exact state lookup and corpus counts without materializing positions."""
from .pattern import pattern


def locate(index, tokens):
    state = 0
    for token in pattern(tokens):
        state = index.states[state].edges.get(token)
        if state is None:
            return None
    return state


def count(index, tokens):
    state = locate(index, tokens)
    return 0 if state is None else index.occurrence_count(state)
