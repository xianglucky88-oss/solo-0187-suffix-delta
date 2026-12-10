"""Separate contiguous search from ordered, noncontiguous corroboration."""
from .pattern import pattern


def corroborate(document, signature):
    signature = pattern(signature)
    found = []
    for index, token in enumerate(document.tokens):
        if token == signature[len(found)]:
            found.append(index)
            if len(found) == len(signature):
                return tuple(found)
    return None
