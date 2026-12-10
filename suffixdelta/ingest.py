"""Document separators inhabit a distinct token namespace."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Boundary:
    document: int


def stream(documents):
    for index, document in enumerate(documents):
        for end, token in enumerate(document.tokens, 1):
            yield token, (index, end)
        yield Boundary(index), None
