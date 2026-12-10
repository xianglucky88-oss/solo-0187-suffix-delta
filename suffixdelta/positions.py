"""Convert physical endpoints to half-open source coordinates."""
from dataclasses import dataclass
from .lookup import locate
from .pattern import pattern


@dataclass(frozen=True, order=True)
class Position:
    document: str
    start: int
    stop: int


def positions(index, tokens, documents=None):
    tokens = pattern(tokens)
    allowed = set(index.by_key if documents is None else documents)
    if not allowed <= index.by_key.keys():
        raise ValueError('unknown document restriction')
    state = locate(index, tokens)
    if state is None:
        return ()
    width = len(tokens)
    return tuple(sorted(Position(index.documents[doc].key, end - width, end)
                        for doc, end in index.occurrences.between(index.intervals[state])
                        if end >= width and index.documents[doc].key in allowed))
