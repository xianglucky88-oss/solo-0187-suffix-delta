"""Return the longest contiguous match with stable query-side ties."""
from dataclasses import dataclass
from .matcher import Cursor
from .positions import positions


@dataclass(frozen=True)
class Common:
    tokens: tuple
    query_start: int
    positions: tuple


def longest_common(index, query):
    query = tuple(query)
    cursor = Cursor(index)
    length, end = 0, 0
    for token in query:
        cursor = cursor.advance(token)
        if cursor.length > length:
            length, end = cursor.length, cursor.consumed
    if not length:
        return Common((), 0, ())
    tokens = query[end-length:end]
    return Common(tokens, end-length, positions(index, tokens))
