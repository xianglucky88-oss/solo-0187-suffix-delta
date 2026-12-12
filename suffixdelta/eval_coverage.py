"""Evaluation positions covered by shared runs, each reported once per key."""
from dataclasses import dataclass
from .builder import build
from .cleaned import check_minimum, union_spans
from .documents import Document
from .matcher import Cursor


@dataclass(frozen=True)
class Coverage:
    """Sorted original token positions of one evaluation document that are
    covered by a shared run of the declared minimum length."""
    document: str
    positions: tuple


def covered_positions(originals, documents, min_length):
    """Union the covered evaluation positions over every known original run.

    Only known contiguous runs are indexed, so pending gaps cannot corroborate
    a hit; overlapping originals contribute the same positions only once.
    """
    check_minimum(min_length)
    documents = tuple(documents)
    if any(not isinstance(document, Document) for document in documents):
        raise ValueError('expected Document instances')
    segments = []
    for original in originals:
        for start, stop in original.known:
            segments.append(Document(f'{original.key}#{start}', original.slots[start:stop]))
    marks = {document.key: [] for document in documents}
    if segments:
        index = build(segments)
        for document in documents:
            cursor = Cursor(index)
            for position, token in enumerate(document.tokens):
                cursor = cursor.advance(token)
                if cursor.length >= min_length:
                    marks[document.key].append((position - cursor.length + 1, position + 1))
    coverage = []
    for document in documents:
        found = union_spans(marks[document.key])
        coverage.append(Coverage(document.key, tuple(
            position for low, high in found for position in range(low, high))))
    return tuple(coverage)
