"""Split station documents into fixed, overlapping token windows."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Window:
    document: str
    origin: int
    tokens: tuple

    @property
    def stop(self):
        return self.origin + len(self.tokens)

    @property
    def key(self):
        return self.document, self.origin


def _check_shape(window, overlap):
    if type(window) is not int or type(overlap) is not int:
        raise ValueError('window and overlap must be integers')
    if window <= 0:
        raise ValueError('window must be positive')
    if overlap < 0:
        raise ValueError('overlap must be nonnegative')
    if overlap >= window:
        raise ValueError('overlap must be smaller than the window')


def guarantees_coverage(window, overlap, min_length):
    """A shared fragment of at least ``min_length`` tokens cannot straddle a cut.

    Every fragment of length ``min_length`` lies fully inside one window when
    the window is at least that long and adjacent windows overlap by
    ``min_length - 1`` tokens or more.
    """
    _check_shape(window, overlap)
    if type(min_length) is not int or min_length <= 0:
        raise ValueError('min_length must be a positive integer')
    return window >= min_length and overlap >= min_length - 1


def window_document(document, window, overlap):
    _check_shape(window, overlap)
    total = len(document.tokens)
    if total == 0:
        return ()
    step = window - overlap
    pieces = []
    start = 0
    while start < total:
        stop = min(start + window, total)
        pieces.append(Window(document.key, start, tuple(document.tokens[start:stop])))
        if stop == total:
            break
        start += step
    return tuple(pieces)


def window_documents(documents, window, overlap):
    pieces = []
    for document in documents:
        pieces.extend(window_document(document, window, overlap))
    return tuple(pieces)
