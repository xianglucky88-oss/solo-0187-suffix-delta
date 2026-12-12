"""Positioned training windows declare their original text key, offset and length."""
from dataclasses import dataclass


class ContradictionError(ValueError):
    """Delivery is refused because windows disagree about the original text."""


@dataclass(frozen=True)
class Window:
    """One delivered slice of an original text kept on-site.

    document: original-text key shared by every window of the same original.
    start: zero-based offset of the first token in the original.
    tokens: the covered token slice; empty slices only declare the length.
    total: declared length of the complete original, identical on every
    window of the same original so missing slices show up as pending.
    """
    document: str
    start: int
    tokens: tuple
    total: int

    def __post_init__(self):
        tokens = tuple(self.tokens)
        if not isinstance(self.document, str) or not self.document:
            raise ValueError('window document key must be nonempty')
        if type(self.start) is not int or self.start < 0:
            raise ValueError('window start must be a nonnegative integer')
        if type(self.total) is not int or self.total < 0:
            raise ValueError('window total must be a nonnegative integer')
        if any(not isinstance(token, str) or not token for token in tokens):
            raise ValueError('window tokens must be nonempty strings')
        if self.start + len(tokens) > self.total:
            raise ContradictionError('window overruns the declared original length')
        object.__setattr__(self, 'tokens', tokens)
