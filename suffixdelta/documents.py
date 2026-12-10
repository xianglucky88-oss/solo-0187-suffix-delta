"""Frozen documents with stable keys and strictly nonempty string tokens."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    key: str
    tokens: tuple
    cohort: str = ''

    def __post_init__(self):
        tokens = tuple(self.tokens)
        if not isinstance(self.key, str) or not self.key:
            raise ValueError('document key must be nonempty')
        if not isinstance(self.cohort, str) or any(not isinstance(t, str) or not t for t in tokens):
            raise ValueError('tokens must be nonempty strings and cohort must be a string')
        object.__setattr__(self, 'tokens', tokens)
