"""Retokenized training corpora with original token spans and versions."""
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class TrainingDocument:
    key: str
    version: int
    tokens: tuple
    spans: tuple

    def __post_init__(self):
        tokens = tuple(self.tokens)
        spans = tuple(tuple(span) for span in self.spans)
        if not isinstance(self.key, str) or not self.key:
            raise ValueError('training document key must be nonempty')
        if (isinstance(self.version, bool)
                or not isinstance(self.version, (int, str))
                or (isinstance(self.version, str) and not self.version)):
            raise ValueError('training version must be an integer or a nonempty string')
        if any(not isinstance(token, str) or not token for token in tokens):
            raise ValueError('training tokens must be nonempty strings')
        if len(tokens) != len(spans):
            raise ValueError('each training token needs exactly one original span')
        expected = 0
        for span in spans:
            if len(span) != 2 or any(type(bound) is not int for bound in span):
                raise ValueError('original spans are pairs of integers')
            start, stop = span
            if start != expected or stop <= start:
                raise ValueError('training spans must tile the original tokens from zero')
            expected = stop
        object.__setattr__(self, 'tokens', tokens)
        object.__setattr__(self, 'spans', spans)

    @property
    def length(self):
        return self.spans[-1][1] if self.spans else 0

    def boundaries(self):
        return frozenset((0, *(stop for _, stop in self.spans)))

    def slots(self, start, stop):
        if type(start) is not int or type(stop) is not int:
            return None
        if start < 0 or start >= stop or stop > self.length:
            return None
        first = {span[0]: index for index, span in enumerate(self.spans)}
        last = {span[1]: index for index, span in enumerate(self.spans)}
        if start not in first or stop not in last:
            return None
        low, high = first[start], last[stop] + 1
        return (low, high) if low < high else None

    def original(self, low, high):
        return self.spans[low][0], self.spans[high - 1][1]


@dataclass(frozen=True)
class TrainingCorpus:
    documents: tuple
    by_key: object

    @classmethod
    def build(cls, documents):
        ordered, by_key = [], {}
        for document in documents:
            if not isinstance(document, TrainingDocument):
                raise ValueError('training corpora contain training documents')
            if document.key in by_key:
                raise ValueError(f'duplicate training document: {document.key}')
            by_key[document.key] = len(ordered)
            ordered.append(document)
        return cls(tuple(ordered), MappingProxyType(by_key))

    def align(self, key, start, stop):
        position = self.by_key.get(key)
        return None if position is None else self.documents[position].slots(start, stop)
