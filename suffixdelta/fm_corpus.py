"""A sampled FM index with exact token-class queries and document restrictions."""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from types import MappingProxyType

from .documents import Document
from .fm_intervals import match, symbols
from .positions import Position
from .suffix_order import suffix_order
from .wavelet import Wavelet


@dataclass(frozen=True)
class FMIndex:
    size: int
    sample_rate: int
    _column: Wavelet
    _starts: tuple
    _samples: object
    _vocabulary: object
    _keys: tuple
    _offsets: tuple
    _postings: object

    def _query(self, pattern, max_steps):
        if isinstance(pattern, str):
            raise ValueError('query must be a sequence of token atoms')
        classes = tuple(symbols(part, self._vocabulary) for part in pattern)
        if not classes:
            raise ValueError('empty query')
        return match(self._column, self._starts, self.size, classes, max_steps), len(classes)

    def _restricted(self, intervals, documents):
        keys = tuple(dict.fromkeys(documents))
        if any(key not in self._postings for key in keys):
            raise ValueError('unknown document restriction')
        for key in keys:
            rows = self._postings[key]
            for low, high in intervals:
                yield rows, bisect_left(rows, low), bisect_left(rows, high)

    def count(self, pattern, *, documents=None, max_steps=100000):
        intervals, _ = self._query(pattern, max_steps)
        if documents is None:
            return sum(high - low for low, high in intervals)
        return sum(stop - start for _, start, stop in self._restricted(intervals, documents))

    def _position(self, row, width):
        steps = 0
        while row not in self._samples:
            symbol = self._column.at(row)
            row = self._starts[symbol] + self._column.rank(symbol, row)
            steps += 1
        offset = (self._samples[row] + steps) % self.size
        doc = bisect_right(self._offsets, offset) - 1
        start = offset - self._offsets[doc]
        return Position(self._keys[doc], start, start + width)

    def positions(self, pattern, *, documents=None, max_steps=100000):
        intervals, width = self._query(pattern, max_steps)
        if documents is None:
            rows = (row for low, high in intervals for row in range(low, high))
        else:
            rows = (posting[i] for posting, low, high in self._restricted(intervals, documents)
                    for i in range(low, high))
        return tuple(sorted(self._position(row, width) for row in rows))


def build_fm(documents, *, sample_rate=16, max_tokens=100000):
    if type(sample_rate) is not int or sample_rate < 1:
        raise ValueError('sample rate must be a positive integer')
    if type(max_tokens) is not int or max_tokens < 0:
        raise ValueError('corpus token limit must be a nonnegative integer')
    keys, offsets, vocabulary, postings, text = [], [], {}, {}, []
    for doc in documents:
        if not isinstance(doc, Document) or doc.key in postings:
            raise ValueError('FM indexing requires documents with distinct keys')
        if len(text) + len(doc.tokens) + 1 > max_tokens:
            raise ValueError('corpus token plus separator limit exceeded')
        keys.append(doc.key)
        offsets.append(len(text))
        postings[doc.key] = []
        text.extend(vocabulary.setdefault(token, len(vocabulary) + 2) for token in doc.tokens)
        text.append(1)
    text.append(0)
    order = suffix_order(text)
    counts = [0] * (len(vocabulary) + 2)
    for code in text:
        counts[code] += 1
    starts, total = [], 0
    for count in counts:
        starts.append(total)
        total += count
    samples, bwt = {}, []
    for row, offset in enumerate(order):
        if offset % sample_rate == 0:
            samples[row] = offset
        bwt.append(text[(offset - 1) % len(text)])
        if text[offset] >= 2:
            postings[keys[bisect_right(offsets, offset) - 1]].append(row)
    return FMIndex(len(text), sample_rate, Wavelet.build(bwt), tuple(starts), MappingProxyType(samples),
                   MappingProxyType(vocabulary), tuple(keys), tuple(offsets),
                   MappingProxyType({key: tuple(rows) for key, rows in postings.items()}))
