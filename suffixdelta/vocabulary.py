"""Expose actual token support without leaking internal boundary sentinels."""
from collections import Counter


def frequencies(index):
    return dict(sorted(Counter(token for document in index.documents for token in document.tokens).items()))
