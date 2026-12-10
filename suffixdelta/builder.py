"""Construct the corpus index and publish only once every document is indexed."""
from types import MappingProxyType
from .automaton import Automaton
from .euler import subtree_ranges
from .index import Index
from .ingest import stream
from .occurrences import Occurrences


def build(documents, *, max_tokens=100000):
    if type(max_tokens) is not int or max_tokens < 0:
        raise ValueError('max_tokens must be a nonnegative integer')
    docs, by_key, total = [], {}, 0
    for document in documents:
        if document.key in by_key:
            raise ValueError(f'duplicate document: {document.key}')
        total += len(document.tokens) + 1
        if total > max_tokens:
            raise ValueError('corpus token plus separator limit exceeded')
        by_key[document.key] = len(docs)
        docs.append(document)
    automaton = Automaton()
    marked = []
    for token, endpoint in stream(docs):
        state = automaton.append(token)
        if endpoint is not None:
            marked.append((state, endpoint))
    states = tuple(s.publish() for s in automaton.states)
    intervals = subtree_ranges(states)
    return Index(tuple(docs), states, intervals, Occurrences.build(marked, intervals), MappingProxyType(by_key))
