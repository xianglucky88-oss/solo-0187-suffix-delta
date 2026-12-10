"""Reference exact scans and structural invariants for small corpora."""
from .pattern import pattern
from .positions import Position


def direct(index, tokens):
    tokens = pattern(tokens)
    width = len(tokens)
    return tuple(sorted(Position(doc.key, i, i + width) for doc in index.documents
                        for i in range(len(doc.tokens) - width + 1) if doc.tokens[i:i+width] == tokens))


def valid(index):
    return (len(index.occurrences.endpoints) == sum(len(d.tokens) for d in index.documents) and
            all(index.states[node.link].longest < node.longest for node in index.states[1:]) and
            all(0 <= lo < hi <= len(index.states) for lo, hi in index.intervals) and
            all(index.states[next_state].longest > state.longest
                for state in index.states for next_state in state.edges.values()))
