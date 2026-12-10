"""Summarize corpus construction overhead and literal-token transitions."""
def statistics(index):
    tokens = len(index.occurrences.endpoints)
    logical_edges = sum(isinstance(k, str) for node in index.states for k in node.edges)
    return {'documents': len(index.documents), 'tokens': tokens, 'states': len(index.states),
            'literal_edges': logical_edges, 'internal_edges': sum(len(s.edges) for s in index.states)-logical_edges}
