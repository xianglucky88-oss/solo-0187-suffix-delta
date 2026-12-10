"""Resolve document sets and exposure denominators by corpus provenance."""
def groups(index):
    result = {}
    for doc in index.documents:
        result.setdefault(doc.cohort, []).append(doc.key)
    return {name: tuple(keys) for name, keys in sorted(result.items())}


def exposure(index, keys, length):
    return sum(max(0, len(index.documents[index.by_key[key]].tokens) - length + 1) for key in keys)
