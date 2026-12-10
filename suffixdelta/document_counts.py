"""Group exact occurrences by source without conflating corpus frequency."""
from collections import Counter
from .positions import positions


def by_document(index, tokens, documents=None):
    return dict(Counter(hit.document for hit in positions(index, tokens, documents)))
