"""The fixed evaluation set, shared with every site exactly as delivered."""
from dataclasses import dataclass
from .builder import build
from .documents import Document


@dataclass(frozen=True)
class EvalSet:
    """Evaluation documents stay unchanged; only covered positions leave."""
    documents: tuple
    index: object
    total_tokens: int


def eval_set(documents):
    documents = tuple(documents)
    if any(not isinstance(document, Document) for document in documents):
        raise ValueError('expected Document instances')
    return EvalSet(documents, build(documents),
                   sum(len(document.tokens) for document in documents))
