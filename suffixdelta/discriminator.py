"""Search the shortest source substring absent from every other document."""
from dataclasses import dataclass
from .positions import Position
from .representatives import representatives
from .unique import exclusivity


@dataclass(frozen=True)
class Discriminator:
    tokens: tuple
    position: Position


def shortest_unique(index, document):
    doc_id = index.by_key[document]
    source = index.documents[doc_id].tokens
    exclusive = exclusivity(index)
    best = None
    for number, representative in enumerate(representatives(index)):
        if not number or exclusive[number] != doc_id or representative is None:
            continue
        state = index.states[number]
        minimum = index.states[state.link].longest + 1
        _, end = representative
        if end < minimum:
            continue
        tokens = source[end-minimum:end]
        key = (minimum, tokens)
        if best is None or key < best:
            best = key
    if best is None:
        return None
    from .positions import positions
    tokens = best[1]
    return Discriminator(tokens, positions(index, tokens, (document,))[0])
