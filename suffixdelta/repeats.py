"""List one longest separator-free representative per repeated endpoint class."""
from dataclasses import dataclass
from .representatives import representatives


@dataclass(frozen=True)
class Repeat:
    tokens: tuple
    count: int


def repeats(index, minimum=2, limit=20):
    if type(minimum) is not int or minimum < 2 or type(limit) is not int or limit < 0:
        raise ValueError('invalid repeat thresholds')
    candidates = []
    for number, position in enumerate(representatives(index)):
        if not number or position is None:
            continue
        state = index.states[number]
        doc, end = position
        width = min(state.longest, end)
        if width <= index.states[state.link].longest:
            continue
        count = index.occurrence_count(number)
        if count >= minimum:
            candidates.append((width, count, doc, end))
    ranked = sorted(candidates, key=lambda r: (-r[0], -r[1],
                    index.documents[r[2]].tokens[r[3]-r[0]:r[3]]))
    return tuple(Repeat(index.documents[doc].tokens[end-width:end], count)
                 for width, count, doc, end in ranked[:limit])
