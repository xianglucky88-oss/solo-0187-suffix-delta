"""Consume an arbitrary token stream and retain longest suffix match states."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Cursor:
    index: object
    state: int = 0
    length: int = 0
    consumed: int = 0

    def advance(self, token):
        if not isinstance(token, str) or not token:
            raise ValueError('expected a nonempty token')
        states = self.index.states
        state, length = self.state, self.length
        while state and token not in states[state].edges:
            state = states[state].link
            length = states[state].longest
        reached = states[state].edges.get(token)
        return Cursor(self.index, reached or 0, length + 1 if reached is not None else 0, self.consumed + 1)
