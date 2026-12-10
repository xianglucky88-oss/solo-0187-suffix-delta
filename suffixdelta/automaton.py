"""Online suffix automaton with clone redistribution and suffix links."""
from .state import WorkingState


class Automaton:
    def __init__(self):
        self.states = [WorkingState(0)]
        self.last = 0

    def append(self, token):
        states = self.states
        new = len(states)
        states.append(WorkingState(states[self.last].longest + 1))
        ancestor = self.last
        while ancestor >= 0 and token not in states[ancestor].edges:
            states[ancestor].edges[token] = new
            ancestor = states[ancestor].link
        if ancestor < 0:
            states[new].link = 0
        else:
            shared = states[ancestor].edges[token]
            if states[ancestor].longest + 1 == states[shared].longest:
                states[new].link = shared
            else:
                clone = len(states)
                states.append(WorkingState(states[ancestor].longest + 1, states[shared].link,
                                           dict(states[shared].edges)))
                while ancestor >= 0 and states[ancestor].edges.get(token) == shared:
                    states[ancestor].edges[token] = clone
                    ancestor = states[ancestor].link
                states[shared].link = states[new].link = clone
        self.last = new
        return new
