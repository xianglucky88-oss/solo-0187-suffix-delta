"""Mutable construction state and immutable published transitions."""
from dataclasses import dataclass, field
from types import MappingProxyType


@dataclass
class WorkingState:
    longest: int
    link: int = -1
    edges: dict = field(default_factory=dict)

    def publish(self):
        return State(self.longest, self.link, MappingProxyType(dict(self.edges)))


@dataclass(frozen=True)
class State:
    longest: int
    link: int
    edges: object
