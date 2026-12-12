"""Exact multi-document substring indexes."""
from .builder import build
from .control import ControlBatch, admit, prepare
from .documents import Document
from .fm_corpus import build_fm
from .lookup import count
from .positions import positions
from .slots import BatchWithheld, Consumed, Slot, SlotPlan, collect, plan_slots
from .strata import CoverageDifference, CoverageTest, compare_fragments

__all__ = [
    'BatchWithheld', 'Consumed', 'ControlBatch', 'CoverageDifference', 'CoverageTest',
    'Document', 'Slot', 'SlotPlan', 'admit', 'build', 'build_fm', 'collect',
    'compare_fragments', 'count', 'plan_slots', 'positions', 'prepare',
]
