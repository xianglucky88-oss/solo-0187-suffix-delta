"""Exact multi-document substring indexes and leave-one-out token probabilities."""
from .builder import build
from .documents import Document
from .probability import evaluate
from .windows import Window, WindowCorpus, merge_windows

from .fm_corpus import build_fm
from .lookup import count
from .positions import positions

__all__ = ['Document', 'Window', 'WindowCorpus', 'build', 'build_fm', 'count', 'evaluate',
           'merge_windows', 'positions']
