"""Exact multi-document substring indexes."""
from .builder import build
from .documents import Document
from .fm_corpus import build_fm
from .lookup import count
from .positions import positions

__all__ = ['Document', 'build', 'build_fm', 'count', 'positions']
