"""Exact multi-document substring indexes."""
from .builder import build
from .documents import Document
from .lookup import count
from .positions import positions

__all__ = ['Document', 'build', 'count', 'positions']
