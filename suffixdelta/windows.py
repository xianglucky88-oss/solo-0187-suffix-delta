"""Receive redundant windows and resolve them by document key and source offset.

A window carries a document key, the zero-based source offset of its first
token, the declared full length of the document, and the tokens observed in
that span.  Windows may arrive out of order, through several stations, or more
than once.  A cut edge is an ordinary source offset: it is never treated as
the start of the document.

Every document key resolves to exactly one of three states:

``complete``
    All ``[0, length)`` source positions are observed and agree.
``pending``
    Some source positions are unobserved, and no two observations disagree.
``rejected``
    Observations disagree on a source position or on the declared full
    length, or a declaration is structurally impossible.

Rejected documents never enter a reference corpus and never take part in a
completion.  Pending documents are kept so that hypotheses about their
missing tokens can be evaluated.
"""
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

COMPLETE = 'complete'
PENDING = 'pending'
REJECTED = 'rejected'

_KEY_NAMES = ('key', 'document', 'document_key', 'doc', 'id')
_START_NAMES = ('start', 'offset', 'position', 'source_start', 'begin')
_LENGTH_NAMES = ('length', 'full_length', 'total_length', 'document_length', 'size')
_TOKEN_NAMES = ('tokens', 'content', 'text', 'window', 'data')


@dataclass(frozen=True)
class Window:
    """One redundant observation of a contiguous source span."""

    key: str
    start: int
    length: int
    tokens: tuple

    def __post_init__(self):
        object.__setattr__(self, 'tokens', tuple(self.tokens))

    @property
    def stop(self):
        return self.start + len(self.tokens)

    @property
    def document(self):
        return self.key

    @property
    def full_length(self):
        return self.length

    @classmethod
    def complete(cls, key, tokens):
        """A window covering an entire document of the given tokens.

        ``None`` entries mark source positions whose token is not yet known.
        """
        tokens = tuple(tokens)
        return cls(key, 0, len(tokens), tokens)

    @classmethod
    def span(cls, key, length, start, tokens):
        """A window of ``tokens`` placed at ``start`` in a document of ``length``."""
        return cls(key, start, length, tokens)

    def as_dict(self):
        return {'key': self.key, 'start': self.start, 'length': self.length,
                'tokens': self.tokens}


def _first(record, names):
    for name in names:
        if name in record:
            return record[name]
    raise ValueError(f'window is missing one of {names}')


def _attribute(record, names):
    for name in names:
        if hasattr(record, name):
            return getattr(record, name)
    raise ValueError(f'window is missing one of {names}')


def as_window(record):
    """Coerce a window record into :class:`Window`.

    Accepted records are :class:`Window` instances, mappings using any of the
    documented field aliases, objects exposing those attributes, and 4-item
    sequences ``(key, start, length, tokens)``.
    """
    if isinstance(record, Window):
        return record
    if isinstance(record, Mapping):
        return Window(_first(record, _KEY_NAMES), _first(record, _START_NAMES),
                      _first(record, _LENGTH_NAMES), _first(record, _TOKEN_NAMES))
    if all(any(hasattr(record, name) for name in names)
           for names in (_KEY_NAMES, _START_NAMES, _LENGTH_NAMES, _TOKEN_NAMES)):
        return Window(_attribute(record, _KEY_NAMES), _attribute(record, _START_NAMES),
                      _attribute(record, _LENGTH_NAMES), _attribute(record, _TOKEN_NAMES))
    try:
        key, start, length, tokens = record
    except (TypeError, ValueError) as error:
        raise ValueError('window must be a Window, a mapping, an object, or (key, start, length, tokens)') from error
    return Window(key, start, length, tokens)


@dataclass(frozen=True)
class DocumentWindows:
    """The resolved view of every window carrying one document key."""

    key: str
    status: str
    length: int | None
    tokens: tuple
    reason: str | None
    windows: tuple

    @property
    def is_complete(self):
        return self.status == COMPLETE

    @property
    def is_pending(self):
        return self.status == PENDING

    @property
    def is_rejected(self):
        return self.status == REJECTED

    @property
    def unknown_positions(self):
        if self.status != PENDING:
            return ()
        return tuple(i for i, token in enumerate(self.tokens) if token is None)

    @property
    def known_positions(self):
        return tuple(i for i, token in enumerate(self.tokens) if token is not None)

    @property
    def observed(self):
        """Covered source intervals as half-open ``(start, stop)`` pairs."""
        return tuple(sorted((window.start, window.stop) for window in self.windows))

    def as_dict(self):
        return {'key': self.key, 'status': self.status, 'length': self.length,
                'tokens': self.tokens, 'reason': self.reason,
                'unknown_positions': self.unknown_positions,
                'windows': len(self.windows)}


@dataclass(frozen=True)
class WindowSet:
    """Canonical, order-independent resolution of a window stream."""

    documents: tuple

    def _keys(self, status):
        return tuple(document.key for document in self.documents if document.status == status)

    def _documents(self, status):
        return tuple(document for document in self.documents if document.status == status)

    @property
    def complete(self):
        return self._keys(COMPLETE)

    @property
    def pending(self):
        return self._keys(PENDING)

    @property
    def rejected(self):
        return self._keys(REJECTED)

    complete_keys = complete
    pending_keys = pending
    rejected_keys = rejected

    @property
    def complete_documents(self):
        return self._documents(COMPLETE)

    @property
    def pending_documents(self):
        return self._documents(PENDING)

    @property
    def rejected_documents(self):
        return self._documents(REJECTED)

    @property
    def by_key(self):
        return {document.key: document for document in self.documents}

    @property
    def status(self):
        return {document.key: document.status for document in self.documents}

    def evaluate(self, *args, **kwargs):
        from .probability import evaluate
        return evaluate(self, *args, **kwargs)

    def as_dict(self):
        return {'documents': tuple(document.as_dict() for document in self.documents),
                'complete': self.complete, 'pending': self.pending,
                'rejected': self.rejected}


def _ordered(windows):
    """A deterministic order that does not depend on arrival order."""
    return sorted(windows, key=lambda window: (
        window.start if type(window.start) is int else -(10 ** 30),
        window.length if type(window.length) is int else -(10 ** 30),
        tuple(repr(token) for token in window.tokens)))


def _resolve(key, windows):
    ordered = _ordered(windows)
    unique, seen = [], set()
    for window in ordered:
        identity = (window.start, window.length, window.tokens)
        if identity not in seen:
            seen.add(identity)
            unique.append(window)

    for window in unique:
        if type(window.start) is not int or type(window.length) is not int:
            return DocumentWindows(key, REJECTED, None, (), 'window start and full length must be integers',
                                   tuple(unique))
        if window.start < 0 or window.length < 0:
            return DocumentWindows(key, REJECTED, None, (), 'window start and full length must be nonnegative',
                                   tuple(unique))
        if any(token is not None and (not isinstance(token, str) or not token)
               for token in window.tokens):
            return DocumentWindows(key, REJECTED, None, (), 'window tokens must be nonempty strings',
                                   tuple(unique))

    lengths = {window.length for window in unique}
    if len(lengths) != 1:
        return DocumentWindows(key, REJECTED, None, (), 'conflicting full length', tuple(unique))
    length = next(iter(lengths))

    slots = [None] * length
    for window in unique:
        if window.stop > length:
            return DocumentWindows(key, REJECTED, length, (),
                                   'window exceeds declared full length', tuple(unique))
        for position, token in enumerate(window.tokens, window.start):
            if token is None:
                continue
            previous = slots[position]
            if previous is not None and previous != token:
                return DocumentWindows(key, REJECTED, length, (),
                                       f'conflicting token at position {position}', tuple(unique))
            slots[position] = token

    if any(token is None for token in slots):
        return DocumentWindows(key, PENDING, length, tuple(slots), None, tuple(unique))
    return DocumentWindows(key, COMPLETE, length, tuple(slots), None, tuple(unique))


def merge_windows(records):
    """Canonically merge any iterable of window observations.

    The result depends only on the set of observations, so reordering the
    stream, forwarding it through another station, or sending an observation
    twice cannot change it.
    """
    if isinstance(records, WindowSet):
        return records
    if isinstance(records, WindowCorpus):
        records = records.windows
    elif isinstance(records, (Window, Mapping, str)):
        records = (records,)
    groups = defaultdict(list)
    for record in records:
        window = as_window(record)
        groups[window.key].append(window)
    if any(not isinstance(key, str) or not key for key in groups):
        raise ValueError('every window needs a nonempty string document key')
    return WindowSet(tuple(_resolve(key, groups[key]) for key in sorted(groups)))


class WindowCorpus:
    """An append-only receiver whose merged view is independent of arrival order."""

    def __init__(self, windows=()):
        self._stream = []
        if windows:
            self.receive(windows)

    def receive(self, windows):
        if isinstance(windows, (Window, Mapping)) or isinstance(windows, str):
            windows = (windows,)
        for window in windows:
            self._stream.append(as_window(window))
        return self

    add = receive
    __call__ = receive

    def merged(self):
        return merge_windows(self._stream)

    def evaluate(self, *args, **kwargs):
        return self.merged().evaluate(*args, **kwargs)

    def __iter__(self):
        return iter(self._stream)

    def __len__(self):
        return len(self._stream)

    @property
    def windows(self):
        return tuple(self._stream)

    @property
    def complete(self):
        return self.merged().complete

    @property
    def pending(self):
        return self.merged().pending

    @property
    def rejected(self):
        return self.merged().rejected


receive_windows = merge_windows
ingest_windows = merge_windows
