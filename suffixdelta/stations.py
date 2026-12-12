"""Station-side dispatch and reconciliation of window reports.

Full evaluation originals and deducted training tokens never leave their
station; only window reports and position-based coverage cross the boundary.
"""
from .dispatch import Coverage, DispatchError, IncompleteBatch, ReportConflict, WindowReport
from .documents import Document
from .windowing import Window


class Station:
    """Keeps the original training documents and materializes window reports."""

    def __init__(self, name, documents):
        if not isinstance(name, str) or not name:
            raise ValueError('station name must be nonempty')
        docs = tuple(documents)
        if any(doc.key in {other.key for other in docs[:i]} for i, doc in enumerate(docs)):
            raise ValueError('duplicate document key within a station')
        self.name = name
        self._documents = {doc.key: doc for doc in docs}

    @property
    def documents(self):
        return tuple(self._documents.values())

    def owns(self, document_key):
        return document_key in self._documents

    def send(self, window):
        if not isinstance(window, Window):
            raise ValueError('expected a Window')
        document = self._documents.get(window.document)
        if document is None:
            raise DispatchError(f'window for unknown document: {window.document}')
        if window.stop > len(document.tokens) or document.tokens[window.origin:window.stop] != window.tokens:
            raise DispatchError('window content does not match the original document position')
        return WindowReport(self.name, window.document, window.origin, window.tokens, len(document.tokens))

    def apply_coverage(self, coverage):
        if not isinstance(coverage, Coverage) or coverage.document not in self._documents:
            raise DispatchError('coverage must target a document owned by this station')
        document = self._documents[coverage.document]
        for low, high in coverage.intervals:
            if type(low) is not int or type(high) is not int or low < 0 or high > len(document.tokens) or low >= high:
                raise DispatchError('coverage interval outside the original document')
        return document


class Reconciler:
    """Collects window reports keyed by original document position.

    Repeated reports at the same position count once; conflicting reports are
    rejected.  Coverage and indexes are withheld until every window is in.
    """

    def __init__(self):
        self._lengths = {}
        self._windows = {}

    def accept(self, report):
        if not isinstance(report, WindowReport):
            raise ValueError('expected a WindowReport')
        known_length = self._lengths.get(report.document)
        if known_length is not None and known_length != report.length:
            raise ReportConflict(
                f'document length conflict for {report.document}: {known_length} != {report.length}')
        existing = self._windows.get(report.key)
        if existing is not None:
            if existing.tokens != report.tokens:
                raise ReportConflict(f'content conflict at {report.document}:{report.origin}')
            return
        self._lengths[report.document] = report.length
        self._windows[report.key] = report

    def documents(self):
        return tuple(sorted(self._lengths))

    def reports(self):
        return tuple(self._windows[key] for key in sorted(self._windows))

    def missing_windows(self, expected):
        """Expected windows are (document, origin) pairs the caller planned."""
        expected = tuple(expected)
        if any(doc not in self._lengths for doc, _origin in expected):
            raise DispatchError('window references an unknown document')
        return tuple(key for key in expected if key not in self._windows)

    def is_complete(self, expected):
        return not self.missing_windows(expected)

    def _require_complete(self, expected):
        missing = self.missing_windows(expected)
        if missing:
            raise IncompleteBatch(missing)

    def evaluation_documents(self, expected):
        """Reassemble windows as isolated documents for building the eval index.

        Each window is a separate document with a unique composite key, so
        matches never bridge two windows or two source documents.
        """
        self._require_complete(expected)
        result = []
        for (document, origin) in sorted(self._windows):
            report = self._windows[(document, origin)]
            result.append(Document(f'{document}@{origin}', report.tokens))
        return tuple(result)

    def coverage(self, per_window_intervals, expected):
        """Map window-local matches back to original positions and union them.

        Matches are merged within each window first; across windows only
        strictly overlapping original positions join, so two distinct shared
        fragments that merely touch at a boundary stay separate.
        """
        self._require_complete(expected)
        grouped = {document: [] for document in self._lengths}
        for (document, origin), intervals in per_window_intervals.items():
            report = self._windows[(document, origin)]
            for low, high in intervals:
                if low < 0 or high > len(report.tokens) or low >= high:
                    raise DispatchError('match interval outside its window')
                grouped.setdefault(document, []).append((origin + low, origin + high))
        result = []
        for document in sorted(grouped):
            spans, current = [], None
            for low, high in sorted(grouped[document]):
                if current is not None and low < current[1]:
                    current = (current[0], max(high, current[1]))
                else:
                    if current is not None:
                        spans.append(current)
                    current = (low, high)
            if current is not None:
                spans.append(current)
            if spans and (spans[0][0] < 0 or spans[-1][1] > self._lengths[document]):
                raise DispatchError('coverage escapes the original document')
            result.append(Coverage(document, tuple(spans)))
        return tuple(result)
