"""End-to-end windowed decontamination and its full-document reference.

The reference path builds the evaluation index from whole documents.  The
windowed path windows both sides: evaluation originals stay on the evaluation
stations and only their windows leave, then index the evaluation windows.
Training windows are scanned against that index.  Both paths must produce
identical coverage, retained samples and settled losses regardless of the
station partition or the windowing scheme.
"""
from .builder import build
from .crossmatch import cross_window_coverage
from .matcher import Cursor
from .retained import make_samples
from .stations import Reconciler
from .windowing import guarantees_coverage, window_document


def _scan(index, tokens, min_length):
    cursor = Cursor(index)
    intervals = []
    for consumed, token in enumerate(tokens, 1):
        cursor = cursor.advance(token)
        if cursor.length >= min_length:
            intervals.append((consumed - cursor.length, consumed))
    merged = []
    for low, high in sorted(intervals):
        if merged and low < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(high, merged[-1][1]))
        else:
            merged.append((low, high))
    return tuple(merged)


def full_document_coverage(eval_documents, train_documents, min_length):
    """Reference coverage computed with the uncut original documents."""
    index = build(tuple(eval_documents))
    return {doc.key: _scan(index, doc.tokens, min_length) for doc in train_documents}


def _collect(stations, window, overlap):
    reconciler, expected = Reconciler(), []
    for station in stations:
        for document in station.documents:
            for piece in window_document(document, window, overlap):
                reconciler.accept(station.send(piece))
                expected.append(piece.key)
    return reconciler, tuple(expected)


def windowed_coverage(eval_stations, train_stations, window, overlap, min_length):
    """Run station dispatch, reconciliation and cross-window matching.

    Returns ``(coverages, eval_reconciler, train_reconciler, expected_keys)``.
    Full originals on both sides stay at their stations; only window reports
    cross the boundary.
    """
    if not guarantees_coverage(window, overlap, min_length):
        raise ValueError('window/overlap cannot guarantee fragments of min_length are captured')
    eval_reconciler, eval_expected = _collect(eval_stations, window, overlap)
    train_reconciler, train_expected = _collect(train_stations, window, overlap)
    eval_index = build(eval_reconciler.evaluation_documents(eval_expected))
    per_window = cross_window_coverage(eval_index, train_reconciler.reports(), min_length)
    coverages = train_reconciler.coverage(per_window, train_expected)
    return coverages, eval_reconciler, train_reconciler, train_expected


def retained_samples(stations, coverages, weight=1.0):
    """Each station deducts its own coverage; samples keep original identities."""
    by_station = {station.name: [] for station in stations}
    for coverage in coverages:
        owner = next(station for station in stations if station.owns(coverage.document))
        document = owner.apply_coverage(coverage)
        by_station[owner.name].extend(make_samples(document, coverage, weight))
    return {name: tuple(samples) for name, samples in by_station.items()}
