"""Merge per-site artifacts into the delivered training view and coverage."""
from dataclasses import dataclass
from fractions import Fraction
from .documents import Document
from .eval_coverage import Coverage
from .evalset import EvalSet
from .sites import Site, SiteResult, process_site
from .windows import ContradictionError, Window


@dataclass(frozen=True)
class Delivery:
    """The merged training view.

    segments: surviving contiguous runs with original positions.
    samples: next-token position samples in canonical (document, position)
    order. coverage: covered original token positions per evaluation
    document key, each reported once. rate: covered positions over the
    original evaluation token total (None when that total is zero).
    pending: original intervals still awaiting windows.
    """
    segments: tuple
    samples: tuple
    coverage: tuple
    covered: int
    rate: object
    pending: tuple


def _reconcile(results):
    by_key = {}
    for result in results:
        for cleaned in result.cleaned:
            key = cleaned.original.key
            previous = by_key.get(key)
            if previous is None:
                by_key[key] = cleaned
            elif previous.original.slots != cleaned.original.slots:
                raise ContradictionError(f'conflicting replicas of original {key}')
    return by_key


def deliver(site_results, evalset):
    """Union the per-site derived artifacts without moving originals.

    Identical replicas of an original collapse into one copy and never
    increase coverage; conflicting replicas refuse delivery. In deployment
    only evaluation positions and loss aggregates leave each site; this
    merged view exists to verify alignment with the central reference.
    """
    if not isinstance(evalset, EvalSet):
        raise ValueError('expected an EvalSet')
    results = tuple(site_results)
    if any(not isinstance(result, SiteResult) for result in results):
        raise ValueError('expected SiteResult instances')
    names = [result.site for result in results]
    if len(set(names)) != len(names):
        raise ValueError('site names must be unique')
    by_key = _reconcile(results)
    kept = tuple(by_key[key] for key in sorted(by_key))
    segments = tuple(segment for cleaned in kept for segment in cleaned.segments)
    pending = tuple((cleaned.original.key, low, high)
                    for cleaned in kept for low, high in cleaned.original.pending)
    samples = {}
    for result in results:
        for sample in result.samples:
            if sample.document not in by_key:
                raise ValueError(f'sample for unknown original {sample.document}')
            slot = (sample.document, sample.position)
            previous = samples.get(slot)
            if previous is None:
                samples[slot] = sample
            elif previous != sample:
                raise ContradictionError(
                    f'conflicting samples for {sample.document} at {sample.position}')
    samples = tuple(samples[slot] for slot in sorted(samples))
    covered = {document.key: set() for document in evalset.documents}
    for result in results:
        for coverage in result.coverage:
            if coverage.document not in covered:
                raise ValueError(
                    f'coverage for unknown evaluation document {coverage.document}')
            covered[coverage.document].update(coverage.positions)
    coverage = tuple(Coverage(key, tuple(sorted(covered[key]))) for key in sorted(covered))
    total_covered = sum(len(entry.positions) for entry in coverage)
    rate = None if evalset.total_tokens == 0 else Fraction(total_covered,
                                                           evalset.total_tokens)
    return Delivery(segments, samples, coverage, total_covered, rate, pending)


def central(documents, evalset, min_length, context):
    """Reference delivery prepared centrally from complete original texts."""
    documents = tuple(documents)
    if any(not isinstance(document, Document) for document in documents):
        raise ValueError('expected Document instances')
    keys = [document.key for document in documents]
    if len(set(keys)) != len(keys):
        raise ValueError('duplicate document in central batch')
    windows = tuple(Window(document.key, 0, document.tokens, len(document.tokens))
                    for document in documents)
    return deliver((process_site(Site('central', windows), evalset,
                                 min_length, context),), evalset)
