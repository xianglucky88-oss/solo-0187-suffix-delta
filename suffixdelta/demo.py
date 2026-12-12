"""Show document-safe exact matching and contrast on synthetic token corpora."""
import sys
from . import (Batch, Document, ReferenceModel, Reconciler, Station, build,
               count, positions, build_fm)
from .absent import first_absent
from .cohorts import groups
from .common import longest_common
from .complexity import histogram
from .contrast import compare
from .coverage import cover
from .delta import delta
from .discriminator import shortest_unique
from .extensions import contexts
from .ngrams import ngrams
from .nonoverlap import nonoverlap
from .pipeline import full_document_coverage, retained_samples, windowed_coverage
from .repeats import repeats
from .settlement import station_report
from .subsequence import corroborate
from .transition_report import statistics
from .verify import direct, valid
from .vocabulary import frequencies
from .windowing import window_document
from .positions import Position


def run(name):
    documents = (Document('alto', 'aababa', 'old'), Document('bass', 'babaca', 'new'),
                 Document('coda', 'aba', 'new'), Document('empty', (), 'old'))
    index = build(documents)
    if name == 'positions':
        assert valid(index) and positions(index, 'aba') == direct(index, 'aba')
        assert count(index, 'acaa') == 0 and count(index, 'aba') == 4
        print(positions(index, 'aba'), contexts(index, 'aba'))
    elif name == 'match':
        result = longest_common(index, 'zzababaz')
        assert result.tokens == tuple('ababa') and result.query_start == 2
        assert first_absent(index, 'ababaz') == tuple('ababaz')
        assert corroborate(index.documents[0], 'aaa') == (0, 1, 3)
        print(result)
    elif name == 'discriminator':
        hit = shortest_unique(index, 'alto')
        assert hit.tokens == tuple('aa') and shortest_unique(index, 'coda') is None
        print(hit, repeats(index))
    elif name == 'cohorts':
        slices = groups(index)
        sides = compare(index, 'aba', slices['old'], slices['new'])
        assert sides[0].count == 2 and sides[1].count == 2
        assert len(cover(index, ['aba', 'aa'])) == 3 and len(nonoverlap(index, 'aba')) == 3
        print(sides)
    elif name == 'structure':
        lengths = histogram(index)
        assert lengths[0] == len(frequencies(index)) and lengths[1] == len(ngrams(index, 2))
        assert lengths[-1] == 2
        print(lengths, statistics(index))
    elif name == 'versions':
        after = build(documents[1:])
        comparison = delta(index, after, 'aba')
        assert len(comparison['lost']) == 2 and len(comparison['retained']) == 2
        try:
            build(documents, max_tokens=1)
        except ValueError:
            print(comparison)
        else:
            raise AssertionError('construction limit was ignored')
    elif name == 'fm':
        compressed = build_fm((Document('a', ('x', 'y', 'x')),
                               Document('b', ('y', 'z', 'y'))), sample_rate=3)
        assert compressed.positions(({'x', 'z'}, None)) == (Position('a', 0, 2), Position('b', 1, 3))
        assert compressed.count(({'x', 'z'}, None), documents=['b']) == 1
        print(compressed.positions((None, 'y')))
    elif name == 'decontam':
        print(_decontam())
    else:
        raise ValueError(name)


def _token_sets(coverage):
    return {c.document: frozenset(i for low, high in c.intervals for i in range(low, high))
            for c in coverage}


def _decontam():
    min_length = 4
    eval_docs = [Document('eval-1', tuple('zzabcdefghqq')),
                 Document('eval-2', tuple('012mnopqrs34'))]
    train_docs = [Document('tr-a', tuple('kkabcdefghkkmnopqrszz')),
                  Document('tr-b', tuple('abcdefgh' + 'tttt' + 'mnopqrs'))]

    def run(eval_stations, train_stations, window, overlap):
        coverages, _er, tr, keys = windowed_coverage(
            eval_stations, train_stations, window, overlap, min_length)
        assert tr.is_complete(keys)
        samples = retained_samples(train_stations, coverages)
        model = ReferenceModel('fixed-model')
        batch = Batch(tuple(item for group in samples.values() for item in group))
        for station in train_stations:
            local = type('LocalBatch', (), {'samples': samples[station.name]})()
            batch.report(station_report(station.name, local, model))
        loss = batch.settle(tuple(station.name for station in train_stations), model)
        return coverages, samples, loss

    # one station, wide windows; two stations, narrow windows straddling cuts
    wide = run([Station('eval', eval_docs)], [Station('only', train_docs)], 8, 3)
    narrow = run([Station('eval', eval_docs)],
                 [Station('north', train_docs[:1]), Station('south', train_docs[1:])],
                 5, 3)
    assert _token_sets(wide[0]) == _token_sets(narrow[0])
    reference = full_document_coverage(eval_docs, train_docs, min_length)
    assert _token_sets(wide[0]) == {
        doc: frozenset(i for low, high in intervals for i in range(low, high))
        for doc, intervals in reference.items()}
    assert sorted(s.identity for group in wide[1].values() for s in group) == \
        sorted(s.identity for group in narrow[1].values() for s in group)
    assert abs(wide[2] - narrow[2]) < 1e-12
    # reconciliation rejects a conflicting window and waits on a missing one
    station = Station('only', train_docs)
    piece = window_document(train_docs[0], 5, 3)[0]
    good = station.send(piece)
    reconciler = Reconciler()
    reconciler.accept(good)
    try:
        reconciler.accept(type(good)(good.station, good.document, good.origin,
                                     good.tokens[:-1] + ('!',), good.length))
    except ValueError:
        pass
    else:
        raise AssertionError('conflicting window was accepted')
    return {'coverage': wide[0], 'sample_count': sum(len(g) for g in wide[1].values()),
            'loss': round(wide[2], 6), 'partition_loss': round(narrow[2], 6)}


if __name__ == '__main__':
    run(sys.argv[1])
