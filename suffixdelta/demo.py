"""Show document-safe exact matching and contrast on synthetic token corpora."""
import sys
from fractions import Fraction
from . import Document, build, count, positions, build_fm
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
from .repeats import repeats
from .subsequence import corroborate
from .transition_report import statistics
from .verify import direct, valid
from .vocabulary import frequencies
from .positions import Position
from .masking import (AppliedSlot, IndexDocument, MaskCorpus, Phrase,
                      PhraseGroup, Span, TrainingDocument, collect_hits,
                      plan_set, shard, merge_shards)
from .reconcile import LoaderReceipt, audit, expected_slots


def masking_report():
    """Plan, shard, select and audit a training mask over two tokenizations."""
    index_docs = (
        IndexDocument('d1', tuple('abababab'), tuple((i, i + 1) for i in range(8)), 'index-1'),
        IndexDocument('d2', tuple('abab'), tuple((i, i + 1) for i in range(4)), 'index-1'),
    )
    train_docs = (
        TrainingDocument('d1', ('ab', 'ab', 'ab', 'ab'),
                         ((0, 2), (2, 4), (4, 6), (6, 8)), 'train-1'),
        TrainingDocument('d2', ('a', 'ba', 'b'), ((0, 1), (1, 3), (3, 4)), 'train-1'),
    )
    corpus = MaskCorpus(index_docs, train_docs)
    groups = (PhraseGroup('ab', (Phrase('ab', ('a', 'b'), Fraction(1, 2)),), 1),)

    hits = collect_hits(corpus, groups)
    assert [hit.document for hit in hits] == ['d1'] * 4
    assert [hit.token_span for hit in hits] == [(0, 1), (1, 2), (2, 3), (3, 4)]
    assert all(tuple(hit.slots) == ((Span(hit.start, hit.stop),)) for hit in hits)

    whole = plan_set(hits, groups)
    assert len(whole.plans) == 4
    shards = (shard(corpus, groups, 'b', ('d2',)), shard(corpus, groups, 'a', ('d1',)))
    merged = plan_set(merge_shards(reversed(shards)), groups)
    assert merged.plans == whole.plans and merged.total_quality == whole.total_quality
    assert merged.choose(Fraction(1, 4)) == whole.choose(Fraction(1, 4)) == whole.plans[1]
    assert whole.choose(Fraction(0)) == whole.plans[0]
    assert whole.choose(Fraction(3, 4)) == whole.plans[3]

    marginals = whole.marginals()
    assert len(marginals) == 4
    assert all(slot.probability == Fraction(1, 4) for slot in marginals)
    assert all(slot.probability * slot.weight == 1 for slot in marginals)

    plan = whole.choose(Fraction(3, 4))
    delivery = merged.delivery(plan)
    assert [mask.start for mask in delivery.masks()] == [6]
    assert delivery.slot('d1', 6, 8).masked(plan)
    assert not delivery.slot('d1', 0, 2).masked(plan)

    receipt = LoaderReceipt(expected_slots(plan, whole))
    assert audit(plan, receipt, whole).accepted
    stale_report = audit(plan, LoaderReceipt(tuple(
        AppliedSlot(slot.document, 'train-0', slot.start, slot.stop, slot.weight)
        for slot in receipt.applied)), whole)
    assert stale_report.rejected and stale_report.version == (('d1', 'train-0', 6, 8),)
    assert stale_report.missing == (('d1', 'train-1', 6, 8),)
    assert not audit(plan, LoaderReceipt(receipt.applied[:-1]), whole).accepted
    duped = audit(plan, LoaderReceipt(receipt.applied + (receipt.applied[0],)), whole)
    assert duped.duplicate == (('d1', 'train-1', 6, 8),) and not duped.accepted
    wrong_weight = audit(plan, LoaderReceipt(
        (AppliedSlot('d1', 'train-1', 6, 8, Fraction(1, 3)),)), whole)
    assert wrong_weight.weight == (('d1', 'train-1', 6, 8),) and not wrong_weight.accepted


    try:
        plan_set(hits, (PhraseGroup('ab', groups[0].phrases, 9),))
    except ValueError as error:
        infeasible = str(error)
    else:
        raise AssertionError('infeasible quota was accepted')
    return (len(whole.plans), whole.choose(Fraction(1, 4)).order_key,
            marginals, infeasible)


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
    elif name == 'mask':
        print(masking_report())
    else:
        raise ValueError(name)


if __name__ == '__main__':
    run(sys.argv[1])
